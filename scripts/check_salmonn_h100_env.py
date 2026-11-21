#!/usr/bin/env python3
"""Validate the isolated SALMONN-Omni H100 runtime and CUDA extensions."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
from pathlib import Path


IMPORTS = (
    "accelerate",
    "flash_attn",
    "kaldifeat",
    "peft",
    "soundfile",
    "torchaudio",
    "transformers",
)


def parse_args() -> argparse.Namespace:
    """Parse whether a visible Hopper GPU and kernel execution are required."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-h100", action="store_true")
    parser.add_argument("--flash-attn-root", type=Path)
    return parser.parse_args()


def main() -> None:
    """Check imports, package versions, GPU identity, and FlashAttention SM90."""

    args = parse_args()
    torch = importlib.import_module("torch")
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "imports": {},
        "distributions": {},
        "gpu_runtime_checked": False,
    }
    for module_name in IMPORTS:
        module = importlib.import_module(module_name)
        report["imports"][module_name] = getattr(module, "__version__", "import_ok")
    flash_package = importlib.import_module("flash_attn")
    flash_extension = importlib.import_module("flash_attn_2_cuda")
    report["flash_attention_paths"] = {
        "package": str(Path(flash_package.__file__).resolve()),
        "extension": str(Path(flash_extension.__file__).resolve()),
    }
    if args.flash_attn_root is not None:
        expected_root = args.flash_attn_root.resolve()
        for path in report["flash_attention_paths"].values():
            if expected_root not in Path(path).parents:
                raise RuntimeError(
                    f"FlashAttention loaded outside {expected_root}: {path}"
                )
        if torch.__version__ != "2.7.1+cu128":
            raise RuntimeError(
                "The cached SM90 wheel requires the matching torch 2.7.1+cu128 ABI"
            )
    for distribution_name in (
        "flash-attn",
        "kaldifeat",
        "salmonn-omni-ttt",
        "setuptools",
    ):
        report["distributions"][distribution_name] = importlib.metadata.version(
            distribution_name
        )

    if torch.version.cuda != "12.8":
        raise RuntimeError(f"Expected CUDA 12.8 PyTorch, got {torch.version.cuda}")
    setuptools_major = int(report["distributions"]["setuptools"].split(".", 1)[0])
    if setuptools_major >= 81:
        raise RuntimeError("CosyVoice requires setuptools<81 for pkg_resources")

    if args.require_h100:
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device is visible")
        capability = torch.cuda.get_device_capability(0)
        if capability != (9, 0):
            raise RuntimeError(
                f"Expected an H100 with capability (9, 0), got {capability}"
            )

        from flash_attn import flash_attn_func, flash_attn_varlen_func

        # A PyTorch matmul does not exercise the separately compiled extension.
        # Test both dense LLM attention and the exact varlen entry point that
        # failed inside the streaming speech encoder, including GQA/head_dim128.
        for head_dim in (64, 128):
            query = torch.randn(
                2, 128, 8, head_dim, device="cuda", dtype=torch.bfloat16
            )
            key = torch.randn(2, 128, 4, head_dim, device="cuda", dtype=torch.bfloat16)
            value = torch.randn_like(key)
            output = flash_attn_func(query, key, value, causal=True)
            q_flat = torch.cat((query[0, :80], query[1]), dim=0).contiguous()
            k_flat = torch.cat((key[0, :80], key[1]), dim=0).contiguous()
            v_flat = torch.cat((value[0, :80], value[1]), dim=0).contiguous()
            lengths = torch.tensor([0, 80, 208], device="cuda", dtype=torch.int32)
            varlen = flash_attn_varlen_func(
                q_flat, k_flat, v_flat, lengths, lengths, 128, 128, causal=True
            )
            torch.cuda.synchronize()
            if output.shape != query.shape or not torch.isfinite(output).all():
                raise RuntimeError(
                    "FlashAttention dense H100 kernel produced invalid output"
                )
            if varlen.shape != q_flat.shape or not torch.isfinite(varlen).all():
                raise RuntimeError(
                    "FlashAttention varlen H100 kernel produced invalid output"
                )
            expected = torch.cat((output[0, :80], output[1]), dim=0)
            torch.testing.assert_close(varlen, expected, rtol=0.03, atol=0.03)

        report["gpu_runtime_checked"] = True
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["gpu_capability"] = capability
        report["flash_attention_kernel"] = "passed"
        report["flash_attention_varlen_kernel"] = "passed"

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
