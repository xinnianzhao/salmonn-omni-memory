
import os
os.environ["WANDB_PROJECT"] = "salmonn_omni"
import sys
# [Yu] check before release
sys.path.append("/mnt/bn/audio-visual-llm-data5/yuwenyi/playground/audio_visual_llm_2/audio_visual_llm/models")
sys.path.append("/mnt/bn/audio-visual-llm-data3/wangsiyin/TTS/CosyVoice/third_party/Matcha-TTS")
import json
import random
import argparse
import logging
logging.basicConfig(level=logging.WARNING, force=True)

import wandb
import torch
import numpy as np
import torch.backends.cudnn as cudnn

from config import Config
from dist_utils import get_rank, init_distributed_mode, is_main_process
from utils import setup_logger, load_model
from datasets import SALMONN_omni_Dataset
from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description='train parameters')
    parser.add_argument("--cfg-path", type=str, required=True, help='path to configuration file')
    parser.add_argument('--local_rank', default=0, type=int)
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file (deprecate), "
        "change to --cfg-options instead.",
    )

    return parser.parse_args()


def setup_seeds(config):
    seed = config.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True


def main():
    cfg = Config(parse_args())
    model_args, data_args, training_args = cfg.config.model, cfg.config.data, cfg.config.train

    training_args.output_dir = training_args.output_dir.format(training_args.run_name)

    init_distributed_mode(training_args)
    setup_seeds(training_args)

    cfg.pretty_print()
    if is_main_process():
        os.makedirs(training_args.output_dir, exist_ok=True)

        with open(os.path.join(training_args.output_dir, "config.json"), "w") as f:
            json.dump(cfg.to_dict(), f, indent=4, ensure_ascii=False)

        wandb.init(name=training_args.run_name)

    tokenizer, model = load_model(model_args, data_args)

    train_dataset = SALMONN_omni_Dataset(model_args, data_args, tokenizer)

    if training_args.debug_local:
        import pdb; pdb.set_trace()
        x = train_dataset[0]

    trainer = Trainer(
        cfg=training_args,
        model=model,
        dataset=train_dataset,
    )

    trainer.train()


if __name__ == "__main__":
    main()