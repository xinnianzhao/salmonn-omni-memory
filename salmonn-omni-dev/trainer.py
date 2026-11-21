
import os
import json
import logging
from pathlib import Path
from collections import OrderedDict

import wandb
import torch
import deepspeed
from torch.utils.data import DataLoader, DistributedSampler

from dist_utils import get_world_size, get_rank, is_dist_avail_and_initialized, is_main_process
from logger import MetricLogger, SmoothedValue
from utils import prepare_sample, IterLoader, Collator


class Trainer:
    def __init__(self, cfg, model, dataset):
        self.config = cfg
        ds_params = json.load(open(cfg.ds_cfg_path))

        self.gradient_accumulation_steps = ds_params['gradient_accumulation_steps']
        self.total_steps = ds_params["scheduler"]["params"]["total_num_steps"]
        self.logging_steps = cfg.logging_steps 
        self.save_steps = cfg.save_steps

        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if is_dist_avail_and_initialized():
            sampler = DistributedSampler(
                dataset,
                shuffle=True, # modified is_train
                num_replicas=get_world_size(),
                rank=get_rank()
            )
        else:
            sampler = None

        self.dataloader = IterLoader(
            DataLoader(
                dataset,
                batch_size=ds_params["train_micro_batch_size_per_gpu"],
                num_workers=cfg.num_workers,
                pin_memory=True,
                sampler=sampler,
                shuffle=sampler is None,
                collate_fn=Collator(debug=cfg.debug_local),
                drop_last=True,
            ),
            use_distributed=True
        )

        self.model = model
        for name, module in self.model.named_children():
            if hasattr(module, "gradient_checkpointing_enable"):
                print(f"{name} has gradient_checkpointing_enable")
                try:
                    module.config.use_cache = False
                    module.enable_input_require_grads()
                    module.gradient_checkpointing_enable()
                except Exception as e:
                    print(e)

        self.ds_engine, self.optimizer, _, _ = deepspeed.initialize(
            model=self.model,
            model_parameters=self.model.parameters(),
            config_params=ds_params,
            dist_init_required=True,
            args={
                "local_rank": cfg.rank,
            }
        )

        if cfg.get("speech_encoder_fp32", False):
            self.model.speech_encoder.to(torch.float32)

    def train(self):
        self.model.train()

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))

        header = "Train - Total Steps: {}".format(self.total_steps)
        
        for i in metric_logger.log_every(range(self.total_steps * self.gradient_accumulation_steps), self.logging_steps, header=header):
            if i >= self.total_steps * self.gradient_accumulation_steps:
                break

            samples = next(self.dataloader)
            samples = prepare_sample(samples)

            outputs = self.ds_engine(**samples)
            loss = outputs["loss"]
            
            latent_loss = None
            if isinstance(outputs, dict) and "latent_loss" in outputs:
                latent_loss = outputs["latent_loss"]
            elif hasattr(outputs, "latent_loss"):
                latent_loss = outputs.latent_loss

            duplex_loss = None
            if isinstance(outputs, dict) and "duplex_loss" in outputs:
                duplex_loss = outputs["duplex_loss"]
            elif hasattr(outputs, "duplex_loss"):
                duplex_loss = outputs.duplex_loss

            self.ds_engine.backward(loss)
            self.ds_engine.step()

            metric_logger.update(loss=loss.item())
            if latent_loss is not None:
                if "latent_loss" not in metric_logger.meters:
                    metric_logger.add_meter("latent_loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))
                metric_logger.update(latent_loss=latent_loss.item())
            if duplex_loss is not None:
                if "duplex_loss" not in metric_logger.meters:
                    metric_logger.add_meter("duplex_loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))
                metric_logger.update(duplex_loss=duplex_loss.item())
            metric_logger.update(lr=self.ds_engine.get_lr()[0])

            if (i + 1) % (self.logging_steps * self.gradient_accumulation_steps) == 0:
                if is_main_process():
                    log_dict = {
                        "train/loss": loss.item(),
                        "train/learning_rate": self.ds_engine.get_lr()[0]
                    }
                    if latent_loss is not None:
                        log_dict["train/latent_loss"] = latent_loss.item()
                    if duplex_loss is not None:
                        log_dict["train/duplex_loss"] = duplex_loss.item()

                    wandb.log(
                        log_dict,
                        step=i // self.gradient_accumulation_steps
                    )

            if (i + 1) % (self.save_steps * self.gradient_accumulation_steps) == 0:
                self.save_checkpoint(i // self.gradient_accumulation_steps)

    def save_checkpoint(self, step):
        if self.ds_engine.zero_gather_16bit_weights_on_model_save():
            checkpoint = self._zero3_consolidated_16bit_state_dict()
        else:
            checkpoint = OrderedDict()
            for k, v in self.ds_engine.module.named_parameters():
                if v.requires_grad:
                    checkpoint[k] = v.detach().cpu()
        save_obj = {
            "model": checkpoint
        }
        save_to = os.path.join(
            self.output_dir,
            "checkpoint_{}.pth".format(step),
        )
        if is_main_process():
            logging.info("Saving checkpoint at step {} to {}.".format(step, save_to))
            torch.save(save_obj, save_to)