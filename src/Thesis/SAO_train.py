import torch
import json
import os
import pytorch_lightning as pl

from typing import Dict, Optional, Union
from prefigure.prefigure import get_all_args, push_wandb_config
from stable_audio_tools.data.dataset import create_dataloader_from_config, fast_scandir
from stable_audio_tools.models import create_model_from_config
from stable_audio_tools.models.utils import copy_state_dict, load_ckpt_state_dict, remove_weight_norm_from_model
from stable_audio_tools.training import create_training_wrapper_from_config, create_demo_callback_from_config

import argparse
import sys
from dataset import BirdDataset, species_sampler
from torch.utils.data import DataLoader
from stable_audio_tools.data.dataset import collation_fn
"""
MODIFIED train.py from https://github.com/stability-ai/stable-audio-tools to work for BirdDataset

Splits: train -> optimisation,  val -> validation loss during training, test -> for final eval
"""
class ExceptionCallback(pl.Callback):
    def on_exception(self, trainer, module, err):
        print(f'{type(err).__name__}: {err}')


class ModelConfigEmbedderCallback(pl.Callback):
    def __init__(self, model_config,  class_mapping):
        self.model_config = model_config
        self.class_mapping = class_mapping

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["model_config"] = self.model_config
        checkpoint["class_mapping"] = self.class_mapping

class FixValidationNoise(pl.Callback):
    # Fix diffusion noise during val loop to ensure consistency
    def __init__(self, seed=0):
        self.seed = seed
        self._cpu_state, self._cuda_state = None, None

    def on_validation_epoch_start(self, trainer, pl_module):
        self._cpu_state = torch.get_rng_state()
        self._cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        # each gpu gets unique seed
        torch.manual_seed(self.seed + trainer.global_rank)
    def on_validation_epoch_end(self, trainer, pl_module):
        torch.set_rng_state(self._cpu_state)
        if self._cuda_state is not None:
            torch.cuda.set_rng_state_all(self._cuda_state)

def make_loader(ds, args, sampler=None, shuffle=False, drop_last=False):
    return DataLoader(ds,
                      batch_size=args.batch_size,
                      sampler=sampler,
                      shuffle=shuffle if sampler is None else False,
                      num_workers=args.num_workers,
                      collate_fn=collation_fn,
                      persistent_workers=args.num_workers > 0,
                      pin_memory=True,
                      drop_last=drop_last
                      )
def main():
    torch.multiprocessing.set_sharing_strategy('file_system')

    # NEW parse DS args first
    bird_parser = argparse.ArgumentParser(add_help=False)
    bird_parser.add_argument('--parquet-path', required=True)
    bird_parser.add_argument('--class-mapping-path', required=True)
    bird_parser.add_argument('--sampler-alpha', type=float, default=0.5)
    bird_parser.add_argument('--jitter', type=float, default=3.0)
    bird_parser.add_argument('--overlap-margin-db', type=float, default=3.0)
    bird_parser.add_argument('--no-val', action='store_true')
    bird_parser.add_argument('--val-seed', type=int, default=0)
    bird_parser.add_argument('--cache-dir', default=None)
    bird_parser.add_argument('--gate-alpha', default="manifest")
    bird_parser.add_argument('--hidden-species', default=None)
    bird_args, remaining_argv = bird_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_argv

    ga = str(bird_args.gate_alpha).lower()
    bird_args.gate_alpha = "manifest" if ga == "manifest" else (None if ga == "none" else float(ga))

    args = get_all_args()
    seed = args.seed

    # Set a different seed for each process if using SLURM
    if os.environ.get("SLURM_PROCID") is not None:
        seed += int(os.environ.get("SLURM_PROCID"))

    pl.seed_everything(seed, workers=True)

    # Get JSON config from args.model_config
    with open(args.model_config) as f:
        model_config = json.load(f)

    with open(bird_args.class_mapping_path,  encoding="utf-8") as f:
        class_mapping = json.load(f)

    # NEW initialize custom DS and DL here

    ds_kwargs = dict(
        parquet_path=bird_args.parquet_path,
        class_mapping_path=bird_args.class_mapping_path,
        sample_size=model_config["sample_size"],
        target_sr=model_config["sample_rate"],
        target_channels=model_config.get("audio_channels", 2),
        jitter=bird_args.jitter,
        overlap_margin_db=bird_args.overlap_margin_db,
        cache_dir=bird_args.cache_dir,
        gate_alpha=bird_args.gate_alpha,
        hidden_path=bird_args.hidden_species
    )

    # train
    train_ds = BirdDataset(split="train", random_crop=True, **ds_kwargs)
    train_dl = make_loader(train_ds, args, sampler=species_sampler(train_ds, alpha=bird_args.sampler_alpha,  seed=seed),
                           drop_last=True)

    # val
    val_ds, val_dl = None, None
    if not bird_args.no_val:
        val_ds = BirdDataset(split="val", random_crop=False, **{**ds_kwargs, "gate_alpha": "manifest"})
        val_dl = make_loader(val_ds, args, shuffle=False, drop_last=False)

    # replaces dataset_config.json
    dataset_config = {
        "dataset_type": "bird_pipeline",
        "parquet_path": bird_args.parquet_path,
        "class_mapping_path": bird_args.class_mapping_path,
        "class_mapping": class_mapping,
        "sampler_alpha": bird_args.sampler_alpha,
        "jitter": bird_args.jitter,
        "overlap_margin_db": bird_args.overlap_margin_db,
        "train_counts": train_ds.counts,
        "train_species": train_ds.anchors.species.value_counts().to_dict(),
        "train_species_soundscape": train_ds.anchors[train_ds.anchors.dataset == "soundscape"].species.value_counts().to_dict(),
        "hidden_species": json.load(open(bird_args.hidden_species)) if bird_args.hidden_species else None,
    }

    val_dataset_config = None
    if val_ds is not None:
        val_dataset_config = {"split": "val", "random_crop":False, "val_seed": bird_args.val_seed,
                              "counts": val_ds.counts, "species": val_ds.anchors.species.value_counts().to_dict()}

    model = create_model_from_config(model_config)

    if args.pretrained_ckpt_path:
        copy_state_dict(model, load_ckpt_state_dict(args.pretrained_ckpt_path))

    if args.remove_pretransform_weight_norm == "pre_load":
        remove_weight_norm_from_model(model.pretransform)

    if args.pretransform_ckpt_path:
        model.pretransform.load_state_dict(load_ckpt_state_dict(args.pretransform_ckpt_path))

    # Remove weight_norm from the pretransform if specified
    if args.remove_pretransform_weight_norm == "post_load":
        remove_weight_norm_from_model(model.pretransform)

    training_wrapper = create_training_wrapper_from_config(model_config, model)

    exc_callback = ExceptionCallback()

    if args.logger == 'wandb':
        logger = pl.loggers.WandbLogger(project=args.name)
        logger.watch(training_wrapper)

        if args.save_dir and isinstance(logger.experiment.id, str):
            checkpoint_dir = os.path.join(args.save_dir, logger.experiment.project, logger.experiment.id, "checkpoints")
        else:
            checkpoint_dir = None
    elif args.logger == 'comet':
        logger = pl.loggers.CometLogger(project_name=args.name)
        if args.save_dir and isinstance(logger.version, str):
            checkpoint_dir = os.path.join(args.save_dir, logger.name, logger.version, "checkpoints")
        else:
            checkpoint_dir = args.save_dir if args.save_dir else None
    else:
        logger = None
        checkpoint_dir = args.save_dir if args.save_dir else None

    ckpt_callback = pl.callbacks.ModelCheckpoint(every_n_train_steps=args.checkpoint_every, dirpath=checkpoint_dir,
                                                 save_top_k=-1)
    save_model_config_callback = ModelConfigEmbedderCallback(model_config, class_mapping)


    if args.val_dataset_config:
        demo_callback = create_demo_callback_from_config(model_config, demo_dl=val_dl)
    else:
        demo_callback = create_demo_callback_from_config(model_config, demo_dl=train_dl)

    callbacks = [ckpt_callback, demo_callback, exc_callback, save_model_config_callback]

    if val_dl is not None:
        callbacks.append(FixValidationNoise(seed=bird_args.val_seed))

    # Combine args and config dicts
    args_dict = vars(args)
    args_dict.update({"model_config": model_config})
    args_dict.update({"dataset_config": dataset_config})
    args_dict.update({"val_dataset_config": val_dataset_config})

    if args.logger == 'wandb':
        logger.experiment.config.update(args_dict, allow_val_change=True)
    elif args.logger == 'comet':
        logger.log_hyperparams(args_dict)

    # Set multi-GPU strategy if specified
    if args.strategy:
        if args.strategy == "deepspeed":
            from pytorch_lightning.strategies import DeepSpeedStrategy
            strategy = DeepSpeedStrategy(stage=2,
                                         contiguous_gradients=True,
                                         overlap_comm=True,
                                         reduce_scatter=True,
                                         reduce_bucket_size=5e8,
                                         allgather_bucket_size=5e8,
                                         load_full_weights=True)
        else:
            strategy = args.strategy
    else:
        strategy = 'ddp_find_unused_parameters_true' if args.num_gpus > 1 else "auto"

    val_args = {}

    if args.val_every > 0:
        val_args.update({
            "check_val_every_n_epoch": None,
            "val_check_interval": args.val_every,
        })

    trainer = pl.Trainer(
        devices="auto",
        accelerator="gpu",
        num_nodes=args.num_nodes,
        strategy=strategy,
        precision=args.precision,
        accumulate_grad_batches=args.accum_batches,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=1,
        max_epochs=10000000,
        default_root_dir=args.save_dir,
        gradient_clip_val=args.gradient_clip_val,
        reload_dataloaders_every_n_epochs=0,
        num_sanity_val_steps=0,  # If you need to debug validation, change this line
        **val_args
    )

    trainer.fit(training_wrapper, train_dl, val_dl, ckpt_path=args.ckpt_path if args.ckpt_path else None)


if __name__ == '__main__':
    main()