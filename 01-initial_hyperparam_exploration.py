#!/usr/bin/env ipython
# Script for hyperparameter exploration across multiple deep learning architecturesV
from functools import partial
import pandas as pd
from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts

from epileptology.preprocessing import OverlappingWindowSegmentor
from epileptology.dataloading import CHUMEEGDataset

from epileptology.ml.dl_loop import Trainer, Evaluator
from epileptology.ml.lr_scheduler import LRWarmupScheduler
from epileptology.ml import augmentation
from epileptology.ml.cnn import EEGNet, ShallowConvNet, InceptionTime
from epileptology.ml.convnext import ConvNeXt
from epileptology.ml.rnn import GRUEEG
from epileptology.ml.transformers import ViT, SimpleViT, CCT, EEGViT
from epileptology.utils.parsers import parse_config
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
import torch
from torchvision.transforms import Compose
from rich.console import Console
import wandb


# Project configuration
PROJECT = "dl_eeg"

REDCAP = pd.read_feather("data/redcap_data.feather")
TRAIN_TEST_SPLIT_DATE = "2019-07-15"
TRAIN_VAL_SPLIT = 0.8

BIDS_ROOT = Path("/mnt/c/Users/p0073638/datasets/CHUM_EEG_BIDS")
DATASET_PATH = Path("/home/emilelemoine/data/torch_datasets/dl_eeg")

TEST_DATASET_PATH = Path("tests/test_data/torch_test_dataset")

TRAINING_CONFIG = parse_config("sweep_config.yaml")
N_ITER = 9

TEST = False
LOG_GRADIENTS = False
LOG_PERIOD = 600

SEGMENT_DURATION = 10.0
SFREQ = 200
OVERLAP = 0.9
OUTCOME = "epilepsy"
SWEEP_ID = "augment"

CLINICAL_KEYS = ["age_scaled"]


def train_sweep(
# Single training run with specific hyperparameters from sweep
    train_set,
    eval_set,
    test_set, # equal to eval_set
    model,
    device,
    console,
    wandb_config,
    n_timepoints,
    **trainer_kwargs,
):
    wandb.init(config=wandb_config)

    # Change magnitude for RandAug
    train_set.transforms.transforms[0].m = wandb.config.augment_m

    train_dataloader = torch.utils.data.DataLoader(
        train_set,
        batch_size=wandb.config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    eval_dataloader = torch.utils.data.DataLoader(
        eval_set,
        batch_size=wandb.config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_set,
        batch_size=wandb.config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    if hasattr(wandb.config.model, "n_timepoints"):
        wandb.config.model.n_timepoints = n_timepoints

    classifier = model(**wandb.config.model)
    if not hasattr(wandb.config, "clip_grad_norm"):
        # Set gradient clipping if not specified
        wandb.config.clip_grad_norm = None

    # Setup optimizer and learning rate schedulers
    optimizer = AdamW(classifier.parameters(), **wandb.config.optimizer)
    lr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=13, T_mult=3)
    lr_warmup = LRWarmupScheduler(
        lr_scheduler,  # type: ignore
        by_epoch=False,
        epoch_len=len(train_dataloader),
        warmup_t=int(3000),
        warmup_by_epoch=False,
        warmup_factor=1e-5,
    )

    trainer = Trainer(
        model=classifier,
        optimizer=optimizer,
        lr_scheduler=lr_warmup,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        loss_fn=CrossEntropyLoss,
        device=device,
        max_epochs=wandb.config.max_epochs,
        log_to_wandb=True,
        wandb_config=wandb.config,
        clip_grad_norm=wandb.config.clip_grad_norm,
        distributed=False,
        console=console,
        **trainer_kwargs,
    )
    trainer.train()

    # Evaluate on validation set
    evaluator = Evaluator(
        model=classifier,
        testing=True,
        eval_dataloader=test_dataloader,
        loss_fn=CrossEntropyLoss,
        device=device,
        log_to_wandb=True,
        console=console,
    )
    evaluator.eval()


def main():
    console = Console()

    # Split training and validation sets
    # Exclude EEGs from testing set (i.e. after TRAIN_TEST_SPLIT)
    train_val_redcap = REDCAP[
        (REDCAP.exclude_eeg == False) & (REDCAP.eeg_start_time < TRAIN_TEST_SPLIT_DATE)
    ].sample(frac=1)
    splitting_row = int(TRAIN_VAL_SPLIT * len(train_val_redcap.index))

    # Split and shuffle rows
    train_redcap = train_val_redcap.iloc[0:splitting_row]
    val_redcap = train_val_redcap.iloc[splitting_row:]
    # Ignore test_set

    augment_list = [
        augmentation.BPFilter(sample_freq=SFREQ),
        augmentation.LPFilter(sample_freq=SFREQ),
        augmentation.MaskRectangle(),
        augmentation.MaskChannel(),
        augmentation.ScaleAmpChannel(),
        augmentation.GaussianNoise(),
    ]

    train_transforms = Compose(
        [
            augmentation.RandAugment(1, 5, augment_list),
            augmentation.standard_scale,
            augmentation.Crop(int(SFREQ * SEGMENT_DURATION)),
        ]
    )
    test_transforms = Compose(
        [augmentation.standard_scale, augmentation.Crop(int(SFREQ * SEGMENT_DURATION))]
    )

    dataset_name = f"{OUTCOME}_{int(SEGMENT_DURATION)}s"

    console.log("Segmenting EEGs")
    train_set = CHUMEEGDataset(
        root_dir=DATASET_PATH,
        label=OUTCOME,
        eeg_ids=train_redcap.eeg_id.tolist(),
        segmentor=OverlappingWindowSegmentor(
            window_duration=SEGMENT_DURATION, overlap=OVERLAP
        ),
        name=f"train_{dataset_name}",
        clinical_db=train_redcap,
        clinical_keys=CLINICAL_KEYS,
        load_from=BIDS_ROOT,
        overwrite=False,
        transforms=train_transforms,
        transform_target=None,
    )
    console.log("Training set completed")
    eval_set = CHUMEEGDataset(
        root_dir=DATASET_PATH,
        label=OUTCOME,
        eeg_ids=val_redcap.eeg_id.tolist(),
        segmentor=OverlappingWindowSegmentor(
            window_duration=SEGMENT_DURATION, overlap=OVERLAP
        ),
        name=f"eval_{dataset_name}",
        clinical_db=val_redcap,
        clinical_keys=CLINICAL_KEYS,
        load_from=BIDS_ROOT,
        overwrite=False,
        transforms=test_transforms,
        transform_target=None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.log(f"Using device: {device}")
    console.log(f"Training with {len(train_set):,} samples")

    wandb_config = {
        "n_training_samples": len(train_set),
        "segment_duration": SEGMENT_DURATION,
        "outcome": OUTCOME,
        "sweep_id": SWEEP_ID,
    }

    models = {
        "EEGNet": EEGNet,
        "ShallowConvNet": ShallowConvNet,
        "InceptionTime": InceptionTime,
        "ViT": ViT,
        "SimpleViT": SimpleViT,
        "CCT": CCT,
         "ConvNeXt": ConvNeXt,
        "EEGViT": EEGViT,
    }

    # Iterate over models and perform hyperparam search
    for model_name, sweep_config in TRAINING_CONFIG.items():
        try:
            wandb_config["model_name"] = model_name

            train_func = partial(
                train_sweep,
                train_set=train_set,
                eval_set=eval_set,
                test_set=eval_set,
                model=models[model_name],
                device=device,
                console=console,
                log_period=LOG_PERIOD,
                log_gradients=LOG_GRADIENTS,
                wandb_config=wandb_config,
                n_timepoints=int(SFREQ * SEGMENT_DURATION),
            )

            sweep_name = f"{model_name}-{SWEEP_ID}-{dataset_name}"
            sweep_config["name"] = sweep_name
            sweep_id = wandb.sweep(sweep=sweep_config, project=PROJECT)

            wandb.agent(sweep_id, function=train_func, count=N_ITER)
        except KeyError:
            pass


if __name__ == "__main__":
    main()
