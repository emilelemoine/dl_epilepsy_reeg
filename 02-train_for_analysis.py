#!/usr/bin/env ipython

from time import sleep
import pandas as pd
from pathlib import Path

from torch.optim.adamw import AdamW

from epileptology.preprocessing import OverlappingWindowSegmentor
from epileptology.dataloading.EEGDataset import CHUMEEGDataset
from epileptology.ml import model_evaluation as me
from epileptology.ml.dl_loop import Trainer, Evaluator
from epileptology.ml.lr_scheduler import LRWarmupScheduler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from epileptology.ml import augmentation
from epileptology.ml.models.cnn import ShallowConvNet, InceptionTime
from epileptology.ml.models.convnext import ConvNeXt
from epileptology.ml.models.transformers import ViT1d, SimpleViT1d
from epileptology.utils.parsers import parse_config
from torch.nn import CrossEntropyLoss
from torch.utils.data.dataloader import DataLoader
import torch
from torchvision.transforms import Compose
from rich.console import Console
import wandb

config = parse_config("proj_config.yaml")

PROJECT = config["project"]

REDCAP = pd.read_feather(config["data"]["clinical"])
TRAIN_TEST_SPLIT_DATE = config["data"]["train_test_split_date"]
TRAIN_VAL_SPLIT = config["data"]["train_val_split"]

BIDS_ROOT = Path(config["data"]["bids_root"])
DATASET_PATH = Path(config["data"]["dataset_path"])
PREDICTION_PATH = Path(config["data"]["prediction_path"])
MODEL_PATH = Path(config["data"]["model_path"])

TEST_DATASET_PATH = Path("tests/test_data/torch_test_dataset")

OUTCOME = config["data"]["outcome"]

TRAINING_CONFIG = parse_config(config["data"]["sweep_config"])
N_ITER = config["dl"]["sweep_n_iter"]
N_EPOCHS = config["dl"]["n_epochs"]
MODELS = config["models"]
LR_SCHEDULER_T_0 = config["dl"]["lr_scheduler_t_0"]
LR_SCHEDULER_T_MULT = config["dl"]["lr_scheduler_t_mult"]
LR_SCHEDULER_WARMUP_T = config["dl"]["lr_scheduler_warmup_t"]

LOG_PERIOD = config["dl"]["log_period"]

SEGMENT_DURATION = config["eeg_processing"]["segment_duration"]
SFREQ = config["eeg_processing"]["sfreq"]
OVERLAP = config["eeg_processing"]["overlap"]

EXPERIENCE_ID = config["dl"]["experience_id"]

CLINICAL_KEYS = None


def main():
    console = Console()

    train_val_redcap = REDCAP[
        (REDCAP.exclude_eeg == False) & (REDCAP.eeg_start_time < TRAIN_TEST_SPLIT_DATE)
    ].sample(frac=1, random_state=1)
    splitting_row = int(TRAIN_VAL_SPLIT * len(train_val_redcap.index))

    # Split and shuffle rows
    train_redcap = train_val_redcap.iloc[0:splitting_row]
    val_redcap = train_val_redcap.iloc[splitting_row:]
    test_redcap = REDCAP[
        (REDCAP.exclude_eeg == False) & (REDCAP.eeg_start_time >= TRAIN_TEST_SPLIT_DATE)
    ]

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
            augmentation.standard_scale,
            augmentation.Crop(SFREQ * SEGMENT_DURATION),
        ]
    )
    test_transforms = Compose(
        [augmentation.standard_scale, augmentation.Crop(SFREQ * SEGMENT_DURATION)]
    )

    metrics = me.MetricStorage(
        me.Accuracy(["train", "val", "test"]),
        me.AUROC(["val", "test"]),
        me.AggAUROC(["val", "test"], agg_fun="median"),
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
        overwrite_labels=True,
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
        overwrite_labels=True,
        transforms=test_transforms,
        transform_target=None,
    )
    test_set = CHUMEEGDataset(
        root_dir=DATASET_PATH,
        label=OUTCOME,
        eeg_ids=test_redcap.eeg_id.tolist(),
        segmentor=OverlappingWindowSegmentor(
            window_duration=SEGMENT_DURATION, overlap=OVERLAP
        ),
        name=f"test_{dataset_name}",
        clinical_db=test_redcap,
        clinical_keys=CLINICAL_KEYS,
        load_from=BIDS_ROOT,
        overwrite=False,
        overwrite_labels=True,
        transforms=test_transforms,
        transform_target=None,
    )

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    console.log(f"Using device: {device}")
    console.log(f"Training with {len(train_set):,} samples")

    wandb_config = {
        "n_training_samples": len(train_set),
        "segment_duration": SEGMENT_DURATION,
        "outcome": OUTCOME,
        "experience_id": EXPERIENCE_ID,
        "max_epochs": N_EPOCHS,
    }

    models = {
        "InceptionTime_small": InceptionTime,
        "InceptionTime_large": InceptionTime,
        "ShallowConvNet": ShallowConvNet,
        "ViT1d_Linear_small_200": ViT1d,
        "ViT1d_Linear_large_50": ViT1d,
        "ViT1d_Conv1d_small_200": ViT1d,
        "ViT1d_Conv1d_large_50": ViT1d,
        "SimpleViT1d_Linear_small_200": SimpleViT1d,
        "SimpleViT1d_Linear_large_50": SimpleViT1d,
        "SimpleViT1d_Conv1d_small_200": SimpleViT1d,
        "SimpleViT1d_Conv1d_large_50": SimpleViT1d,
        "ConvNeXt_small": ConvNeXt,
        "ConvNeXt_large": ConvNeXt,
        "ConvNeXt_huge": ConvNeXt,

    }

    for model_name in MODELS:
        for do_augment in [False, True]:
            training_config = TRAINING_CONFIG[model_name]
            wandb_config["model_name"] = model_name
            model = models[model_name]

            training_config["model"].update(
                {
                    "n_class": 2,
                    "n_timepoints": int(SFREQ * SEGMENT_DURATION),
                }
            )
            wandb_config.update({"augment": do_augment})
            wandb_config.update(training_config)

            if do_augment:
                train_transforms = Compose(
                    [
                        augmentation.RandAugment(
                            1, wandb_config["randaug_m"], augment_list
                        ),
                        augmentation.standard_scale,
                        augmentation.Crop(SFREQ * SEGMENT_DURATION),
                    ]
                )
                train_set.transforms = train_transforms

            train_dataloader = DataLoader(
                train_set,
                batch_size=wandb_config["batch_size"],
                shuffle=True,
                num_workers=0,
            )
            eval_dataloader = DataLoader(
                eval_set,
                batch_size=wandb_config["batch_size"],
                shuffle=True,
                num_workers=0,
            )
            test_dataloader = DataLoader(
                test_set,
                batch_size=wandb_config["batch_size"],
                shuffle=False,
                num_workers=0,
            )

            classifier = model(**wandb_config["model"])
            if not hasattr(wandb_config, "clip_grad_norm"):
                wandb_config["clip_grad_norm"] = None

            # Normalize LR for the batch size across all sweep iterations
            # Goyal, P. et al. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour
            if hasattr(wandb_config["optimizer"], "lr"):
                lr = wandb_config["optimizer"]["lr"]
                wandb_config["optimizer"]["lr"] = lr * wandb_config["batch_size"] / 256
            optimizer = AdamW(classifier.parameters(), **wandb_config["optimizer"])
            lr_scheduler = CosineAnnealingWarmRestarts(
                optimizer, T_0=LR_SCHEDULER_T_0, T_mult=LR_SCHEDULER_T_MULT
            )
            lr_warmup = LRWarmupScheduler(
                lr_scheduler,  # type: ignore
                by_epoch=False,
                epoch_len=len(train_dataloader),
                warmup_t=int(LR_SCHEDULER_WARMUP_T),
                warmup_by_epoch=False,
                warmup_factor=1e-5,
            )

            experience_name = f"{EXPERIENCE_ID}-{dataset_name}"
            if do_augment:
                experience_name += "-augment"
            run = wandb.init(
                config=wandb_config,
                project=PROJECT,
                tags=[EXPERIENCE_ID],
                group=experience_name,
            )

            trainer = Trainer(
                model=classifier,
                optimizer=optimizer,
                lr_scheduler=lr_warmup,
                train_dataloader=train_dataloader,
                eval_dataloader=eval_dataloader,
                loss_fn=CrossEntropyLoss,
                device=device,
                metrics=metrics,
                max_epochs=N_EPOCHS,
                log_to_wandb=True,
                wandb_config=wandb_config,
                clip_grad_norm=wandb.config.clip_grad_norm,
                console=console,
            )
            trainer.train()

            evaluator = Evaluator(
                model=classifier,
                eval_dataloader=test_dataloader,
                loss_fn=CrossEntropyLoss,
                device=device,
                metrics=metrics,
                testing=True,
                log_to_wandb=True,
                log_pred_path=PREDICTION_PATH,
                console=console,
            )

            evaluator.eval()

            # Save model
            model_filename = model_name + "_" + experience_name + "_" + run.name  + ".pt"

            MODEL_PATH.mkdir(parents=True, exist_ok=True)
            torch.save(classifier.state_dict(), MODEL_PATH / model_filename)

            # To load:
            # model = TheModelClass(*args, **kwargs)
            # model.load_state_dict(torch.load(PATH))
            # model.eval()

            wandb.finish()

            # Pause between iterations
            sleep(60 * 3)


if __name__ == "__main__":
    main()
