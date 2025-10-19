#!/usr/bin/env ipython
from pathlib import Path
from time import sleep
from rich.console import Console
from torch.utils.data.dataloader import DataLoader
import wandb
from torch import nn
from epileptology.ml.dl_loop import Trainer, Evaluator
from epileptology.ml.lr_scheduler import LRWarmupScheduler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.optim import AdamW
from epileptology.dataloading.EEGDataset import EEGDataset
from epileptology.ml.model_evaluation import MetricStorage


def train_sweep(
    train_set: EEGDataset,
    eval_set: EEGDataset,
    test_set: EEGDataset,
    model: type[nn.Module],
    loss: type[nn.modules.loss._Loss],
    device: str,
    metrics: MetricStorage,
    lr_scheduler_t_0=13,
    lr_scheduler_t_mult=3,
    lr_scheduler_warmup_t=3000,
    randaug_index: int | None = None,
    console: Console | None = None,
    wandb_config: dict | None = None,
    log_pred_path: Path | None = None,
    **trainer_kwargs,
):
    """Wrapper for hyperparameter sweep using WandB

    Args:
        train_set: training set
        eval_set: validation_set
        test_set: testing set
        model: ML model, not initialized
        loss: Loss function, not initialized
        device: training/testing device ("cpu", "gpu", or a PyTorch device object)
        metrics: MetricStorage with metrics to log
        lr_scheduler_t_0: Time (in Epochs) of first restart
        lr_scheduler_t_mult: Factor of time increase between each restart
        lr_scheduler_warmup_t: Number of warmup iteration
        randaug_index: If using randaugment, position of randaugment in the transform
            list
        console: Console for pretty stdout printing
        wandb_config: Config for the sweep search
        log_pred_path: path to the desired location for logging predictions in the
            testing set
    """

    wandb.init(config=wandb_config)

    # Change magnitude for RandAug
    if randaug_index:
        train_set.transforms.transforms[randaug_index].m = wandb.config.augment_m

    train_dataloader = DataLoader(
        train_set,
        batch_size=wandb.config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    eval_dataloader = DataLoader(
        eval_set,
        batch_size=wandb.config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    test_dataloader = DataLoader(
        test_set,
        batch_size=wandb.config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    classifier = model(**wandb.config.model)
    if not hasattr(wandb.config, "clip_grad_norm"):
        wandb.config.clip_grad_norm = None

    # Normalize LR for the batch size across all sweep iterations
    # Goyal, P. et al. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour
    if hasattr(wandb.config.optimizer, "lr"):
        lr = wanbd.config.optimizer["lr"]
        wanbd.config.optimizer["lr"] = lr * wandb.config.batch_size / 256

    optimizer = AdamW(classifier.parameters(), **wandb.config.optimizer)
    lr_scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=lr_scheduler_t_0, T_mult=lr_scheduler_t_mult
    )
    lr_warmup = LRWarmupScheduler(
        lr_scheduler,  # type: ignore
        by_epoch=False,
        epoch_len=len(train_dataloader),
        warmup_t=int(lr_scheduler_warmup_t),
        warmup_by_epoch=False,
        warmup_factor=1e-5,
    )
    # model_instance = torch.nn.DataParallel(model_instance)

    trainer = Trainer(
        model=classifier,
        optimizer=optimizer,
        lr_scheduler=lr_warmup,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        loss_fn=loss,
        device=device,
        metrics=metrics,
        max_epochs=wandb.config.max_epochs,
        log_to_wandb=True,
        wandb_config=wandb.config,
        clip_grad_norm=wandb.config.clip_grad_norm,
        console=console,
        **trainer_kwargs,
    )
    trainer.train()

    evaluator = Evaluator(
        model=classifier,
        eval_dataloader=test_dataloader,
        loss_fn=loss,
        device=device,
        metrics=metrics,
        testing=True,
        log_to_wandb=True,
        log_pred_path=log_pred_path,
        console=console,
        **trainer_kwargs,
    )

    evaluator.eval()

    # Pause between iterations
    sleep(60 * 3)
