#!/usr/bin/env ipython
"""Deep learning utilities for training and evaluation.
"""

import string
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch import optim
from torch.utils import data
from rich.console import Console
from torch.nn.utils import clip_grad_norm_
from functools import cached_property
import polars as pl
from epileptology.dataloading.EEGSurvDataset import EEGSurvDataset
from epileptology.ml import model_evaluation as me

from epileptology.ml.lr_scheduler import LRWarmupScheduler

import wandb  # type: ignore


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        train_dataloader: data.DataLoader,
        eval_dataloader: data.DataLoader,
        loss_fn: type[nn.modules.loss._Loss],
        device: str,
        max_epochs: int,
        metrics: me.MetricStorage,
        distributed: bool = False,
        lr_scheduler: LRWarmupScheduler | None = None,
        log_period: int = 200,
        clip_grad_norm: float = 1.0,
        log_to_wandb: bool = False,
        wandb_config: dict | None = None,
        console: Console | None = None,
        log_gradients: bool = False,
    ):
        """Training loop for pytorch module.

        Evaluation on validation set is done at each epoch. Logging is
        done with wandb: https://wandb.ai/home
        Args:
            model: PyTorch model
            optimizer: Optimizer
            lr_scheduler: Learning rate scheduler
            train_dataloader: Dataloader with training data
            eval_dataloader: Dataloader with validation data
            loss_fn: Criterion for loss, must be a PyTorch module. same
                        criterion is used for evaluation
            device: Device on which to train the model
            max_epochs: Maximum epochs for training (could be shorter if
                         early dropping is used)
            metrics: MetricStorage object, where each element is a Metric object
                instantiated with the desired logging step
            log_period: Number of steps at which the loop logs gradients.
                        Other metrics are logged at every step.
            clip_grad_norm: Maximum norm of gradient
            log_to_wandb: Wether to log to wandb. If False, logs to file.
                ATTENTION: need to initialize wandb before calling Trainer (wandb.init())
            wandb_config: Configuration dictionary
            console: Console object for better output
            log_gradients: Logs gradients during learning (for debugging purposes)

        Example:
            config = {
            "project": PROJECT,
            "config":
                {
                  "model": "MLPMixer",
                 "optimizer": hyperparam["optimizer"],
                  "lr": hyperparam["lr"],
                 "weight_decay": hyperparam["weight_decay"],
                 "batch_size": hyperparam["batch_size"],
                 "patch_size": hyperparam["patch_size"],
                 "num_blocks": hyperparam["num_blocks"],
                 "embed_dim": hyperparam["embed_dim"],
                 "drop_rate": hyperparam["drop_rate"],
                 "activation": hyperparam["activation"],
                    }
            }

            model = MLPMixer(
                num_classes=10,
                img_size=32,
                patch_size = hyperparam["patch_size"],
                embed_dim = int(hyperparam["embed_dim"]),
                num_blocks = hyperparam["num_blocks"],
                drop_rate = hyperparam["drop_rate"],
                activation = hyperparam['activation'],
            )
            model.to(device)

            optimizer = hyperparam["optimizer"](model.parameters(),
                                             lr = hyperparam["lr"],
                                             weight_decay=hyperparam["weight_decay"])
            lr_scheduler = None

            train_dataloader = DataLoader(train_set,
                                          batch_size=int(hyperparam["batch_size"]),
                                          shuffle=True,
                                          drop_last=True, pin_memory=True, num_workers=4)
            valid_dataloader = DataLoader(val_set,
                                          batch_size=int(hyperparam["batch_size"]),
                                          shuffle=False, drop_last=False, num_workers=4)
            test_dataloader = DataLoader(test_set,
                                         batch_size=int(hyperparam["batch_size"]),
                                         shuffle=False, drop_last=False, num_workers=4)
            metrics = MetricStorage(
                Accuracy(logging_steps=["train", "val"]),
                AggAUROC("val"),
            )


            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                train_dataloader=train_dataloader,
                eval_dataloader=valid_dataloader,
                loss_fn=CrossEntropyLoss,
                device=device,
                max_epochs = MAX_EPOCHS,
                metrics=metrics,
                lr_scheduler=lr_scheduler,
                log_to_wandb = True,
                wandb_config = config,
            )

            trainer.train()

        """
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.metrics = metrics
        self.log_period = log_period
        self.clip_grad_norm = clip_grad_norm
        self.loss_fn = loss_fn
        self.device = device
        self.console = console

        # These will be updated during iteration
        self.epoch: int
        # An iteration is an iteration of dataloader, i.e. an
        # optimization step or a single batch
        self.inner_iter: int
        self._data_iter = iter(train_dataloader)

        self.max_epochs = max_epochs

        # TODO: Not implemented: add hooks to training
        self._hooks: list = []

        self.log_to_wandb = log_to_wandb

        if self.log_to_wandb:
            self.wandb_config = wandb_config
            self.log_gradients = log_gradients
            self.init_wandb()

        self.init_logger()

        # TODO: Initialize model for distributed training: Not implemented
        # Look at https://github.com/facebookresearch/simsiam/blob/main/main_simsiam.py
        # for distributed code
        self.distributed = distributed
        if distributed:
            sync_bn_module = nn.SyncBatchNorm.convert_sync_batchnorm(model)
            self.model = DDP(sync_bn_module, device_ids=[device])
            self.model.to(device)

        else:
            self.model.to(device)
            # self.model = torch.compile(self.model) # Should increase speed

        self.std_log(f"Initialized {str(model)}", rule=True)
        self._wandb_log({"Trainable params": self.trainable_params})

    @property
    def cur_iter(self) -> int:
        """The current iteration ranged in [0, max_iters - 1]."""
        return self.epoch * self._n_iter + self.inner_iter

    @property
    def _n_iter(self) -> int:
        """The total number of iterations or (steps or batches)"""
        return len(self.train_dataloader)

    @property
    def lr(self) -> float:
        """The learning rate of the first parameter group."""
        return self.optimizer.param_groups[0]["lr"]

    @property
    def trainable_params(self) -> int:
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return int(n_params)

    def std_log(self, msg, rule=False, **kwargs):
        if self.log_to_stdout and rule == False:
            self.console.log(msg, **kwargs)
        elif self.log_to_stdout and rule == True:
            self.console.rule(msg, **kwargs)
        else:
            print(msg)

    def _wandb_log(self, log_dict, **kwargs):
        if self.log_to_wandb:
            wandb.log(log_dict, **kwargs)

    def register_hooks(self):
        raise NotImplementedError

    def init_logger(self):
        if self.console is None:
            self.console = Console()
        self.log_to_stdout = True

    def init_wandb(self):
        """Initialize WandB run. Need WandB account"""
        # wandb.init is done outside the Trainer because for sweeps,
        # must be done before accessing parameters
        # with wandb.init(config=wandb_config)

        if self.log_gradients:
            wandb.watch(self.model, log_freq=self.log_period)

    def train_one_iter(self):
        """Train one iteration of dataloader (single batch)"""

        iter_start_time = time.perf_counter()

        #################
        # Reset gradients
        #################
        self.optimizer.zero_grad()

        #################
        # Load data
        #################
        # Calculate dataloading time
        data_start_time = time.perf_counter()
        try:
            input_data, labels, _ = next(self._data_iter)
        except StopIteration:
            self._data_iter = iter(self.train_dataloader)
            input_data, labels, _ = next(self._data_iter)
        data_time = time.perf_counter() - data_start_time  # to device

        # Load data on device
        if isinstance(input_data, tuple | list):
            input_data = torch.utils._pytree.tree_map_only(
                torch.Tensor, lambda t: t.to(self.device), input_data
            )
        else:
            input_data = input_data.to(self.device)
        labels = labels.to(self.device)

        #################
        # Forward pass
        #################
        predictions = self.model(input_data)
        # Return loss averaged over all inputs
        loss = self.loss_fn()(predictions, labels)

        #################
        # Backpropagation
        #################
        loss.backward()
        if self.clip_grad_norm:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
        self.optimizer.step()

        #################
        # Log metrics
        #################
        iter_time = time.perf_counter() - iter_start_time

        if (self.cur_iter + 1) % self.log_period == 0:
            self.std_log(
                f"[TRAIN] Epoch: {self.epoch}, Iter: {self.cur_iter}, Loss: {loss.item():.5f}"
            )
            self._wandb_log(
                # Dictionary with metrics + training data
                {
                    **self.metrics.log_metrics(
                        predictions=predictions.detach().cpu(),
                        labels=labels.cpu(),
                        current_step="train",
                    ),
                    **{
                        "train/loss": loss,
                        "train/lr": self.lr,
                        "train/iter_time": iter_time,
                        "train/data_time": data_time,
                    },
                },
                step=self.cur_iter,
            )

    def train_one_epoch(self):
        """Train one epoch (iterate over entire dataset)"""
        self.std_log(f"Starting Epoch {self.epoch}", rule=True)

        # Set model in training mode
        self.model.train()

        # Iterate over dataset
        for self.inner_iter in range(self._n_iter):
            self.train_one_iter()
            if self.lr_scheduler is not None:
                self.lr_scheduler.iter_update()

        # Validate on eval set
        epoch_evaluator = Evaluator(
            model=self.model,
            eval_dataloader=self.eval_dataloader,
            loss_fn=self.loss_fn,
            device=self.device,
            metrics=self.metrics,
            epoch=self.epoch,
            testing=False,
            log_to_wandb=self.log_to_wandb,
            console=self.console,
        )
        epoch_evaluator.eval()

    def train(self):
        """Train for duration of max epochs"""
        for self.epoch in range(self.max_epochs):
            self.train_one_epoch()
            if self.lr_scheduler is not None:
                self.lr_scheduler.epoch_update()


class Evaluator:
    def __init__(
        self,
        model: nn.Module,
        eval_dataloader: data.DataLoader,
        loss_fn,
        device: str,
        metrics: me.MetricStorage,
        epoch: int | None = None,
        testing=False,
        log_to_wandb=True,
        log_pred_path: Path | None = None,
        console: Console | None = None,
        **kwargs,
    ):
        """Evaluator for Pytorch model.

        Args:
            testing: Testing mode (independant dataset). If False: validation
                     mode, where the evaluation is part of a training.
        """
        self.model = model.to(device)
        self.eval_dataloader = eval_dataloader
        self.loss_fn = loss_fn
        self.device = device
        self.metrics = metrics
        self.console = console
        if self.console is not None:
            self.log_to_stdout = True
        else:
            self.log_to_stdout = False
        self.testing = testing
        self.log_to_wandb = log_to_wandb
        self.epoch = epoch

        if type(log_pred_path) is str:
            log_pred_path = Path(log_pred_path)
        self.log_pred_path = log_pred_path

        # These will be updated during iteration
        self.inner_iter: int
        self._data_iter = iter(eval_dataloader)

        self.dataset = eval_dataloader.dataset  # type: ignore

        # Accuracy will be computed over entire dataset
        self.loss = 0

        # Initialize lists to hold true labels and predicted probabilities
        self.idx = []
        # Must make these into torch Tensors
        self.labels: list = []
        self.predictions: list = []

    @property
    def _n_iter(self) -> int:
        """The current iteration ranged in [0, max_iters - 1]."""
        return len(self.eval_dataloader)

    @cached_property
    def sessions(self) -> pl.Series:
        sessions = self.dataset.tabular_data.select(pl.col("session").gather(self.idx))  # type: ignore
        return sessions.get_columns()[0]

    @property
    def pred_df(self):
        """Generate dataframe with predictions, labels, and session ID"""

        # Prediction DF
        pred_array = torch.vstack(self.predictions).numpy()

        # For classification problems
        if len(self.dataset.label_names) == 1:
            pred_array = me.get_probabilites(pred_array).numpy()
            pred_names = ["y_pred"]
        elif type(self.dataset) is EEGSurvDataset:
            pred_array = me.predict_hazard(pred_array).numpy()
            pred_names = [f"{i:.0f}" for i in self.dataset.cuts]
        else:
            raise ValueError("Cannot save predictions to file: invalid label format")

        pred_df = pl.DataFrame(pred_array, schema=pred_names)

        label_df = self.dataset.tabular_data.select(pl.all().gather(self.idx)).drop(
            "eeg_index"
        )

        df = pl.concat([label_df, pred_df], how="horizontal")

        if type(self.dataset) is EEGSurvDataset:
            df = df.melt(
                value_vars=pred_names,
                id_vars=label_df.columns,
                variable_name="time_pred",
                value_name="hazard_pred",
            )

        return df

    def std_log(self, msg, rule=False):
        if self.log_to_stdout and rule == False:
            self.console.log(msg)
        elif self.log_to_stdout and rule == True:
            self.console.rule(msg)
        else:
            print(msg)

    def _wandb_log(self, log_dict, **kwargs):
        if self.log_to_wandb:
            wandb.log(log_dict, **kwargs)

    def _log_wandb_eval_metrics(self):
        self._wandb_log(
            {
                **self.metrics.log_metrics(
                    predictions=torch.stack(self.predictions),
                    labels=torch.Tensor(self.labels),
                    current_step="val",
                    sessions=self.sessions,
                    dataset=self.dataset,
                ),
                **{
                    "val/loss": self.loss,
                    "epoch": self.epoch,
                },
            }
        )

    def _log_wandb_summary(self):
        """Update wandb run summary at end of testing"""
        wandb.run.summary.update(  # type: ignore
            self.metrics.log_metrics(
                predictions=torch.stack(self.predictions),
                labels=torch.Tensor(self.labels),
                current_step="test",
                sessions=self.sessions,
                dataset=self.dataset,
            )
        )

    def write_pred_to_file(self):
        if self.log_to_wandb:
            run_name = wandb.run.id  # type: ignore
        else:
            run_name = "".join(
                random.choice(string.ascii_lowercase + string.digits) for _ in range(8)
            )

        self.log_pred_path: Path

        self.log_pred_path.mkdir(parents=True, exist_ok=True)
        prediction_file = self.log_pred_path / f"{run_name}_test_predictions.parquet"
        self.pred_df.write_parquet(prediction_file)

    def eval_one_iter(self):
        "Evaluate model over a single validation batch (iteration over dataset)"
        try:
            input_data, labels, idx = next(self._data_iter)
        except StopIteration:
            self._data_iter = iter(self.eval_dataloader)
            input_data, labels, idx = next(self._data_iter)

        # Load data on device
        if isinstance(input_data, tuple | list):
            input_data = torch.utils._pytree.tree_map_only(
                torch.Tensor, lambda t: t.to(self.device), input_data
            )
        else:
            input_data = input_data.to(self.device)
        labels = labels.to(self.device)

        predictions = self.model(input_data)
        loss = self.loss_fn()(predictions, labels)

        self.loss += loss / self._n_iter

        self.idx.extend(idx)
        self.predictions.extend(predictions.detach().cpu())
        self.labels.extend(labels.cpu().numpy())

    def eval(self):
        self.model.eval()
        with torch.no_grad():
            for self.inner_iter in range(self._n_iter):
                self.eval_one_iter()

        if not self.testing:
            self._log_wandb_eval_metrics()

        if self.testing:
            if self.log_to_wandb:
                self._log_wandb_summary()

            if self.log_pred_path is not None:
                self.write_pred_to_file()

            self.std_log("Finished run", rule=True)
