import os
import copy
import torch


class Callback:
    """Base class for training callbacks."""

    def on_train_epoch_start(self, trainer, model):
        pass

    def on_train_epoch_end(self, trainer, model):
        pass

    def on_validation_start(self, trainer, model):
        pass

    def on_validation_end(self, trainer, model):
        pass


class Trainer:
    """Pure PyTorch trainer that mirrors the Lightning Trainer API used in mlcolvar.

    Parameters
    ----------
    max_epochs : int
        Maximum number of training epochs.
    callbacks : Callback or list[Callback], optional
        Training callbacks.
    logger : object or bool or None, optional
        Ignored (kept for API compatibility).
    enable_checkpointing : bool
        Whether to save checkpoints at the end of training.
    default_root_dir : str, optional
        Root directory for checkpoints.
    enable_progress_bar : bool
        Whether to print epoch progress.
    enable_model_summary : bool
        Ignored (kept for API compatibility).
    log_every_n_steps : int
        Ignored (kept for API compatibility).
    accelerator : str
        Device type: 'cpu', 'gpu', or 'auto'.
    limit_val_batches : int or float
        If 0, skip validation entirely.
    num_sanity_val_steps : int
        Number of sanity validation steps before training.
    """

    def __init__(
        self,
        max_epochs=1,
        callbacks=None,
        logger=None,
        enable_checkpointing=False,
        default_root_dir=None,
        enable_progress_bar=True,
        enable_model_summary=True,
        log_every_n_steps=50,
        accelerator="auto",
        limit_val_batches=1.0,
        num_sanity_val_steps=2,
    ):
        self.max_epochs = max_epochs
        self.enable_checkpointing = enable_checkpointing
        self.default_root_dir = default_root_dir or "."
        self.enable_progress_bar = enable_progress_bar
        self.limit_val_batches = limit_val_batches
        self.num_sanity_val_steps = num_sanity_val_steps

        # normalise callbacks
        if callbacks is None:
            self._callbacks = []
        elif isinstance(callbacks, Callback):
            self._callbacks = [callbacks]
        else:
            self._callbacks = list(callbacks)

        # device
        if accelerator in ("auto", "gpu"):
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(accelerator)

        # state
        self.current_epoch = 0
        self.global_step = 0
        self.callback_metrics: dict = {}
        self.sanity_checking = False
        self.datamodule = None
        self.optimizers = []
        self.lr_scheduler_configs = []

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def fit(self, model, datamodule):
        """Run the full training loop."""
        self.datamodule = datamodule

        # attach trainer reference so model.setup() can access self.trainer.datamodule
        model.trainer = self

        # setup datamodule
        datamodule.setup("fit")

        # model setup (e.g. initialise transforms)
        model.setup(stage="fit")

        # move model to device
        model.to(self._device)

        # configure optimisers / schedulers
        opt_result = model.configure_optimizers()
        if isinstance(opt_result, tuple) and len(opt_result) == 2:
            self.optimizers = list(opt_result[0])
            self.lr_scheduler_configs = list(opt_result[1])
        elif isinstance(opt_result, list):
            self.optimizers = opt_result
            self.lr_scheduler_configs = []
        else:
            self.optimizers = [opt_result]
            self.lr_scheduler_configs = []

        # data loaders
        train_loader = datamodule.train_dataloader()
        has_val = self.limit_val_batches != 0
        val_loader = None
        if has_val:
            try:
                val_loader = datamodule.val_dataloader()
            except (NotImplementedError, AttributeError):
                has_val = False

        # sanity validation
        if has_val and val_loader is not None and self.num_sanity_val_steps > 0:
            self.sanity_checking = True
            self._run_validation(model, val_loader, max_batches=self.num_sanity_val_steps)
            self.sanity_checking = False

        # training loop
        for epoch in range(self.max_epochs):
            self.current_epoch = epoch
            model.train()

            for cb in self._callbacks:
                cb.on_train_epoch_start(self, model)

            for batch_idx, batch in enumerate(train_loader):
                batch = self._to_device(batch)
                for opt in self.optimizers:
                    opt.zero_grad()
                loss = model.training_step(batch, batch_idx)
                # collect logged metrics
                self._collect_metrics(model)
                if loss is not None:
                    loss.backward()
                for opt in self.optimizers:
                    opt.step()
                self.global_step += 1

            # step schedulers
            for sched_cfg in self.lr_scheduler_configs:
                scheduler = sched_cfg["scheduler"]
                monitor = sched_cfg.get("monitor")
                if monitor is not None:
                    metric_val = self.callback_metrics.get(monitor)
                    if metric_val is not None:
                        scheduler.step(metric_val)
                else:
                    scheduler.step()

            # validation
            if has_val and val_loader is not None:
                self._run_validation(model, val_loader)

            for cb in self._callbacks:
                cb.on_train_epoch_end(self, model)

            # save checkpoint after each epoch
            if self.enable_checkpointing:
                self._save_checkpoint(model)

        # Match Lightning behavior: current_epoch = max_epochs after training
        self.current_epoch = self.max_epochs

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _run_validation(self, model, val_loader, max_batches=None):
        model.eval()
        for cb in self._callbacks:
            cb.on_validation_start(self, model)
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                batch = self._to_device(batch)
                model.validation_step(batch, batch_idx)
                self._collect_metrics(model)
        for cb in self._callbacks:
            cb.on_validation_end(self, model)

    def _collect_metrics(self, model):
        """Pull logged metrics from model into trainer.callback_metrics."""
        if hasattr(model, "_logged_metrics"):
            self.callback_metrics.update(model._logged_metrics)

    def _to_device(self, batch):
        """Recursively move batch tensors to device."""
        if isinstance(batch, dict):
            return {k: self._to_device(v) for k, v in batch.items()}
        elif isinstance(batch, torch.Tensor):
            return batch.to(self._device)
        elif isinstance(batch, (list, tuple)):
            return type(batch)(self._to_device(v) for v in batch)
        return batch

    def _save_checkpoint(self, model):
        ckpt_dir = os.path.join(self.default_root_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        file_name = f"epoch={self.current_epoch}-step={self.global_step}.ckpt"
        path = os.path.join(ckpt_dir, file_name)
        ckpt = {
            "state_dict": model.state_dict(),
            "hparams": model.hparams if hasattr(model, "hparams") else {},
            "class_name": model.__class__.__name__,
            "epoch": self.current_epoch,
            "global_step": self.global_step,
        }
        torch.save(ckpt, path)


# =============================================================================
# METRIC CALLBACKS
# =============================================================================


class SimpleMetricsCallback(Callback):
    """Callback which appends logged metrics to a list.
    The metrics are recorded at the end of each validation epoch.
    """

    def __init__(self):
        super().__init__()
        self.metrics = []

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            metrics = copy.deepcopy(trainer.callback_metrics)
            self.metrics.append(metrics)


class MetricsCallback(Callback):
    """Callback which saves logged metrics into a dictionary.
    The metrics are recorded at the end of each training epoch.
    """

    def __init__(self):
        super().__init__()
        self.metrics = {"epoch": []}

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        if not trainer.sanity_checking:
            self.metrics["epoch"].append(trainer.current_epoch)
            for key, val in metrics.items():
                val = val.item()
                if key in self.metrics:
                    self.metrics[key].append(val)
                else:
                    self.metrics[key] = [val]
            has_scheduler = bool(getattr(trainer, "lr_scheduler_configs", None))
            if has_scheduler and "lr" not in metrics and trainer.optimizers:
                lrs = [pg["lr"] for opt in trainer.optimizers for pg in opt.param_groups]
                lr_val = lrs[0] if len(lrs) == 1 else lrs
                if "lr" in self.metrics:
                    self.metrics["lr"].append(lr_val)
                else:
                    self.metrics["lr"] = [lr_val]


def test_metrics_callbacks():
    import torch
    from mlcolvar.utils.trainer import Trainer as _Trainer
    from mlcolvar.cvs import AutoEncoderCV
    from mlcolvar.data import DictDataset, DictModule
    from torch.optim.lr_scheduler import StepLR

    X = torch.rand((100, 2))
    dataset = DictDataset({"data": X})
    datamodule = DictModule(dataset)

    model = AutoEncoderCV([2, 2, 1])
    metrics = SimpleMetricsCallback()
    trainer = _Trainer(
        max_epochs=1,
        log_every_n_steps=2,
        logger=None,
        enable_checkpointing=False,
        callbacks=metrics,
    )
    trainer.fit(model, datamodule)

    model = AutoEncoderCV([2, 2, 1])
    metrics = MetricsCallback()
    trainer = _Trainer(
        max_epochs=1,
        log_every_n_steps=2,
        logger=None,
        enable_checkpointing=False,
        callbacks=metrics,
    )
    trainer.fit(model, datamodule)

    model = AutoEncoderCV(
        [2, 2, 1],
        options={
            "lr_scheduler": {
                "scheduler": StepLR,
                "step_size": 1,
                "gamma": 0.5,
            }
        },
    )
    metrics = MetricsCallback()
    trainer = _Trainer(
        max_epochs=1,
        log_every_n_steps=2,
        logger=None,
        enable_checkpointing=False,
        callbacks=metrics,
    )
    trainer.fit(model, datamodule)
    assert "lr" in metrics.metrics
