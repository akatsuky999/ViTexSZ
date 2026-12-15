from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ViTexSZ.training.eval_save import (
    CheckpointManager,
    JsonlLogger,
    SavePlan,
    run_epoch_end_eval_and_save,
)


def now_str() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def to_device_batch(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    out = dict(batch)

    for k in ["seeg_feat", "seeg_mask", "ieeg_feat", "ieeg_mask", "labels", "text_feat"]:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)

    for k in ["s_img", "s_text_feat", "t_seeg_feat", "t_seeg_mask", "t_ieeg_feat", "t_ieeg_mask"]:
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].to(device, non_blocking=True)

    return out


def extract_logits_from_pack(pack: Any) -> torch.Tensor:
    if isinstance(pack, dict):
        if "logits" not in pack:
            raise KeyError("forward_pack must return dict containing key 'logits'")
        return pack["logits"]
    if torch.is_tensor(pack):
        return pack
    if isinstance(pack, (tuple, list)) and len(pack) > 0 and torch.is_tensor(pack[0]):
        return pack[0]
    raise TypeError(f"Unsupported model output type: {type(pack)}")


def normalize_binary_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 2 and logits.size(1) == 2:
        return logits[:, 1] - logits[:, 0]
    if logits.ndim == 2 and logits.size(1) == 1:
        return logits[:, 0]
    return logits.view(-1)


@dataclass
class TrainConfig:
    device: str = "cuda"
    use_amp: bool = True
    bf16: bool = True
    clip_grad: float = 0.0
    log_every: int = 50
    eval_every: int = 1
    max_steps_per_epoch: int = -1


class SingleModelTrainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        criterion: nn.Module,
        run_dir: str,
        save_plan: SavePlan,
        config: TrainConfig,
        ckpt: Optional[CheckpointManager] = None,
        logger: Optional[JsonlLogger] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.run_dir = run_dir
        os.makedirs(self.run_dir, exist_ok=True)
        self.plan = save_plan
        self.cfg = config
        self.ckpt = ckpt or CheckpointManager(save_dir=self.run_dir)
        self.logger = logger or JsonlLogger(os.path.join(self.run_dir, "metrics.jsonl"))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cfg.use_amp and (not self.cfg.bf16))

    def _forward_pack(self, batch_dev: Dict[str, Any]) -> Any:
        if hasattr(self.model, "forward_pack"):
            if "text_feat" in batch_dev:
                return self.model.forward_pack(
                    batch_dev["seeg_feat"],
                    batch_dev["seeg_mask"],
                    batch_dev["ieeg_feat"],
                    batch_dev["ieeg_mask"],
                    text_feat=batch_dev["text_feat"],
                )
            return self.model.forward_pack(
                batch_dev["seeg_feat"],
                batch_dev["seeg_mask"],
                batch_dev["ieeg_feat"],
                batch_dev["ieeg_mask"],
            )

        try:
            return self.model(
                batch_dev["seeg_feat"],
                batch_dev["seeg_mask"],
                batch_dev["ieeg_feat"],
                batch_dev["ieeg_mask"],
            )
        except TypeError:
            return self.model(batch_dev)

    def train_one_epoch(self, train_dl, epoch: int) -> Dict[str, float]:
        self.model.train()
        if hasattr(train_dl, "batch_sampler") and hasattr(train_dl.batch_sampler, "set_epoch"):
            train_dl.batch_sampler.set_epoch(epoch)
        total_loss = 0.0
        n_steps = 0
        dtype = torch.bfloat16 if self.cfg.bf16 else torch.float16
        use_cuda = self.cfg.device.startswith("cuda")
        for step, batch in enumerate(train_dl, start=1):
            if not batch:
                continue
            if self.cfg.max_steps_per_epoch > 0 and step > self.cfg.max_steps_per_epoch:
                break
            batch_dev = to_device_batch(batch, self.cfg.device)
            y = batch_dev["labels"].float()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda" if use_cuda else "cpu", dtype=dtype, enabled=self.cfg.use_amp
            ):
                pack = self._forward_pack(batch_dev)
                logits = extract_logits_from_pack(pack)
                logits_bin = normalize_binary_logits(logits)
                loss = self.criterion(logits_bin, y)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                if self.cfg.clip_grad and self.cfg.clip_grad > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.cfg.clip_grad and self.cfg.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            total_loss += float(loss.detach().item())
            n_steps += 1
            if self.cfg.log_every > 0 and step % self.cfg.log_every == 0:
                avg = total_loss / max(1, n_steps)
                lr = self.optimizer.param_groups[0].get("lr", None)
                print(f"[Epoch {epoch} | Step {step}] train_loss={avg:.4f} lr={lr}")
        return {"train_loss": total_loss / max(1, n_steps), "steps": float(n_steps)}

    def fit(self, train_dl, val_dl, test_dl, epochs: int) -> None:
        for epoch in range(1, epochs + 1):
            train_stats = self.train_one_epoch(train_dl, epoch)
            lr = self.optimizer.param_groups[0].get("lr", None)
            print(
                f"[Epoch {epoch}] train_loss={float(train_stats.get('train_loss', 0.0)):.4f} steps={int(train_stats.get('steps', 0.0))} lr={lr}"
            )
            if epoch % self.cfg.eval_every == 0:
                run_epoch_end_eval_and_save(
                    epoch=epoch,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    ckpt=self.ckpt,
                    logger=self.logger,
                    save_dir=self.run_dir,
                    val_dl=val_dl,
                    test_dl=test_dl,
                    device=self.cfg.device,
                    use_amp=self.cfg.use_amp,
                    bf16=self.cfg.bf16,
                    plan=self.plan,
                    do_print=True,
                )
                self.logger.log({"split": "train", "epoch": epoch, **train_stats})


class DistillTrainer:
    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        distill_loss_fn: Callable[
            [Dict[str, Any], Dict[str, Any], torch.Tensor], Tuple[torch.Tensor, Dict[str, float]]
        ],
        run_dir: str,
        save_plan: SavePlan,
        config: TrainConfig,
        ckpt: Optional[CheckpointManager] = None,
        logger: Optional[JsonlLogger] = None,
        freeze_teacher: bool = True,
        use_vtkd: bool = True,
    ):
        self.teacher = teacher
        self.student = student
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.distill_loss_fn = distill_loss_fn
        self.run_dir = run_dir
        os.makedirs(self.run_dir, exist_ok=True)
        self.plan = save_plan
        self.cfg = config
        self.ckpt = ckpt or CheckpointManager(save_dir=self.run_dir)
        self.logger = logger or JsonlLogger(os.path.join(self.run_dir, "metrics.jsonl"))
        self.use_vtkd = use_vtkd
        self.freeze_teacher = freeze_teacher
        if self.freeze_teacher:
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cfg.use_amp and (not self.cfg.bf16))

    def _forward_pack_teacher(self, batch_dev: Dict[str, Any]) -> Dict[str, Any]:
        if not hasattr(self.teacher, "forward_pack"):
            raise AttributeError("Teacher must implement forward_pack for distillation.")
        prefix = "t_" if "t_seeg_feat" in batch_dev else ""
        scalp = batch_dev[prefix + "seeg_feat"]
        scalp_mask = batch_dev[prefix + "seeg_mask"]
        ieeg = batch_dev.get(prefix + "ieeg_feat")
        ieeg_mask = batch_dev.get(prefix + "ieeg_mask")
        if not self.use_vtkd or ieeg is None:
            return self.teacher.forward_pack(scalp, scalp_mask, ieeg, ieeg_mask)

        pack = self.teacher.forward_pack(scalp, scalp_mask)
        paired = ieeg_mask.any(dim=1).nonzero(as_tuple=True)[0]
        if paired.numel() == 0:
            return pack

        if pack.get("attn") is not None:
            del pack["attn"]
            pack["attn"] = self.teacher.forward_pack(scalp, scalp_mask, ieeg, ieeg_mask)["attn"]

        paired_ieeg = ieeg.index_select(0, paired)
        paired_mask = ieeg_mask.index_select(0, paired)
        pack["ieeg_indices"] = paired
        pack["ieeg_tokens"] = self.teacher.forward_pack(
            paired_ieeg[:, :0, :], paired_mask[:, :0], paired_ieeg, paired_mask
        )["feat"]
        return pack

    def _forward_pack_student(self, batch_dev: Dict[str, Any]) -> Dict[str, Any]:
        if not hasattr(self.student, "forward_pack"):
            raise AttributeError("Student must implement forward_pack for distillation.")

        if "s_img" in batch_dev:
            if "s_text_feat" in batch_dev:
                return self.student.forward_pack(
                    batch_dev["s_img"],
                    None,
                    None,
                    None,
                    text_feat=batch_dev["s_text_feat"],
                )
            return self.student.forward_pack(batch_dev["s_img"], None, None, None)

        if "text_feat" in batch_dev:
            return self.student.forward_pack(
                batch_dev["seeg_feat"],
                batch_dev.get("seeg_mask"),
                batch_dev.get("ieeg_feat"),
                batch_dev.get("ieeg_mask"),
                text_feat=batch_dev["text_feat"],
            )
        return self.student.forward_pack(
            batch_dev["seeg_feat"],
            batch_dev.get("seeg_mask"),
            batch_dev.get("ieeg_feat"),
            batch_dev.get("ieeg_mask"),
        )

    def train_one_epoch(self, train_dl, epoch: int) -> Dict[str, float]:
        self.student.train()
        self.teacher.eval()
        if hasattr(train_dl, "batch_sampler") and hasattr(train_dl.batch_sampler, "set_epoch"):
            train_dl.batch_sampler.set_epoch(epoch)
        total = 0.0
        n_steps = 0
        comp_sum: Dict[str, float] = {}
        dtype = torch.bfloat16 if self.cfg.bf16 else torch.float16
        use_cuda = self.cfg.device.startswith("cuda")
        for step, batch in enumerate(train_dl, start=1):
            if not batch:
                continue
            if self.cfg.max_steps_per_epoch > 0 and step > self.cfg.max_steps_per_epoch:
                break
            batch_dev = to_device_batch(batch, self.cfg.device)
            y = batch_dev["labels"].float()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda" if use_cuda else "cpu", dtype=dtype, enabled=self.cfg.use_amp
            ):
                if self.freeze_teacher:
                    with torch.no_grad():
                        t_pack = self._forward_pack_teacher(batch_dev)
                else:
                    t_pack = self._forward_pack_teacher(batch_dev)
                s_pack = self._forward_pack_student(batch_dev)
                loss, loss_dict = self.distill_loss_fn(s_pack, t_pack, y)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                if self.cfg.clip_grad and self.cfg.clip_grad > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.clip_grad)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.cfg.clip_grad and self.cfg.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.clip_grad)
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            total += float(loss.detach().item())
            n_steps += 1
            for k, v in (loss_dict or {}).items():
                comp_sum[k] = comp_sum.get(k, 0.0) + float(v)
            if self.cfg.log_every > 0 and step % self.cfg.log_every == 0:
                avg = total / max(1, n_steps)
                lr = self.optimizer.param_groups[0].get("lr", None)
                comp_str = " ".join(
                    [f"{k}={comp_sum[k] / max(1, n_steps):.4f}" for k in sorted(comp_sum.keys())]
                )
                print(f"[Epoch {epoch} | Step {step}] loss={avg:.4f} {comp_str} lr={lr}")
        out = {"train_loss": total / max(1, n_steps), "steps": float(n_steps)}
        for k in comp_sum:
            out[f"train_{k}"] = comp_sum[k] / max(1, n_steps)
        return out

    def fit(self, train_dl, val_dl, test_dl, epochs: int) -> None:
        for epoch in range(1, epochs + 1):
            train_stats = self.train_one_epoch(train_dl, epoch)
            if epoch % self.cfg.eval_every == 0:
                run_epoch_end_eval_and_save(
                    epoch=epoch,
                    model=self.student,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    ckpt=self.ckpt,
                    logger=self.logger,
                    save_dir=self.run_dir,
                    val_dl=val_dl,
                    test_dl=test_dl,
                    device=self.cfg.device,
                    use_amp=self.cfg.use_amp,
                    bf16=self.cfg.bf16,
                    plan=self.plan,
                    do_print=True,
                )
                self.logger.log({"split": "train", "epoch": epoch, **train_stats})
