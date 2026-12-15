from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _to_binary_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 2 and logits.size(1) == 2:
        return logits[:, 1] - logits[:, 0]
    if logits.ndim == 2 and logits.size(1) == 1:
        return logits[:, 0]
    return logits.view(-1)


def _require(pack: Dict[str, Any], key: str) -> torch.Tensor:
    if key not in pack or pack[key] is None:
        raise KeyError(f"pack missing required key='{key}'. Available keys={list(pack.keys())}")
    return pack[key]


def _maybe(pack: Dict[str, Any], key: str) -> Optional[torch.Tensor]:
    v = pack.get(key, None)
    if v is None:
        return None
    if not torch.is_tensor(v):
        return torch.as_tensor(v)
    return v


def _normalize_attn(attn: torch.Tensor) -> torch.Tensor:
    if attn.ndim == 4:
        return attn
    if attn.ndim == 3:
        return attn.unsqueeze(1)
    if attn.ndim == 2:
        return attn.unsqueeze(1).unsqueeze(2)
    if attn.ndim == 3 and attn.size(1) == 1:
        return attn.unsqueeze(2)
    raise ValueError(f"Unsupported attn shape: {tuple(attn.shape)}")


def _align_attn_shapes(s: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if s.shape == t.shape:
        return (s, t)
    Bs, Hs, Tqs, Tks = s.shape
    Bt, Ht, Tqt, Tkt = t.shape
    if Bs != Bt:
        raise ValueError(f"Batch mismatch in attn: {Bs} vs {Bt}")
    H = min(Hs, Ht)
    Tq = min(Tqs, Tqt)
    Tk = min(Tks, Tkt)
    s2 = s[:, :H, :Tq, :Tk]
    t2 = t[:, :H, :Tq, :Tk]
    return (s2, t2)


@dataclass
class DistillLossConfig:
    lambda_task: float = 1.0
    lambda_fd: float = 1.0
    lambda_cd: float = 0.0
    use_task: bool = True
    use_fd: bool = True
    use_cd: bool = True
    task_loss: str = "bce"
    pos_weight: Optional[float] = None
    fd_loss: str = "smoothl1"
    fd_beta: float = 1.0
    cd_loss: str = "kl"
    cd_mode: str = "cls"
    cd_temperature: float = 1.0
    cd_eps: float = 1e-08
    cd_reduce_heads: bool = True


def compute_task_loss(s_pack: Dict[str, Any], y: torch.Tensor, cfg: DistillLossConfig) -> torch.Tensor:
    logits = _to_binary_logits(_require(s_pack, "logits"))
    y = y.float().view(-1)
    if cfg.task_loss.lower() == "bce":
        if cfg.pos_weight is not None:
            pw = torch.tensor([cfg.pos_weight], device=logits.device, dtype=logits.dtype)
            return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
        return F.binary_cross_entropy_with_logits(logits, y)
    if cfg.task_loss.lower() == "ce":
        class_logits = _require(s_pack, "logits")
        if class_logits.ndim != 2 or class_logits.size(1) != 2:
            raise ValueError("task_loss='ce' requires logits shape [B,2]")
        return F.cross_entropy(class_logits, y.long())
    raise ValueError(f"Unknown task_loss={cfg.task_loss}")


def _token_loss(
    student: torch.Tensor, teacher: torch.Tensor, cfg: DistillLossConfig
) -> torch.Tensor:
    if student.ndim != 3 or student.shape != teacher.shape:
        raise ValueError(
            "VTKD requires matching [B, N_q, D] token matrices, "
            f"got student {tuple(student.shape)} and teacher {tuple(teacher.shape)}"
        )
    target = teacher.detach()
    mode = cfg.fd_loss.lower()
    if mode == "smoothl1":
        penalty = F.smooth_l1_loss(student, target, beta=cfg.fd_beta, reduction="none")
    elif mode == "mse":
        penalty = F.mse_loss(student, target, reduction="none")
    elif mode == "l1":
        penalty = F.l1_loss(student, target, reduction="none")
    else:
        raise ValueError(f"Unknown fd_loss={cfg.fd_loss}")
    return penalty.mean(dim=(1, 2))


def compute_fd_loss(
    s_pack: Dict[str, Any], t_pack: Dict[str, Any], cfg: DistillLossConfig
) -> torch.Tensor:
    student = _require(s_pack, "feat")
    scalp_loss = _token_loss(student, _require(t_pack, "feat"), cfg)
    if "ieeg_tokens" not in t_pack:
        return scalp_loss.mean()

    paired = _require(t_pack, "ieeg_indices")
    ieeg_loss = _token_loss(
        student.index_select(0, paired), _require(t_pack, "ieeg_tokens"), cfg
    )
    paired_loss = (scalp_loss.index_select(0, paired) + ieeg_loss) / 2
    return scalp_loss.index_copy(0, paired, paired_loss).mean()


def compute_cd_loss(
    s_pack: Dict[str, Any], t_pack: Dict[str, Any], cfg: DistillLossConfig
) -> torch.Tensor:
    s_attn = _maybe(s_pack, "attn")
    t_attn = _maybe(t_pack, "attn")
    if s_attn is None or t_attn is None:
        return torch.tensor(0.0, device=_require(s_pack, "logits").device)
    s_attn = _normalize_attn(s_attn)
    t_attn = _normalize_attn(t_attn)
    s_attn, t_attn = _align_attn_shapes(s_attn, t_attn)
    mode = cfg.cd_mode.lower()
    if mode == "cls":
        s_use = s_attn[:, :, :1, :]
        t_use = t_attn[:, :, :1, :]
    elif mode == "patch":
        if s_attn.size(2) <= 1:
            return torch.tensor(0.0, device=s_attn.device)
        s_use = s_attn[:, :, 1:, :]
        t_use = t_attn[:, :, 1:, :]
    elif mode == "all":
        s_use, t_use = (s_attn, t_attn)
    else:
        raise ValueError(f"Unknown cd_mode={cfg.cd_mode} (cls|patch|all)")
    if cfg.cd_reduce_heads:
        s_use = s_use.mean(dim=1, keepdim=True)
        t_use = t_use.mean(dim=1, keepdim=True)
    loss_type = cfg.cd_loss.lower()
    if loss_type == "mse":
        return F.mse_loss(s_use, t_use)
    if loss_type == "kl":
        T = float(cfg.cd_temperature)
        eps = float(cfg.cd_eps)
        s_logit = torch.log(s_use.clamp_min(eps))
        t_logit = torch.log(t_use.clamp_min(eps))
        s_logp = F.log_softmax(s_logit / T, dim=-1)
        t_p = F.softmax(t_logit / T, dim=-1)
        kl = F.kl_div(s_logp, t_p, reduction="batchmean")
        return kl * (T * T)
    raise ValueError(f"Unknown cd_loss={cfg.cd_loss} (kl|mse)")


def build_distill_loss_fn(
    cfg: DistillLossConfig,
) -> Callable[[Dict[str, Any], Dict[str, Any], torch.Tensor], Tuple[torch.Tensor, Dict[str, float]]]:
    def distill_loss_fn(
        s_pack: Dict[str, Any], t_pack: Dict[str, Any], y: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = _require(s_pack, "logits").device
        total = torch.tensor(0.0, device=device)
        loss_dict: Dict[str, float] = {}
        if cfg.use_task and cfg.lambda_task != 0:
            lt = compute_task_loss(s_pack, y, cfg)
            total = total + cfg.lambda_task * lt
            loss_dict["task"] = float(lt.detach().item())
        else:
            loss_dict["task"] = 0.0
        if cfg.use_fd and cfg.lambda_fd != 0:
            lf = compute_fd_loss(s_pack, t_pack, cfg)
            total = total + cfg.lambda_fd * lf
            loss_dict["fd"] = float(lf.detach().item())
        else:
            loss_dict["fd"] = 0.0
        if cfg.use_cd and cfg.lambda_cd != 0:
            lc = compute_cd_loss(s_pack, t_pack, cfg)
            total = total + cfg.lambda_cd * lc
            loss_dict["cd"] = float(lc.detach().item())
        else:
            loss_dict["cd"] = 0.0
        loss_dict["total"] = float(total.detach().item())
        return (total, loss_dict)

    return distill_loss_fn
