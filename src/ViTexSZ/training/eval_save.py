from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


def _extract_logits(out):
    if torch.is_tensor(out):
        return out
    if isinstance(out, dict):
        for k in ["logits", "logit", "pred", "preds", "y_hat", "output", "out"]:
            if k in out and torch.is_tensor(out[k]):
                return out[k]
        for v in out.values():
            if torch.is_tensor(v):
                return v
        return None
    if isinstance(out, (tuple, list)):
        for v in out:
            if torch.is_tensor(v):
                return v
            if isinstance(v, dict):
                t = _extract_logits(v)
                if t is not None:
                    return t
        return None
    return None


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def now_str() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


@dataclass
class MetricsResult:
    t: float
    acc: float
    f1: float
    sens: float
    spec: float
    prec: float
    tp: int
    tn: int
    fp: int
    fn: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": float(self.t),
            "acc": float(self.acc),
            "f1": float(self.f1),
            "sens": float(self.sens),
            "spec": float(self.spec),
            "prec": float(self.prec),
            "tp": int(self.tp),
            "tn": int(self.tn),
            "fp": int(self.fp),
            "fn": int(self.fn),
        }


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else 0.0


def metrics_at_threshold(y_true: torch.Tensor, y_prob: torch.Tensor, t: float) -> MetricsResult:
    y_true = y_true.long().view(-1)
    y_prob = y_prob.float().view(-1)
    y_pred = (y_prob >= float(t)).long()
    tp = int(((y_pred == 1) & (y_true == 1)).sum().item())
    tn = int(((y_pred == 0) & (y_true == 0)).sum().item())
    fp = int(((y_pred == 1) & (y_true == 0)).sum().item())
    fn = int(((y_pred == 0) & (y_true == 1)).sum().item())
    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    prec = _safe_div(tp, tp + fp)
    sens = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * prec * sens, prec + sens) if prec + sens != 0 else 0.0
    return MetricsResult(
        t=float(t), acc=acc, f1=f1, sens=sens, spec=spec, prec=prec, tp=tp, tn=tn, fp=fp, fn=fn
    )


def auc_roc(y_true: torch.Tensor, y_prob: torch.Tensor) -> float:
    y_true = y_true.long().view(-1)
    y_prob = y_prob.float().view(-1)
    n_pos = int((y_true == 1).sum().item())
    n_neg = int((y_true == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    sorted_prob, idx = torch.sort(y_prob)
    sorted_true = y_true[idx]
    ranks = torch.zeros_like(sorted_prob)
    i = 0
    n = sorted_prob.numel()
    while i < n:
        j = i
        while j + 1 < n and sorted_prob[j + 1].item() == sorted_prob[i].item():
            j += 1
        avg_rank = 0.5 * (i + 1 + (j + 1))
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_ranks_pos = float(ranks[sorted_true == 1].sum().item())
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


@dataclass
class ThresholdSearchConfig:
    objective: str = "f1"
    t_min: float = 0.01
    t_max: float = 0.99
    t_step: float = 0.01
    spec_min: float = 0.0
    sens_min: float = 0.0
    prec_min: float = 0.0
    w_f1: float = 1.0
    w_acc: float = 0.0
    w_auc: float = 0.0
    w_sens: float = 0.0
    w_spec: float = 0.0
    w_prec: float = 0.0


def _score_by_objective(obj: str, mr: MetricsResult, auc: float, cfg: ThresholdSearchConfig) -> float:
    obj = obj.lower()
    if obj == "f1":
        return mr.f1
    if obj == "acc":
        return mr.acc
    if obj == "sens":
        return mr.sens
    if obj == "spec":
        return mr.spec
    if obj == "prec":
        return mr.prec
    if obj == "auc":
        return auc
    if obj == "combo":
        return (
            cfg.w_f1 * mr.f1
            + cfg.w_acc * mr.acc
            + cfg.w_auc * auc
            + cfg.w_sens * mr.sens
            + cfg.w_spec * mr.spec
            + cfg.w_prec * mr.prec
        )
    raise ValueError(f"Unknown objective={obj}")


def search_best_threshold(
    y_true: torch.Tensor, y_prob: torch.Tensor, cfg: ThresholdSearchConfig
) -> Tuple[float, MetricsResult, float, float]:
    auc = auc_roc(y_true, y_prob)
    best_t = float(cfg.t_min)
    best_m = metrics_at_threshold(y_true, y_prob, best_t)
    best_score = -1e18
    t = float(cfg.t_min)
    while t <= float(cfg.t_max) + 1e-12:
        mr = metrics_at_threshold(y_true, y_prob, t)
        if mr.spec < cfg.spec_min or mr.sens < cfg.sens_min or mr.prec < cfg.prec_min:
            t += float(cfg.t_step)
            continue
        score = _score_by_objective(cfg.objective, mr, auc, cfg)
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12
            and (
                mr.spec > best_m.spec + 1e-12
                or (abs(mr.spec - best_m.spec) <= 1e-12 and mr.f1 > best_m.f1 + 1e-12)
                or (
                    abs(mr.spec - best_m.spec) <= 1e-12
                    and abs(mr.f1 - best_m.f1) <= 1e-12
                    and (abs(t - 0.5) < abs(best_t - 0.5))
                )
            )
        ):
            best_score = float(score)
            best_t = float(t)
            best_m = mr
        t += float(cfg.t_step)
    return (best_t, best_m, float(best_score), float(auc))


@dataclass
class EvalOutput:
    y_true: torch.Tensor
    y_prob: torch.Tensor
    auc: float
    metrics: Optional[MetricsResult] = None
    loss: Optional[float] = None
    threshold: Optional[float] = None
    extras: Optional[Dict[str, Any]] = None


@torch.no_grad()
def evaluate_probs(
    model: torch.nn.Module,
    dataloader,
    device: str = "cuda",
    use_amp: bool = True,
    bf16: bool = True,
    criterion: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    collect_fn: Optional[
        Callable[[torch.nn.Module, Dict[str, Any], torch.Tensor, torch.Tensor], Dict[str, Any]]
    ] = None,
    collect_limit: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[float], Optional[Dict[str, Any]]]:
    model.eval()
    y_true_list: List[torch.Tensor] = []
    y_prob_list: List[torch.Tensor] = []
    loss_list: List[float] = []
    extras_out: Optional[Dict[str, Any]] = {} if collect_fn is not None else None
    collected = 0
    autocast_dtype = torch.bfloat16 if bf16 else torch.float16
    use_cuda = device.startswith("cuda")
    for batch in dataloader:
        if not batch:
            continue
        y = batch["labels"].to(device, non_blocking=True)
        seeg_feat = batch["seeg_feat"].to(device, non_blocking=True)
        seeg_mask = batch["seeg_mask"].to(device, non_blocking=True)
        ieeg_feat = batch.get("ieeg_feat", None)
        ieeg_mask = batch.get("ieeg_mask", None)
        text_feat = batch.get("text_feat", None)

        if ieeg_feat is not None:
            ieeg_feat = ieeg_feat.to(device, non_blocking=True)
        if ieeg_mask is not None:
            ieeg_mask = ieeg_mask.to(device, non_blocking=True)
        if text_feat is not None:
            text_feat = text_feat.to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda" if use_cuda else "cpu", dtype=autocast_dtype, enabled=use_amp
        ):
            if hasattr(model, "forward_pack"):
                if text_feat is not None:
                    out = model.forward_pack(
                        seeg_feat, seeg_mask, ieeg_feat, ieeg_mask, text_feat=text_feat
                    )
                else:
                    out = model.forward_pack(seeg_feat, seeg_mask, ieeg_feat, ieeg_mask)
            else:
                try:
                    out = model(seeg_feat, seeg_mask, ieeg_feat, ieeg_mask)
                except TypeError:
                    try:
                        out = model(seeg_feat)
                    except Exception:
                        out = model(batch)

            logits = _extract_logits(out)
            if logits is None:
                raise RuntimeError(
                    f"[evaluate_probs] Cannot extract logits from model output. type={type(out)}; out={out}"
                )
            if logits.ndim == 2 and logits.size(1) == 2:
                logits_bin = logits[:, 1] - logits[:, 0]
            elif logits.ndim == 2 and logits.size(1) == 1:
                logits_bin = logits[:, 0]
            else:
                logits_bin = logits.view(-1)
            prob = torch.sigmoid(logits_bin)
            if criterion is not None:
                y_float = y.float()
                loss = criterion(logits_bin, y_float)
                loss_list.append(float(loss.detach().item()))
        y_true_list.append(y.detach().cpu())
        y_prob_list.append(prob.detach().cpu())
        if collect_fn is not None and collected < collect_limit:
            meta = batch.get("meta", None)
            batch_cpu = {"labels": batch["labels"].detach().cpu()}
            if meta is not None:
                batch_cpu["meta"] = meta
            extra = collect_fn(model, batch_cpu, logits_bin.detach().cpu(), prob.detach().cpu())
            for k, v in (extra or {}).items():
                extras_out.setdefault(k, [])
                extras_out[k].append(v)
            collected += int(prob.numel())
    y_true_all = torch.cat(y_true_list, dim=0) if y_true_list else torch.zeros(0, dtype=torch.long)
    y_prob_all = torch.cat(y_prob_list, dim=0) if y_prob_list else torch.zeros(0, dtype=torch.float32)
    avg_loss = float(sum(loss_list) / len(loss_list)) if loss_list else None
    return (y_true_all, y_prob_all, avg_loss, extras_out)


def evaluate(
    model: torch.nn.Module,
    dataloader,
    device: str = "cuda",
    use_amp: bool = True,
    bf16: bool = True,
    threshold: Optional[float] = None,
    criterion: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    collect_fn: Optional[
        Callable[[torch.nn.Module, Dict[str, Any], torch.Tensor, torch.Tensor], Dict[str, Any]]
    ] = None,
    collect_limit: int = 64,
) -> EvalOutput:
    y_true, y_prob, avg_loss, extras = evaluate_probs(
        model=model,
        dataloader=dataloader,
        device=device,
        use_amp=use_amp,
        bf16=bf16,
        criterion=criterion,
        collect_fn=collect_fn,
        collect_limit=collect_limit,
    )
    auc = auc_roc(y_true, y_prob)
    out = EvalOutput(y_true=y_true, y_prob=y_prob, auc=auc, loss=avg_loss, extras=extras)
    if threshold is not None:
        out.metrics = metrics_at_threshold(y_true, y_prob, threshold)
        out.threshold = float(threshold)
    return out


@dataclass
class BestRule:
    name: str
    key: str
    maximize: bool = True


class CheckpointManager:
    def __init__(self, save_dir: str):
        self.save_dir = save_dir
        ensure_dir(self.save_dir)
        self._best_vals: Dict[str, float] = {}
        self._best_entries: Dict[str, List[Dict[str, Any]]] = {}
        self._best_tclose_entries: Dict[str, List[Dict[str, Any]]] = {}
        self.top_k = 3

    def _k(self, prefix: str, rule_name: str) -> str:
        return f"{prefix}:{rule_name}"

    def _sort_entries(self, entries: List[Dict[str, Any]], maximize: bool) -> List[Dict[str, Any]]:
        return sorted(entries, key=lambda x: (-x["value"] if maximize else x["value"], x["epoch"]))

    def _sort_tclose_entries(
        self, entries: List[Dict[str, Any]], maximize: bool
    ) -> List[Dict[str, Any]]:
        return sorted(
            entries, key=lambda x: (x["t_distance"], -x["value"] if maximize else x["value"], x["epoch"])
        )

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        epoch: int,
        meta: Dict[str, Any],
        filename: str = "last.pt",
    ) -> str:
        path = os.path.join(self.save_dir, filename)
        payload: Dict[str, Any] = {"epoch": int(epoch), "model": model.state_dict(), "meta": meta}
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None and hasattr(scheduler, "state_dict"):
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, path)
        return path

    def load_model(
        self,
        ckpt_path: str,
        model: torch.nn.Module,
        strict: bool = True,
        map_location: str = "cpu",
        key_candidates=("model", "state_dict", "model_state_dict"),
    ):
        if ckpt_path is None or (isinstance(ckpt_path, str) and len(ckpt_path) == 0):
            raise ValueError("ckpt_path is empty")
        ckpt = torch.load(ckpt_path, map_location=map_location)
        state_dict = None
        if isinstance(ckpt, dict):
            for k in key_candidates:
                if k in ckpt and isinstance(ckpt[k], dict):
                    state_dict = ckpt[k]
                    break
            if state_dict is None:
                is_tensor_dict = (
                    all((hasattr(v, "shape") for v in ckpt.values())) if len(ckpt) > 0 else False
                )
                if is_tensor_dict:
                    state_dict = ckpt
        else:
            raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")
        if state_dict is None:
            raise KeyError(
                f"Cannot find model state_dict in ckpt. keys={(list(ckpt.keys()) if isinstance(ckpt, dict) else 'N/A')}"
            )
        has_module_prefix = any((k.startswith("module.") for k in state_dict.keys()))
        if has_module_prefix:
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        epoch = int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) else -1
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        if not strict:
            if len(missing) > 0:
                print(
                    f"[CheckpointManager.load_model] Missing keys: {missing[:20]}{(' ...' if len(missing) > 20 else '')}"
                )
            if len(unexpected) > 0:
                print(
                    f"[CheckpointManager.load_model] Unexpected keys: {unexpected[:20]}{(' ...' if len(unexpected) > 20 else '')}"
                )
        return (epoch, meta)

    def _get_rule_value(
        self, rule: BestRule, eval_out: EvalOutput, combo_score: Optional[float] = None
    ) -> float:
        k = rule.key.lower()
        if k == "auc":
            return float(eval_out.auc)
        if k == "combo":
            if combo_score is None:
                raise ValueError("combo_score required for rule.key='combo'")
            return float(combo_score)
        if eval_out.metrics is None:
            raise ValueError(
                f"Rule '{rule.name}' requires threshold metrics but eval_out.metrics is None"
            )
        d = eval_out.metrics.to_dict()
        if k not in d:
            raise KeyError(f"Unknown metric key={k}. Available: {list(d.keys())}+auc")
        return float(d[k])

    def update_best_and_save(
        self,
        prefix: str,
        rules: List[BestRule],
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        epoch: int,
        eval_out: EvalOutput,
        meta: Dict[str, Any],
        combo_score: Optional[float] = None,
    ) -> Dict[str, bool]:
        saved: Dict[str, bool] = {}
        for rule in rules:
            name_key = self._k(prefix, rule.name)
            if name_key not in self._best_vals:
                self._best_vals[name_key] = -1e18 if rule.maximize else 1e18
            entries = list(self._best_entries.get(name_key, []))
            cur_best = self._best_vals[name_key]
            val = self._get_rule_value(rule, eval_out, combo_score=combo_score)
            improved = val > cur_best + 1e-12 if rule.maximize else val < cur_best - 1e-12
            if improved:
                self._best_vals[name_key] = val
            enters_topk = len(entries) < self.top_k or (
                val > entries[-1]["value"] + 1e-12
                if entries and rule.maximize
                else val < entries[-1]["value"] - 1e-12
                if entries
                else True
            )
            if enters_topk:
                fname = f"best_{prefix}_{rule.name}_epoch{int(epoch):03d}.pt"
                self.save_last(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    meta={**meta, "best_prefix": prefix, "best_rule": rule.name, "best_value": val},
                    filename=fname,
                )
                entries.append({"value": float(val), "epoch": int(epoch), "filename": fname})
                entries = self._sort_entries(entries, maximize=rule.maximize)
                while len(entries) > self.top_k:
                    removed = entries.pop()
                    rm_path = os.path.join(self.save_dir, removed["filename"])
                    if os.path.exists(rm_path):
                        os.remove(rm_path)
                self._best_entries[name_key] = entries
                alias_name = f"best_{prefix}_{rule.name}.pt"
                top1 = entries[0]
                if top1["filename"] == fname:
                    self.save_last(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        meta={**meta, "best_prefix": prefix, "best_rule": rule.name, "best_value": val},
                        filename=alias_name,
                    )
                saved[rule.name] = True
            else:
                saved[rule.name] = False
            if eval_out.metrics is not None and rule.key.lower() == "acc":
                t_distance = abs(float(eval_out.metrics.t) - 0.5)
                tclose_entries = list(self._best_tclose_entries.get(name_key, []))
                enters_tclose_topk = (
                    len(tclose_entries) < self.top_k
                    or t_distance < tclose_entries[-1]["t_distance"] - 1e-12
                    or (
                        abs(t_distance - tclose_entries[-1]["t_distance"]) <= 1e-12
                        and (
                            val > tclose_entries[-1]["value"] + 1e-12
                            if rule.maximize
                            else val < tclose_entries[-1]["value"] - 1e-12
                        )
                    )
                )
                if enters_tclose_topk:
                    tclose_name = f"best_{prefix}_{rule.name}_tclose_epoch{int(epoch):03d}.pt"
                    self.save_last(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        meta={
                            **meta,
                            "best_prefix": prefix,
                            "best_rule": rule.name,
                            "best_value": val,
                            "t_distance_to_half": t_distance,
                        },
                        filename=tclose_name,
                    )
                    tclose_entries.append(
                        {
                            "value": float(val),
                            "epoch": int(epoch),
                            "filename": tclose_name,
                            "t_distance": float(t_distance),
                        }
                    )
                    tclose_entries = self._sort_tclose_entries(tclose_entries, maximize=rule.maximize)
                    while len(tclose_entries) > self.top_k:
                        removed = tclose_entries.pop()
                        rm_path = os.path.join(self.save_dir, removed["filename"])
                        if os.path.exists(rm_path):
                            os.remove(rm_path)
                    self._best_tclose_entries[name_key] = tclose_entries
                    alias_name = f"best_{prefix}_{rule.name}_tclose.pt"
                    top1_tclose = tclose_entries[0]
                    if top1_tclose["filename"] == tclose_name:
                        self.save_last(
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            epoch=epoch,
                            meta={
                                **meta,
                                "best_prefix": prefix,
                                "best_rule": rule.name,
                                "best_value": val,
                                "t_distance_to_half": t_distance,
                            },
                            filename=alias_name,
                        )
        return saved


class JsonlLogger:
    def __init__(self, path: str):
        ensure_dir(os.path.dirname(path))
        self.path = path

    def log(self, record: Dict[str, Any]) -> None:
        record = {**record, "time": now_str()}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class SavePlan:
    strict_rules: List[BestRule]
    partial_rules: List[BestRule]
    full_rules: List[BestRule]
    strict_search: ThresholdSearchConfig
    full_search: ThresholdSearchConfig
    enable_partial: bool = True
    enable_full: bool = True
    save_ckpt: bool = True


def _summarize_eval(name: str, out: EvalOutput) -> str:
    if out.metrics is None:
        return f"{name} => AUC:{out.auc:.4f} (no threshold)"
    m = out.metrics
    return f"{name} => AUC:{out.auc:.4f} F1:{m.f1:.4f} Acc:{m.acc:.4f} Sens:{m.sens:.4f} Spec:{m.spec:.4f} Prec:{m.prec:.4f} (T:{m.t:.3f})"


def run_epoch_end_eval_and_save(
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    ckpt: CheckpointManager,
    logger: Optional[JsonlLogger],
    save_dir: str,
    val_dl,
    test_dl,
    device: str = "cuda",
    use_amp: bool = True,
    bf16: bool = True,
    plan: SavePlan,
    do_print: bool = True,
) -> Dict[str, Any]:
    ensure_dir(save_dir)
    last_meta = {"epoch": epoch, "kind": "last"}
    if plan.save_ckpt:
        ckpt.save_last(model, optimizer, scheduler, epoch, last_meta, filename="last.pt")

    def _with_threshold(raw: EvalOutput, t: float) -> EvalOutput:
        return EvalOutput(
            y_true=raw.y_true,
            y_prob=raw.y_prob,
            auc=raw.auc,
            metrics=metrics_at_threshold(raw.y_true, raw.y_prob, float(t)),
            loss=raw.loss,
            threshold=float(t),
            extras=raw.extras,
        )

    val_raw = evaluate(model, val_dl, device=device, use_amp=use_amp, bf16=bf16, threshold=None)
    best_t_val, best_m_val, best_score_val, val_auc_raw = search_best_threshold(
        val_raw.y_true, val_raw.y_prob, plan.strict_search
    )
    val_out = _with_threshold(val_raw, best_t_val)
    strict_meta = {
        "epoch": epoch,
        "kind": "strict",
        "best_t_val": best_t_val,
        "val_auc": val_out.auc,
        "val_best_score": best_score_val,
        **val_out.metrics.to_dict(),
    }
    if plan.save_ckpt:
        strict_saved = ckpt.update_best_and_save(
            prefix="strict",
            rules=plan.strict_rules,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            eval_out=val_out,
            meta=strict_meta,
            combo_score=best_score_val
            if any((r.key.lower() == "combo" for r in plan.strict_rules))
            else None,
        )
    else:
        strict_saved = {r.name: False for r in plan.strict_rules}
    if do_print:
        print(_summarize_eval("VAL(strict)", val_out))
    if logger is not None:
        logger.log({"split": "val", **strict_meta, "saved": strict_saved})
    partial_out = None
    partial_saved = None
    full_out = None
    full_saved = None
    best_t_test = None
    best_score_test = None
    test_raw = None
    if plan.enable_partial or plan.enable_full:
        test_raw = evaluate(model, test_dl, device=device, use_amp=use_amp, bf16=bf16, threshold=None)
    if plan.enable_partial and test_raw is not None:
        partial_out = _with_threshold(test_raw, best_t_val)
        partial_meta = {
            "epoch": epoch,
            "kind": "partial",
            "best_t_val": best_t_val,
            "test_auc": partial_out.auc,
            **partial_out.metrics.to_dict(),
        }
        if plan.save_ckpt:
            partial_saved = ckpt.update_best_and_save(
                prefix="partial",
                rules=plan.partial_rules,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                eval_out=partial_out,
                meta=partial_meta,
                combo_score=None,
            )
        else:
            partial_saved = {r.name: False for r in plan.partial_rules}
        if do_print:
            print(_summarize_eval("TEST(partial,valT)", partial_out))
        if logger is not None:
            logger.log({"split": "test_partial", **partial_meta, "saved": partial_saved})
    if plan.enable_full and test_raw is not None:
        best_t_test, best_m_test, best_score_test, test_auc_raw = search_best_threshold(
            test_raw.y_true, test_raw.y_prob, plan.full_search
        )
        full_out = _with_threshold(test_raw, best_t_test)
        full_meta = {
            "epoch": epoch,
            "kind": "full",
            "best_t_test": best_t_test,
            "test_auc": full_out.auc,
            "test_best_score": best_score_test,
            **full_out.metrics.to_dict(),
        }
        if plan.save_ckpt:
            full_saved = ckpt.update_best_and_save(
                prefix="full",
                rules=plan.full_rules,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                eval_out=full_out,
                meta=full_meta,
                combo_score=best_score_test
                if any((r.key.lower() == "combo" for r in plan.full_rules))
                else None,
            )
        else:
            full_saved = {r.name: False for r in plan.full_rules}
        if do_print:
            print(_summarize_eval("TEST(full,testT)", full_out))
        if logger is not None:
            logger.log({"split": "test_full", **full_meta, "saved": full_saved})
    return {
        "epoch": epoch,
        "best_t_val": best_t_val,
        "strict": {"val": strict_meta, "saved": strict_saved},
        "partial": None
        if partial_out is None
        else {"test": {"auc": partial_out.auc, **partial_out.metrics.to_dict()}, "saved": partial_saved},
        "full": None
        if full_out is None
        else {
            "best_t_test": best_t_test,
            "test": {"auc": full_out.auc, **full_out.metrics.to_dict()},
            "saved": full_saved,
        },
    }


def summarize_best_test(run_dir: str) -> Dict[str, Any]:
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        return {}
    best: Dict[str, Dict[str, Any]] = {}
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            split = rec.get("split")
            if split not in {"test_partial", "test_full"}:
                continue
            if split not in best or float(rec.get("acc", -1.0)) > float(best[split].get("acc", -1.0)):
                best[split] = rec
    return best


def print_best_test_summaries(run_dir: str) -> None:
    best = summarize_best_test(run_dir)
    if not best:
        print("\n[Summary] No test_partial/test_full records in metrics.jsonl (or file missing).")
        return
    print("\nBest test results by Acc (from metrics.jsonl):")

    def _row(title: str, split_key: str, missing_hint: str) -> None:
        rec = best.get(split_key)
        if not rec:
            print(f"  {title} {missing_hint}")
            return
        auc = rec.get("test_auc", rec.get("auc"))
        auc_s = f"{float(auc):.4f}" if auc is not None else "n/a"
        print(
            f"  {title} epoch={int(rec.get('epoch', -1))} Acc={float(rec.get('acc', 0.0)):.4f} F1={float(rec.get('f1', 0.0)):.4f} Sens={float(rec.get('sens', 0.0)):.4f} Spec={float(rec.get('spec', 0.0)):.4f} Prec={float(rec.get('prec', 0.0)):.4f} AUC={auc_s} T={float(rec.get('t', 0.0)):.4f}"
        )

    _row(
        "Best TEST(partial,valT) by Acc:",
        "test_partial",
        "(no test_partial rows — e.g. partial eval disabled or empty metrics.jsonl)",
    )
    _row(
        "Best TEST(full,testT) by Acc:",
        "test_full",
        "(no test_full rows — e.g. --enable_full_cheat off or no matching records)",
    )
