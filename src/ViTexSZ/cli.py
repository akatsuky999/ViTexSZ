from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

from ViTexSZ.data.datasets import (
    PairingConfig,
    load_data_folders_from_splits,
    make_distill_train_loader,
    make_eval_loader,
    make_student_eval_loader,
    make_student_train_loader,
    make_train_loader,
)
from ViTexSZ.losses.distill import DistillLossConfig, build_distill_loss_fn
from ViTexSZ.models.student import StudentConfig, StudentModel
from ViTexSZ.models.student_mm import StudentMMConfig, StudentMMModel
from ViTexSZ.models.teacher import TeacherConfig, TeacherModel
from ViTexSZ.training.eval_save import (
    BestRule,
    CheckpointManager,
    SavePlan,
    ThresholdSearchConfig,
    print_best_test_summaries,
)
from ViTexSZ.training.trainer import DistillTrainer, SingleModelTrainer, TrainConfig
from ViTexSZ.utils.config import load_yaml, project_root
from ViTexSZ.utils.seed import seed_all

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def _cosine_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int):
    from ViTexSZ.training.lr_schedule import cosine_schedule_with_warmup

    return cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)


_MODE_MAP = {"teacher": "train_teacher", "student": "train_student", "distill": "distill_student"}


def _rewrite_cli_argv(argv: list[str]) -> list[str]:
    if len(argv) >= 2 and argv[0] == "train" and (argv[1] in _MODE_MAP):
        return ["--mode", _MODE_MAP[argv[1]], *argv[2:]]
    return argv


def _resolve_path(value: str, base: Path) -> str:
    if not value:
        return value
    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str((base / p).resolve())


def _build_teacher_model(args: argparse.Namespace) -> nn.Module:
    teacher_attn = getattr(args, "teacher_attn_return", None)
    if teacher_attn is None:
        if args.mode == "distill_student" and float(getattr(args, "lambda_cd", 0.0)) <= 0.0:
            teacher_attn = "none"
        else:
            teacher_attn = "full"
    cfg = TeacherConfig(
        d_model=args.d_model,
        num_queries=args.num_queries,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mode=args.teacher_mode,
        attn_return=teacher_attn,
    )
    return TeacherModel(cfg)


def _build_student_model(args: argparse.Namespace) -> nn.Module:
    if args.student_variant == "image":
        return StudentModel(
            StudentConfig(
                d_model=args.d_model,
                depth=args.num_layers,
                heads=args.num_heads,
                mode=args.student_mode,
                attn_return=args.student_attn_return,
                patch=args.student_patch,
                merge=args.student_merge,
                img_h=args.img_h,
                img_w=args.img_w,
                num_tokens=args.num_queries,
            )
        )
    if args.student_variant == "mm":
        return StudentMMModel(
            StudentMMConfig(
                d_model=args.d_model,
                depth=args.num_layers,
                heads=args.num_heads,
                mode="patch",
                attn_return=args.student_attn_return,
                patch=args.student_patch,
                merge=args.student_merge,
                img_h=args.img_h,
                img_w=args.img_w,
                num_tokens=args.num_queries,
                text_dim=args.text_dim,
                film_hidden=args.film_hidden,
            )
        )
    raise ValueError(f"Unknown student_variant={args.student_variant}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = _rewrite_cli_argv(list(sys.argv[1:] if argv is None else argv))
    p = argparse.ArgumentParser(description="ViTexSZ teacher, student and distillation training.")
    p.add_argument(
        "--config", type=str, required=True, help="Dataset YAML with shared and stage-specific settings"
    )
    p.add_argument(
        "--mode",
        type=str,
        default="distill_student",
        choices=["train_teacher", "train_student", "distill_student"],
        help="train_teacher: teacher consumes pt features; train_student: student consumes images; distill_student: hybrid",
    )
    p.add_argument("--img_root", type=str, default="")
    p.add_argument("--teacher_feat_root", type=str, default="")
    p.add_argument("--splits_json", type=str, default="")
    p.add_argument("--run_dir", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--pair_mode",
        type=str,
        default="paired_ieeg",
        choices=["seeg_only", "paired_ieeg", "random_ieeg"],
    )
    p.add_argument(
        "--rand_pair_refresh",
        type=str,
        default="fixed_per_sample",
        choices=["fixed_per_sample", "per_epoch"],
    )
    p.add_argument("--batch_seeg", type=int, default=2, help="must be even: k pos + k neg")
    p.add_argument("--eval_bs", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--num_queries", type=int, default=-1)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--student_patch", type=int, default=16)
    p.add_argument("--student_merge", type=int, default=2)
    p.add_argument("--student_variant", type=str, default="image", choices=["image", "mm"])
    p.add_argument("--text_emb_root", type=str, default="./SubData/PromptEmbeddings_Qwen3")
    p.add_argument("--text_dim", type=int, default=1024)
    p.add_argument("--film_hidden", type=int, default=512)
    p.add_argument("--img_h", type=int, default=2048)
    p.add_argument("--img_w", type=int, default=5248)
    p.add_argument("--teacher_mode", type=str, default="cls", choices=["cls", "patch"])
    p.add_argument("--student_mode", type=str, default="cls", choices=["cls", "patch"])
    p.add_argument("--student_attn_return", type=str, default="cls", choices=["none", "cls", "full"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--total_steps", type=int, default=-1)
    p.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--val_objective", type=str, default="acc", choices=["f1", "acc", "auc", "sens", "spec", "prec"]
    )
    p.add_argument(
        "--strict_objective",
        type=str,
        default="acc",
        choices=["f1", "acc", "auc", "sens", "spec", "prec"],
    )
    p.add_argument(
        "--partial_objective",
        type=str,
        default="acc",
        choices=["f1", "acc", "auc", "sens", "spec", "prec"],
    )
    p.add_argument(
        "--full_objective", type=str, default="acc", choices=["f1", "acc", "auc", "sens", "spec", "prec"]
    )
    p.add_argument("--t_min", type=float, default=0.0)
    p.add_argument("--t_max", type=float, default=1.0)
    p.add_argument("--spec_min", type=float, default=0.0)
    p.add_argument("--enable_partial_cheat", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable_full_cheat", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--no_save_ckpt", action="store_true", help="Skip writing *.pt; still write metrics.jsonl"
    )
    p.add_argument("--lambda_task", type=float, default=1.0)
    p.add_argument("--lambda_fd", type=float, default=1.0)
    p.add_argument("--lambda_cd", type=float, default=0.0)
    p.add_argument("--cd_mode", type=str, default="cls", choices=["cls", "patch", "all"])
    p.add_argument("--cd_loss", type=str, default="kl", choices=["kl", "mse"])
    p.add_argument("--cd_temperature", type=float, default=1.0)
    p.add_argument("--teacher_ckpt", type=str, default="")
    p.add_argument("--student_ckpt", type=str, default="")
    p.add_argument("--dry_run", action="store_true")
    preliminary = p.parse_args(argv)
    config = load_yaml(preliminary.config)
    options = {**config["training"], **config[preliminary.mode]}
    fields = {field.dest: field for field in p._actions}
    for key, value in options.items():
        if key not in vars(preliminary) or key in {"config", "mode"}:
            p.error(f"Unknown training setting {key}")
        if fields[key].choices and value not in fields[key].choices:
            p.error(f"Invalid value for {key}")
        if type(value) is not type(getattr(preliminary, key)):
            p.error(f"Invalid type for {key}")
    p.set_defaults(**options)
    args = p.parse_args(argv)
    for key in ("img_root", "teacher_feat_root", "splits_json", "run_dir", "text_emb_root"):
        setattr(args, key, _resolve_path(getattr(args, key), Path.cwd()))
    if args.teacher_ckpt:
        args.teacher_ckpt = _resolve_path(args.teacher_ckpt, Path.cwd())
    if args.student_ckpt:
        args.student_ckpt = _resolve_path(args.student_ckpt, Path.cwd())
    if args.mode in ["train_student", "distill_student"] and args.img_root == "":
        raise ValueError("--img_root is required for train_student / distill_student")
    if args.mode in ["train_teacher", "distill_student"] and args.teacher_feat_root == "":
        raise ValueError("--teacher_feat_root is required for train_teacher / distill_student")
    if args.splits_json == "":
        raise ValueError("--splits_json is required (or set training.splits_json in config)")
    if args.mode == "distill_student" and args.lambda_fd != 0:
        if args.teacher_mode != "patch" or args.student_mode != "patch":
            raise ValueError("VTKD requires --teacher_mode patch and --student_mode patch")
    if args.student_variant == "mm":
        if args.mode not in ("distill_student", "train_student"):
            raise ValueError("--student_variant mm is only supported for train student / distill")
        if args.text_emb_root == "":
            raise ValueError("--text_emb_root is required when --student_variant mm")
        if args.student_mode != "patch":
            raise ValueError("--student_variant mm requires --student_mode patch")

    return args


def _move_batch_to_device(batch: dict, device: str) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_all(args.seed)
    if args.run_dir == "":
        args.run_dir = os.path.join(
            str(project_root()), "outputs", f"{args.mode}_{time.strftime('%Y%m%d-%H%M%S')}"
        )
    os.makedirs(args.run_dir, exist_ok=True)
    device = args.device
    if device.startswith("cuda") and (not torch.cuda.is_available()):
        device = "cpu"
    if args.num_queries == -1 and args.mode in ["train_student", "distill_student"]:
        tmp_student_cfg = StudentConfig(
            d_model=args.d_model,
            depth=args.num_layers,
            heads=args.num_heads,
            mode=args.student_mode,
            attn_return=args.student_attn_return,
            patch=args.student_patch,
            merge=args.student_merge,
            img_h=args.img_h,
            img_w=args.img_w,
            num_tokens=None,
        )
        args.num_queries = int(tmp_student_cfg.num_tokens)
    elif args.num_queries == -1 and args.mode == "train_teacher":
        args.num_queries = int(
            StudentConfig(
                patch=args.student_patch,
                merge=args.student_merge,
                img_h=args.img_h,
                img_w=args.img_w,
                num_tokens=None,
            ).num_tokens
        )
    pairing = PairingConfig(
        mode=args.pair_mode, seed=args.seed, rand_pair_refresh=args.rand_pair_refresh
    )
    folders = load_data_folders_from_splits(args.splits_json)
    student_text_emb_root = args.text_emb_root if args.student_variant == "mm" else None
    val_search_cfg = ThresholdSearchConfig(
        objective=args.val_objective, t_min=args.t_min, t_max=args.t_max, spec_min=args.spec_min
    )
    full_search_cfg = ThresholdSearchConfig(
        objective=args.val_objective, t_min=args.t_min, t_max=args.t_max, spec_min=args.spec_min
    )
    plan = SavePlan(
        strict_rules=[BestRule(name=args.strict_objective, key=args.strict_objective, maximize=True)],
        partial_rules=[BestRule(name=args.partial_objective, key=args.partial_objective, maximize=True)],
        full_rules=[BestRule(name=args.full_objective, key=args.full_objective, maximize=True)],
        strict_search=val_search_cfg,
        full_search=full_search_cfg,
        enable_partial=args.enable_partial_cheat,
        enable_full=args.enable_full_cheat,
        save_ckpt=not bool(args.no_save_ckpt),
    )
    tcfg = TrainConfig(
        device=device,
        use_amp=bool(args.use_amp),
        bf16=bool(args.bf16),
        log_every=50,
        eval_every=1,
        max_steps_per_epoch=-1,
    )
    if args.mode == "train_teacher":
        train_dl = make_train_loader(
            feat_root=args.teacher_feat_root,
            splits_json=args.splits_json,
            split_name="train",
            pairing=pairing,
            batch_seeg=args.batch_seeg,
            seed=args.seed,
            folders=folders,
            num_workers=args.num_workers,
            pin_memory=device.startswith("cuda"),
        )
        val_dl = make_eval_loader(
            feat_root=args.teacher_feat_root,
            splits_json=args.splits_json,
            split_name="val",
            pairing=pairing,
            eval_bs=args.eval_bs,
            eval_mode="balanced",
            seed=args.seed,
            folders=folders,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.startswith("cuda"),
        )
        test_dl = make_eval_loader(
            feat_root=args.teacher_feat_root,
            splits_json=args.splits_json,
            split_name="test",
            pairing=pairing,
            eval_bs=args.eval_bs,
            eval_mode="realistic",
            seed=args.seed,
            folders=folders,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.startswith("cuda"),
        )
    elif args.mode == "train_student":
        train_dl = make_student_train_loader(
            img_root=args.img_root,
            splits_json=args.splits_json,
            split_name="train",
            batch_seeg=args.batch_seeg,
            seed=args.seed,
            folders=folders,
            num_workers=args.num_workers,
            pin_memory=device.startswith("cuda"),
            img_h=args.img_h,
            img_w=args.img_w,
            text_emb_root=student_text_emb_root,
        )
        val_dl = make_student_eval_loader(
            img_root=args.img_root,
            splits_json=args.splits_json,
            split_name="val",
            eval_bs=args.eval_bs,
            eval_mode="balanced",
            seed=args.seed,
            folders=folders,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.startswith("cuda"),
            img_h=args.img_h,
            img_w=args.img_w,
            text_emb_root=student_text_emb_root,
        )
        test_dl = make_student_eval_loader(
            img_root=args.img_root,
            splits_json=args.splits_json,
            split_name="test",
            eval_bs=args.eval_bs,
            eval_mode="realistic",
            seed=args.seed,
            folders=folders,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.startswith("cuda"),
            img_h=args.img_h,
            img_w=args.img_w,
            text_emb_root=student_text_emb_root,
        )
    else:
        train_dl = make_distill_train_loader(
            img_root=args.img_root,
            feat_root=args.teacher_feat_root,
            splits_json=args.splits_json,
            split_name="train",
            pairing=pairing,
            batch_seeg=args.batch_seeg,
            seed=args.seed,
            folders=folders,
            num_workers=args.num_workers,
            pin_memory=device.startswith("cuda"),
            img_h=args.img_h,
            img_w=args.img_w,
            text_emb_root=student_text_emb_root,
        )
        val_dl = make_student_eval_loader(
            img_root=args.img_root,
            splits_json=args.splits_json,
            split_name="val",
            eval_bs=args.eval_bs,
            eval_mode="balanced",
            seed=args.seed,
            folders=folders,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.startswith("cuda"),
            img_h=args.img_h,
            img_w=args.img_w,
            text_emb_root=student_text_emb_root,
        )
        test_dl = make_student_eval_loader(
            img_root=args.img_root,
            splits_json=args.splits_json,
            split_name="test",
            eval_bs=args.eval_bs,
            eval_mode="realistic",
            seed=args.seed,
            folders=folders,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.startswith("cuda"),
            img_h=args.img_h,
            img_w=args.img_w,
            text_emb_root=student_text_emb_root,
        )
    if args.mode != "train_student" and args.pair_mode == "paired_ieeg":
        dataset = train_dl.dataset
        matched = sum(((row["patient_id"], row["stem"]) in dataset.ieeg_map for row in dataset.samples))
        print(
            f"[train] Exact iEEG matches {matched}/{len(dataset)}. Missing windows use masked iEEG inputs."
        )
    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * args.epochs if args.total_steps == -1 else int(args.total_steps)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    teacher = None
    student = None
    if args.mode == "train_teacher":
        model = _build_teacher_model(args).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = _cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        trainer = SingleModelTrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=nn.BCEWithLogitsLoss(),
            run_dir=args.run_dir,
            save_plan=plan,
            config=tcfg,
        )
    elif args.mode == "train_student":
        model = _build_student_model(args).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = _cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        trainer = SingleModelTrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=nn.BCEWithLogitsLoss(),
            run_dir=args.run_dir,
            save_plan=plan,
            config=tcfg,
        )
    else:
        teacher = _build_teacher_model(args).to(device)
        if args.teacher_ckpt == "":
            raise ValueError("--teacher_ckpt is required for distill_student")
        CheckpointManager(save_dir=args.run_dir).load_model(args.teacher_ckpt, teacher, strict=True)
        student = _build_student_model(args).to(device)
        if args.student_ckpt:
            ckpt_data = torch.load(args.student_ckpt, map_location="cpu")
            student.load_state_dict(
                ckpt_data["model"]
                if isinstance(ckpt_data, dict) and "model" in ckpt_data
                else ckpt_data,
                strict=False,
            )
        distill_loss_fn = build_distill_loss_fn(
            DistillLossConfig(
                lambda_task=args.lambda_task,
                lambda_fd=args.lambda_fd,
                lambda_cd=args.lambda_cd,
                cd_mode=args.cd_mode,
                cd_loss=args.cd_loss,
                cd_temperature=args.cd_temperature,
            )
        )
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = _cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        trainer = DistillTrainer(
            teacher=teacher,
            student=student,
            optimizer=optimizer,
            scheduler=scheduler,
            distill_loss_fn=distill_loss_fn,
            run_dir=args.run_dir,
            save_plan=plan,
            config=tcfg,
            freeze_teacher=True,
            use_vtkd=args.lambda_fd != 0,
        )
    if args.dry_run:
        batch = next(iter(train_dl))
        if not batch:
            print("[DryRun] got empty batch.")
            return
        b = _move_batch_to_device(batch, device)
        if args.mode == "distill_student":
            assert teacher is not None and student is not None
            t_pack = (
                trainer._forward_pack_teacher(b)
                if hasattr(trainer, "_forward_pack_teacher")
                else teacher.forward_pack(
                    b["t_seeg_feat"], b.get("t_seeg_mask"), b.get("t_ieeg_feat"), b.get("t_ieeg_mask")
                )
            )
            s_pack = (
                trainer._forward_pack_student(b)
                if hasattr(trainer, "_forward_pack_student")
                else student.forward_pack(b["s_img"], None, None, None)
            )
            print("[DryRun] teacher logits:", tuple(t_pack["logits"].shape))
            print("[DryRun] student logits:", tuple(s_pack["logits"].shape))
        else:
            pack = trainer._forward_pack(b) if hasattr(trainer, "_forward_pack") else None
            _ = pack["logits"] if isinstance(pack, dict) else pack
            print("[DryRun] logits check passed.")
        return
    trainer.fit(train_dl=train_dl, val_dl=val_dl, test_dl=test_dl, epochs=args.epochs)
    print_best_test_summaries(args.run_dir)


if __name__ == "__main__":
    main()
