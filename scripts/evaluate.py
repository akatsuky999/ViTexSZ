import json
import sys
from pathlib import Path

import torch

from ViTexSZ.cli import _build_student_model, parse_args
from ViTexSZ.data.datasets import load_data_folders_from_splits, make_student_eval_loader
from ViTexSZ.training.eval_save import CheckpointManager, evaluate
from ViTexSZ.utils.seed import seed_all


def main():
    args = parse_args(["train", "student", *sys.argv[1:]])
    if args.mode != "train_student" or not args.student_ckpt:
        raise ValueError("Specify --student_ckpt for student evaluation.")
    seed_all(args.seed)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model = _build_student_model(args).to(device)
    path = Path(args.student_ckpt)
    if not path.is_file():
        raise FileNotFoundError(path)
    epoch, meta = CheckpointManager(str(path.parent)).load_model(str(path), model, strict=True)
    if meta.get("kind") != "strict" or "best_t_val" not in meta:
        raise ValueError("A strict checkpoint with its validation threshold is required.")
    loader = make_student_eval_loader(
        img_root=args.img_root,
        splits_json=args.splits_json,
        split_name="test",
        eval_bs=args.eval_bs,
        eval_mode="realistic",
        seed=args.seed,
        folders=load_data_folders_from_splits(args.splits_json),
        num_workers=args.num_workers,
        img_h=args.img_h,
        img_w=args.img_w,
        text_emb_root=args.text_emb_root if args.student_variant == "mm" else None,
    )
    result = evaluate(
        model, loader, device=device, use_amp=args.use_amp, bf16=args.bf16, threshold=meta["best_t_val"]
    )
    print(
        json.dumps(
            {
                "epoch": epoch,
                "split": "test",
                "selection": "validation",
                "auc": result.auc,
                **result.metrics.to_dict(),
            }
        )
    )


if __name__ == "__main__":
    main()
