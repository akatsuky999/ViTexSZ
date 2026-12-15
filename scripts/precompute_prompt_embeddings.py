from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def normalize_patient_id(name: str) -> str:
    return re.sub(r"[\s~～·]+", "", str(name)).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_path(path: str, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (root / p).resolve()


def find_prompt_files(prompt_root: Path, prompt_filename: str) -> List[Path]:
    files = sorted(p for p in prompt_root.glob(f"*/{prompt_filename}") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No {prompt_filename!r} files found under {prompt_root}")
    return files


def find_flat_prompt_files(prompt_root: Path, prompt_glob: str) -> List[Path]:
    files = sorted(p for p in prompt_root.glob(prompt_glob) if p.is_file() and p.suffix.lower() == ".md")
    if not files:
        raise FileNotFoundError(f"No files matching {prompt_glob!r} under {prompt_root}")
    return files


def choose_torch_dtype(dtype: str, device: torch.device) -> torch.dtype | None:
    dtype = dtype.lower()
    if dtype == "auto":
        return None
    if dtype == "float32":
        return torch.float32
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "cuda_bfloat16":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    raise ValueError(f"Unsupported dtype={dtype}")


def last_valid_token_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    lengths = attention_mask.long().sum(dim=1).clamp_min(1)
    last_idx = lengths - 1
    row_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
    return last_hidden_state[row_idx, last_idx]


def load_patient_ids_from_splits(splits_json: Path) -> List[str]:
    with splits_json.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    patient_ids: List[str] = []
    for key in ("train", "val", "test"):
        patient_ids.extend(str(x) for x in splits.get(key, []))
    if not patient_ids:
        raise ValueError(f"No patient ids found in splits json: {splits_json}")
    return sorted(set(patient_ids))


def load_uniform_prompt_records(splits_json: Path, uniform_prompt: str) -> List[Dict[str, Any]]:
    text = str(uniform_prompt or "").strip()
    if not text:
        raise ValueError("uniform_prompt must be non-empty")
    records: List[Dict[str, Any]] = []
    for patient_id in load_patient_ids_from_splits(splits_json):
        records.append(
            {
                "patient_id": patient_id,
                "patient_key": normalize_patient_id(patient_id),
                "prompt_path": f"uniform_prompt:{splits_json}",
                "text": text,
                "sha256": sha256_text(text),
            }
        )
    return records


def load_prompt_records(
    prompt_root: Path,
    prompt_filename: str,
    layout: str = "nested",
) -> List[Dict[str, Any]]:
    if layout == "flat":
        paths = find_flat_prompt_files(prompt_root, "*.md")
        patient_ids = [path.stem for path in paths]
    elif layout == "nested":
        paths = find_prompt_files(prompt_root, prompt_filename)
        patient_ids = [path.parent.name for path in paths]
    else:
        raise ValueError(f"Unsupported prompt layout: {layout}")

    records: List[Dict[str, Any]] = []
    for path, patient_id in zip(paths, patient_ids):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty prompt file: {path}")
        records.append(
            {
                "patient_id": patient_id,
                "patient_key": normalize_patient_id(patient_id),
                "prompt_path": str(path),
                "text": text,
                "sha256": sha256_text(text),
            }
        )
    return records


def save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Precompute one Qwen3-Embedding last-token embedding .pt file per patient prompt."
    )
    parser.add_argument("--model_path", type=str, default="./Models/Qwen3-Embedding-0.6B")
    parser.add_argument("--prompt_root", type=str, default="./EEG_dataset/Prompt")
    parser.add_argument("--prompt_filename", type=str, default="case_prompt.md")
    parser.add_argument(
        "--prompt_layout",
        type=str,
        default="nested",
        choices=["nested", "flat"],
        help="nested: prompt_root/<patient>/case_prompt.md; flat: prompt_root/<patient_id>.md",
    )
    parser.add_argument(
        "--splits_json",
        type=str,
        default="",
        help="When set with --uniform_prompt, embed one shared prompt for all patients in the split JSON.",
    )
    parser.add_argument(
        "--uniform_prompt",
        type=str,
        default="",
        help="Shared prompt text used with --splits_json.",
    )
    parser.add_argument("--out_dir", type=str, default="./SubData/PromptEmbeddings_Qwen3")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype",
        type=str,
        default="cuda_bfloat16",
        choices=["auto", "float32", "float16", "bfloat16", "cuda_bfloat16"],
    )
    parser.add_argument("--normalize", action="store_true", help="L2-normalize saved embeddings.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing per-patient .pt files.")
    args = parser.parse_args()

    prompt_root = resolve_path(args.prompt_root, repo_root)
    model_path = resolve_path(args.model_path, repo_root)
    out_dir = resolve_path(args.out_dir, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    )
    torch_dtype = choose_torch_dtype(args.dtype, device)

    if args.splits_json and args.uniform_prompt:
        splits_json = resolve_path(args.splits_json, repo_root)
        records = load_uniform_prompt_records(splits_json, args.uniform_prompt)
        prompt_source = str(splits_json)
    else:
        records = load_prompt_records(prompt_root, args.prompt_filename, layout=args.prompt_layout)
        prompt_source = str(prompt_root)
    by_key: Dict[str, Dict[str, Any]] = {}
    duplicate_keys: Dict[str, List[str]] = {}
    for record in records:
        key = record["patient_key"]
        if key in by_key:
            duplicate_keys.setdefault(key, [by_key[key]["patient_id"]]).append(record["patient_id"])
        by_key[key] = record
    if duplicate_keys:
        raise ValueError(f"Duplicate normalized patient keys found: {duplicate_keys}")

    print(f"[prompt-emb] model_path={model_path}")
    print(f"[prompt-emb] prompt_source={prompt_source}")
    print(f"[prompt-emb] out_dir={out_dir}")
    print(
        f"[prompt-emb] n_prompts={len(records)} device={device} dtype={args.dtype} max_length={args.max_length}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        padding_side="right",
    )
    model_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
    }
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    model = AutoModel.from_pretrained(str(model_path), **model_kwargs).to(device)
    model.eval()

    index: Dict[str, Any] = {
        "model_path": str(model_path),
        "prompt_source": prompt_source,
        "prompt_filename": args.prompt_filename,
        "prompt_layout": args.prompt_layout,
        "pooling": "last_valid_token",
        "hidden_size": int(getattr(model.config, "hidden_size", 0)),
        "max_length": int(args.max_length),
        "normalized": bool(args.normalize),
        "count": len(records),
        "patients": {},
    }
    all_embeddings: Dict[str, torch.Tensor] = {}

    batch_size = max(1, int(args.batch_size))
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        texts = [r["text"] for r in batch]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(args.max_length),
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.inference_mode():
            outputs = model(**encoded, output_hidden_states=False, return_dict=True)
            if not hasattr(outputs, "last_hidden_state") or outputs.last_hidden_state is None:
                raise RuntimeError(
                    "Model output does not contain last_hidden_state; cannot build token embeddings."
                )
            emb = last_valid_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
            if args.normalize:
                emb = F.normalize(emb, p=2, dim=-1)
            emb = emb.detach().float().cpu()

        for row, record in enumerate(batch):
            out_path = out_dir / f"{record['patient_key']}.pt"
            if out_path.exists() and not args.force:
                saved = torch.load(out_path, map_location="cpu", weights_only=False)
                saved_emb = (
                    saved["embedding"] if isinstance(saved, dict) and "embedding" in saved else saved
                )
                if not torch.is_tensor(saved_emb):
                    raise ValueError(f"Existing embedding file is not tensor-like: {out_path}")
                all_embeddings[record["patient_key"]] = saved_emb.float().cpu()
                status = "kept"
            else:
                payload = {
                    "embedding": emb[row],
                    "patient_id": record["patient_id"],
                    "patient_key": record["patient_key"],
                    "prompt_path": record["prompt_path"],
                    "prompt_sha256": record["sha256"],
                    "model_path": str(model_path),
                    "pooling": "last_valid_token",
                    "normalized": bool(args.normalize),
                    "shape": list(emb[row].shape),
                }
                torch.save(payload, out_path)
                all_embeddings[record["patient_key"]] = emb[row]
                status = "saved"

            index["patients"][record["patient_key"]] = {
                "patient_id": record["patient_id"],
                "patient_key": record["patient_key"],
                "prompt_path": record["prompt_path"],
                "prompt_sha256": record["sha256"],
                "embedding_path": str(out_path),
                "shape": list(all_embeddings[record["patient_key"]].shape),
                "status": status,
            }
            print(
                f"[prompt-emb] {status}: {record['patient_id']} -> {out_path.name} shape={tuple(all_embeddings[record['patient_key']].shape)}"
            )

    torch.save(
        {
            "embeddings": all_embeddings,
            "index": index,
        },
        out_dir / "all_embeddings.pt",
    )
    save_json(out_dir / "index.json", index)
    print(f"[prompt-emb] done. wrote {out_dir / 'index.json'} and {out_dir / 'all_embeddings.pt'}")


if __name__ == "__main__":
    main()
