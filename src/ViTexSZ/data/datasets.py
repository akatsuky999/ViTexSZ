from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler

try:
    from torchvision import transforms

    _HAS_TORCHVISION = True
except Exception as e:
    transforms = None
    _HAS_TORCHVISION = False
    _TORCHVISION_IMPORT_ERR = e
import numpy as np


def _build_img_tf(img_h: int, img_w: int):
    if _HAS_TORCHVISION:
        return transforms.Compose([transforms.Resize((img_h, img_w)), transforms.ToTensor()])

    def _tf(im: Image.Image) -> torch.Tensor:
        im = im.resize((img_w, img_h), resample=Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = arr.transpose(2, 0, 1)
        return torch.from_numpy(arr)

    return _tf


def normalize_patient_id(name: str) -> str:
    return re.sub(r"[\s~～·]+", "", str(name)).strip()


def _extract_embedding_tensor(payload: Any, path: Path) -> torch.Tensor:
    if isinstance(payload, dict) and "embedding" in payload:
        emb = payload["embedding"]
    else:
        emb = payload
    if not torch.is_tensor(emb):
        raise ValueError(f"Embedding payload is not a tensor: {path}")
    if emb.ndim != 1:
        raise ValueError(f"Prompt embedding must be 1D [D], got {tuple(emb.shape)} at {path}")
    return emb.float().cpu()


def load_prompt_embeddings(text_emb_root: Optional[str]) -> Optional[Dict[str, torch.Tensor]]:
    if not text_emb_root:
        return None

    root = Path(text_emb_root)
    if not root.exists():
        raise FileNotFoundError(f"text_emb_root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"text_emb_root must be a directory: {root}")

    all_pt = root / "all_embeddings.pt"
    if all_pt.exists():
        payload = torch.load(all_pt, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and isinstance(payload.get("embeddings"), dict):
            return {normalize_patient_id(k): v.float().cpu() for k, v in payload["embeddings"].items()}
        if isinstance(payload, dict):
            out: Dict[str, torch.Tensor] = {}
            for k, v in payload.items():
                if torch.is_tensor(v):
                    out[normalize_patient_id(k)] = v.float().cpu()
            if out:
                return out
        raise ValueError(f"Cannot read embeddings from {all_pt}")

    index_json = root / "index.json"
    if index_json.exists():
        index = json.loads(index_json.read_text(encoding="utf-8"))
        patients = index.get("patients", {})
        out: Dict[str, torch.Tensor] = {}
        for key, info in patients.items():
            emb_path = Path(info["embedding_path"])
            if not emb_path.is_absolute():
                emb_path = root / emb_path
            payload = torch.load(emb_path, map_location="cpu", weights_only=False)
            out[normalize_patient_id(key)] = _extract_embedding_tensor(payload, emb_path)
        if out:
            return out
        raise ValueError(f"No patient embeddings found in {index_json}")

    out = {}
    for path in sorted(root.glob("*.pt")):
        if path.name == "all_embeddings.pt":
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and payload.get("patient_key"):
            key = normalize_patient_id(payload["patient_key"])
        else:
            key = normalize_patient_id(path.stem)
        out[key] = _extract_embedding_tensor(payload, path)
    if not out:
        raise FileNotFoundError(f"No prompt embedding .pt files found under {root}")
    return out


def require_prompt_embedding(
    prompt_embeddings: Optional[Dict[str, torch.Tensor]],
    patient_id: Any,
) -> torch.Tensor:
    if prompt_embeddings is None:
        raise RuntimeError(
            "prompt_embeddings is None; pass text_emb_root to enable multimodal student batches."
        )
    key = normalize_patient_id(str(patient_id))
    if key not in prompt_embeddings:
        available = ", ".join(sorted(prompt_embeddings.keys())[:8])
        raise KeyError(
            f"Missing prompt embedding for patient_id={patient_id!r} normalized={key!r}. "
            f"Available examples: {available}"
        )
    return prompt_embeddings[key]


@dataclass(frozen=True)
class DataFolders:
    seeg_normal: str = "Normal_ScalpEEG"
    seeg_pos: str = "Seizure_ScalpEEG"
    ieeg_normal: str = "Normal_IEEG"
    ieeg_pos: str = "Seizure_IEEG"
    img_seeg_normal: str = "Normal_ScalpEEG"
    img_seeg_pos: str = "Seizure_ScalpEEG"


@dataclass(frozen=True)
class PairingConfig:
    mode: str
    seed: int = 42
    rand_pair_refresh: str = "fixed_per_sample"


def load_split_patients(splits_json: str, split_name: str) -> List[str]:
    with open(splits_json, "r", encoding="utf-8") as f:
        splits = json.load(f)
    if split_name not in splits:
        raise KeyError(f"split_name={split_name} not in splits_json keys={list(splits.keys())}")
    return splits[split_name]


def load_data_folders_from_splits(splits_json: str) -> DataFolders:
    if not splits_json:
        return DataFolders()
    with open(splits_json, "r", encoding="utf-8") as f:
        splits = json.load(f)
    folder_names = splits.get("folder_names") or {}
    normal = folder_names.get("normal")
    seizure = folder_names.get("seizure")
    ieeg_normal = folder_names.get("ieeg_normal")
    ieeg_seizure = folder_names.get("ieeg_seizure")
    if normal and seizure:
        kwargs = dict(
            seeg_normal=str(normal),
            seeg_pos=str(seizure),
            img_seeg_normal=str(normal),
            img_seeg_pos=str(seizure),
        )
        if ieeg_normal:
            kwargs["ieeg_normal"] = str(ieeg_normal)
        if ieeg_seizure:
            kwargs["ieeg_pos"] = str(ieeg_seizure)
        return DataFolders(**kwargs)
    return DataFolders()


def _iter_files(root: Path, suffixes: Tuple[str, ...]) -> List[Path]:
    if not root.exists():
        return []
    out: List[Path] = []
    for suf in suffixes:
        out.extend([p for p in root.rglob(f"*{suf}") if p.is_file()])
    return sorted(out)


def _patient_id_from_path(p: Path, class_root: Path) -> str:
    rel = p.relative_to(class_root)
    return rel.parts[0] if len(rel.parts) >= 2 else "UNKNOWN"


def _stem_from_path(p: Path) -> str:
    return p.stem


def build_feature_index(
    feat_root: str, folders: DataFolders = DataFolders(), patients: Optional[List[str]] = None
) -> Tuple[
    List[Dict[str, Any]],
    Dict[Tuple[str, str], str],
    Dict[Tuple[str, str], str],
    Dict[Tuple[str, int], List[str]],
]:
    feat_root_p = Path(feat_root)
    patient_set = set(patients) if patients is not None else None
    seeg_samples: List[Dict[str, Any]] = []
    seeg_map: Dict[Tuple[str, str], str] = {}
    for class_folder, label in [(folders.seeg_normal, 0), (folders.seeg_pos, 1)]:
        class_root = feat_root_p / class_folder
        for pt in _iter_files(class_root, (".pt",)):
            patient_id = _patient_id_from_path(pt, class_root)
            if patient_set is not None and patient_id not in patient_set:
                continue
            stem = _stem_from_path(pt)
            path = str(pt)
            seeg_samples.append(
                {"seeg_path": path, "label": int(label), "patient_id": patient_id, "stem": stem}
            )
            seeg_map[patient_id, stem] = path
    ieeg_map: Dict[Tuple[str, str], str] = {}
    ieeg_pool: Dict[Tuple[str, int], List[str]] = {}
    for class_folder, label in [(folders.ieeg_normal, 0), (folders.ieeg_pos, 1)]:
        class_root = feat_root_p / class_folder
        for pt in _iter_files(class_root, (".pt",)):
            patient_id = _patient_id_from_path(pt, class_root)
            if patient_set is not None and patient_id not in patient_set:
                continue
            stem = _stem_from_path(pt)
            path = str(pt)
            ieeg_map[patient_id, stem] = path
            ieeg_pool.setdefault((patient_id, int(label)), []).append(path)
    return (seeg_samples, seeg_map, ieeg_map, ieeg_pool)


def build_image_index(
    img_root: str, folders: DataFolders = DataFolders(), patients: Optional[List[str]] = None
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], str]]:
    img_root_p = Path(img_root)
    patient_set = set(patients) if patients is not None else None
    seeg_img_samples: List[Dict[str, Any]] = []
    seeg_img_map: Dict[Tuple[str, str], str] = {}
    for class_folder, label in [(folders.img_seeg_normal, 0), (folders.img_seeg_pos, 1)]:
        class_root = img_root_p / class_folder
        for im in _iter_files(class_root, (".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            patient_id = _patient_id_from_path(im, class_root)
            if patient_set is not None and patient_id not in patient_set:
                continue
            stem = _stem_from_path(im)
            path = str(im)
            seeg_img_samples.append(
                {"img_path": path, "label": int(label), "patient_id": patient_id, "stem": stem}
            )
            seeg_img_map[patient_id, stem] = path
    return (seeg_img_samples, seeg_img_map)


def build_eval_sample_list(
    samples: List[Dict[str, Any]],
    eval_mode: str = "realistic",
    n_per_class: Optional[int] = None,
    seed: int = 42,
    label_key: str = "label",
) -> List[Dict[str, Any]]:
    if eval_mode not in ("realistic", "balanced"):
        raise ValueError("eval_mode must be 'realistic' or 'balanced'")
    if eval_mode == "realistic":
        return list(samples)
    pos = [s for s in samples if int(s[label_key]) == 1]
    neg = [s for s in samples if int(s[label_key]) == 0]
    if len(pos) == 0 or len(neg) == 0:
        return list(samples)
    k = min(len(pos), len(neg)) if n_per_class is None else int(n_per_class)
    k = max(1, min(k, len(pos), len(neg)))
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = pos[:k] + neg[:k]
    rng.shuffle(out)
    return out


def _stable_hash_int(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


class DistillFeatureDataset:
    def __init__(
        self,
        seeg_samples: List[Dict[str, Any]],
        ieeg_map: Dict[Tuple[str, str], str],
        ieeg_pool: Dict[Tuple[str, int], List[str]],
        pairing: PairingConfig,
        epoch: int = 0,
    ):
        self.samples = seeg_samples
        self.ieeg_map = ieeg_map
        self.ieeg_pool = ieeg_pool
        self.pairing = pairing
        self._epoch = int(epoch)
        if self.pairing.mode not in ("seeg_only", "paired_ieeg", "random_ieeg"):
            raise ValueError(f"Unknown pairing.mode={self.pairing.mode}")
        if self.pairing.rand_pair_refresh not in ("fixed_per_sample", "per_epoch"):
            raise ValueError(f"Unknown rand_pair_refresh={self.pairing.rand_pair_refresh}")

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def _choose_random_ieeg(self, patient_id: str, label: int, idx: int) -> Optional[str]:
        pool = self.ieeg_pool.get((patient_id, int(label)), [])
        if not pool:
            return None
        if self.pairing.rand_pair_refresh == "fixed_per_sample":
            key = f"{self.pairing.seed}|{idx}|{patient_id}|{label}"
        else:
            key = f"{self.pairing.seed}|{self._epoch}|{idx}|{patient_id}|{label}"
        j = _stable_hash_int(key) % len(pool)
        return pool[j]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        patient_id = s["patient_id"]
        stem = s["stem"]
        label = int(s["label"])
        if self.pairing.mode == "seeg_only":
            ieeg_path = None
        elif self.pairing.mode == "paired_ieeg":
            ieeg_path = self.ieeg_map.get((patient_id, stem), None)
        else:
            ieeg_path = self._choose_random_ieeg(patient_id, label, idx)
        return {
            "seeg_path": s["seeg_path"],
            "ieeg_path": ieeg_path,
            "label": label,
            "patient_id": patient_id,
            "stem": stem,
        }


class StudentImageDataset:
    def __init__(self, seeg_img_samples: List[Dict[str, Any]], epoch: int = 0):
        self.samples = seeg_img_samples
        self._epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        return {
            "img_path": s["img_path"],
            "label": int(s["label"]),
            "patient_id": s["patient_id"],
            "stem": s["stem"],
        }


class DistillHybridDataset:
    def __init__(
        self,
        seeg_img_samples: List[Dict[str, Any]],
        seeg_pt_map: Dict[Tuple[str, str], str],
        ieeg_map: Dict[Tuple[str, str], str],
        ieeg_pool: Dict[Tuple[str, int], List[str]],
        pairing: PairingConfig,
        epoch: int = 0,
        require_teacher_seeg: bool = True,
    ):
        self.all_img_samples = seeg_img_samples
        self.seeg_pt_map = seeg_pt_map
        self.ieeg_map = ieeg_map
        self.ieeg_pool = ieeg_pool
        self.pairing = pairing
        self._epoch = int(epoch)
        self.samples: List[Dict[str, Any]] = []
        for s in self.all_img_samples:
            key = (s["patient_id"], s["stem"])
            if not require_teacher_seeg or key in self.seeg_pt_map:
                self.samples.append(s)
        if self.pairing.mode not in ("seeg_only", "paired_ieeg", "random_ieeg"):
            raise ValueError(f"Unknown pairing.mode={self.pairing.mode}")
        if self.pairing.rand_pair_refresh not in ("fixed_per_sample", "per_epoch"):
            raise ValueError(f"Unknown rand_pair_refresh={self.pairing.rand_pair_refresh}")

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def _choose_random_ieeg(self, patient_id: str, label: int, idx: int) -> Optional[str]:
        pool = self.ieeg_pool.get((patient_id, int(label)), [])
        if not pool:
            return None
        if self.pairing.rand_pair_refresh == "fixed_per_sample":
            key = f"{self.pairing.seed}|{idx}|{patient_id}|{label}"
        else:
            key = f"{self.pairing.seed}|{self._epoch}|{idx}|{patient_id}|{label}"
        j = _stable_hash_int(key) % len(pool)
        return pool[j]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        patient_id = s["patient_id"]
        stem = s["stem"]
        label = int(s["label"])
        t_seeg = self.seeg_pt_map.get((patient_id, stem), None)
        if t_seeg is None:
            t_seeg = ""
        if self.pairing.mode == "seeg_only":
            t_ieeg = None
        elif self.pairing.mode == "paired_ieeg":
            t_ieeg = self.ieeg_map.get((patient_id, stem), None)
        else:
            t_ieeg = self._choose_random_ieeg(patient_id, label, idx)
        return {
            "s_img_path": s["img_path"],
            "t_seeg_path": t_seeg,
            "t_ieeg_path": t_ieeg,
            "label": label,
            "patient_id": patient_id,
            "stem": stem,
        }


class DistillFeatureCollator:
    def __init__(self, missing_policy: str = "dummy", return_meta: bool = True):
        if missing_policy not in ("dummy", "skip", "error"):
            raise ValueError("missing_policy must be one of dummy/skip/error")
        self.missing_policy = missing_policy
        self.return_meta = return_meta

    def _load_feat(self, path: str) -> torch.Tensor:
        x = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2:
            raise ValueError(f"Feature must be 2D [T,D], got {tuple(x.shape)} from {path}")
        return x.float()

    @staticmethod
    @staticmethod
    def _pad_and_mask(seq_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        lengths = [t.size(0) for t in seq_list]
        padded = pad_sequence(seq_list, batch_first=True, padding_value=0.0)
        Tmax = padded.size(1)
        valid = torch.zeros((len(seq_list), Tmax), dtype=torch.bool)
        for i, L in enumerate(lengths):
            valid[i, :L] = True
        return (padded, valid)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.missing_policy == "skip":
            batch = [b for b in batch if b.get("ieeg_path") is not None]
            if len(batch) == 0:
                return {}
        seeg_list: List[torch.Tensor] = []
        ieeg_list: List[torch.Tensor] = []
        labels: List[int] = []
        meta = {"seeg_path": [], "ieeg_path": [], "patient_id": [], "stem": []}
        D: Optional[int] = None
        for b in batch:
            seeg = self._load_feat(b["seeg_path"])
            seeg_list.append(seeg)
            labels.append(int(b["label"]))
            if D is None:
                D = seeg.size(1)
            if self.return_meta:
                meta["seeg_path"].append(b["seeg_path"])
                meta["ieeg_path"].append(b.get("ieeg_path"))
                meta["patient_id"].append(b.get("patient_id"))
                meta["stem"].append(b.get("stem"))
        if D is None:
            raise RuntimeError("Empty batch.")
        for b in batch:
            ip = b.get("ieeg_path")
            if ip is None:
                if self.missing_policy == "error":
                    raise FileNotFoundError(f"Missing ieeg for sample: {b}")
                dummy = torch.zeros((1, D), dtype=torch.float32)
                ieeg_list.append(dummy)
            else:
                ieeg = self._load_feat(ip)
                if ieeg.size(1) != D:
                    raise ValueError(f"Embed dim mismatch: seeg D={D} vs ieeg D={ieeg.size(1)} at {ip}")
                ieeg_list.append(ieeg)
        seeg_feat, seeg_mask = self._pad_and_mask(seeg_list)
        ieeg_feat, ieeg_mask = self._pad_and_mask(ieeg_list)
        for i, b in enumerate(batch):
            if b.get("ieeg_path") is None:
                ieeg_mask[i, :] = False
        out = {
            "seeg_feat": seeg_feat,
            "seeg_mask": seeg_mask,
            "ieeg_feat": ieeg_feat,
            "ieeg_mask": ieeg_mask,
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if self.return_meta:
            out["meta"] = meta
        return out


class StudentImageCollator:
    def __init__(
        self,
        img_h: int = 2048,
        img_w: int = 5248,
        text_emb_root: Optional[str] = None,
        return_meta: bool = True,
    ):
        self.return_meta = return_meta
        self.tf = _build_img_tf(img_h, img_w)
        self.prompt_embeddings = load_prompt_embeddings(text_emb_root)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        imgs: List[torch.Tensor] = []
        text_feats: List[torch.Tensor] = []
        labels: List[int] = []
        meta = {"img_path": [], "patient_id": [], "stem": []}

        for b in batch:
            p = b["img_path"]
            im = Image.open(p).convert("RGB")
            imgs.append(self.tf(im))
            if self.prompt_embeddings is not None:
                text_feats.append(require_prompt_embedding(self.prompt_embeddings, b.get("patient_id")))
            labels.append(int(b["label"]))
            if self.return_meta:
                meta["img_path"].append(p)
                meta["patient_id"].append(b.get("patient_id"))
                meta["stem"].append(b.get("stem"))

        x = torch.stack(imgs, dim=0)
        seeg_mask = torch.ones((x.size(0), 1), dtype=torch.bool)

        out = {
            "seeg_feat": x,
            "seeg_mask": seeg_mask,
            "ieeg_feat": None,
            "ieeg_mask": None,
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if self.prompt_embeddings is not None:
            out["text_feat"] = torch.stack(text_feats, dim=0)
        if self.return_meta:
            out["meta"] = meta
        return out


class DistillHybridCollator:
    def __init__(
        self,
        img_h: int = 2048,
        img_w: int = 5248,
        text_emb_root: Optional[str] = None,
        missing_policy: str = "dummy",
        return_meta: bool = True,
    ):
        if missing_policy not in ("dummy", "skip", "error"):
            raise ValueError("missing_policy must be one of dummy/skip/error")
        self.missing_policy = missing_policy
        self.return_meta = return_meta

        self.img_tf = _build_img_tf(img_h, img_w)
        self.prompt_embeddings = load_prompt_embeddings(text_emb_root)

        self._feat_collate = DistillFeatureCollator(missing_policy=missing_policy, return_meta=False)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        imgs: List[torch.Tensor] = []
        text_feats: List[torch.Tensor] = []
        labels: List[int] = []
        meta = {"s_img_path": [], "t_seeg_path": [], "t_ieeg_path": [], "patient_id": [], "stem": []}

        feat_batch: List[Dict[str, Any]] = []

        for b in batch:
            sp = b["s_img_path"]
            im = Image.open(sp).convert("RGB")
            imgs.append(self.img_tf(im))
            if self.prompt_embeddings is not None:
                text_feats.append(require_prompt_embedding(self.prompt_embeddings, b.get("patient_id")))

            labels.append(int(b["label"]))

            feat_batch.append(
                {
                    "seeg_path": b["t_seeg_path"],
                    "ieeg_path": b.get("t_ieeg_path", None),
                    "label": int(b["label"]),
                    "patient_id": b.get("patient_id"),
                    "stem": b.get("stem"),
                }
            )

            if self.return_meta:
                meta["s_img_path"].append(sp)
                meta["t_seeg_path"].append(b["t_seeg_path"])
                meta["t_ieeg_path"].append(b.get("t_ieeg_path", None))
                meta["patient_id"].append(b.get("patient_id"))
                meta["stem"].append(b.get("stem"))

        s_img = torch.stack(imgs, dim=0)

        t_pack = self._feat_collate(feat_batch)
        if t_pack == {}:
            return {}

        out = {
            "s_img": s_img,
            "labels": torch.tensor(labels, dtype=torch.long),
            "t_seeg_feat": t_pack["seeg_feat"],
            "t_seeg_mask": t_pack["seeg_mask"],
            "t_ieeg_feat": t_pack["ieeg_feat"],
            "t_ieeg_mask": t_pack["ieeg_mask"],
        }
        if self.prompt_embeddings is not None:
            out["s_text_feat"] = torch.stack(text_feats, dim=0)
        if self.return_meta:
            out["meta"] = meta
        return out


class BalancedBinaryBatchSampler(Sampler[List[int]]):
    def __init__(self, dataset, k_per_class: int, steps_per_epoch: int, seed: int = 42):
        self.dataset = dataset
        self.k = int(k_per_class)
        self.steps = int(steps_per_epoch)
        self.seed = int(seed)
        self.epoch = 0
        if self.k <= 0:
            raise ValueError("k_per_class must be >= 1")
        if self.steps <= 0:
            raise ValueError("steps_per_epoch must be >= 1")
        self.pos_indices, self.neg_indices = self._split_pos_neg()
        if len(self.pos_indices) == 0 or len(self.neg_indices) == 0:
            raise ValueError(
                f"Need both pos and neg samples. pos={len(self.pos_indices)} neg={len(self.neg_indices)}"
            )

    def _split_pos_neg(self) -> Tuple[List[int], List[int]]:
        pos, neg = ([], [])
        for i, s in enumerate(self.dataset.samples):
            (pos if int(s["label"]) == 1 else neg).append(i)
        return (pos, neg)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + 1000 * self.epoch)
        pos = self.pos_indices[:]
        neg = self.neg_indices[:]
        rng.shuffle(pos)
        rng.shuffle(neg)
        p_ptr = 0
        n_ptr = 0
        for _ in range(self.steps):
            if p_ptr + self.k > len(pos):
                rng.shuffle(pos)
                p_ptr = 0
            if n_ptr + self.k > len(neg):
                rng.shuffle(neg)
                n_ptr = 0
            batch = pos[p_ptr : p_ptr + self.k] + neg[n_ptr : n_ptr + self.k]
            p_ptr += self.k
            n_ptr += self.k
            rng.shuffle(batch)
            yield batch


def make_train_loader(
    feat_root: str,
    splits_json: str,
    split_name: str,
    pairing: PairingConfig,
    batch_seeg: int,
    steps_per_epoch: Optional[int] = None,
    seed: int = 42,
    folders: DataFolders = DataFolders(),
    num_workers: int = 8,
    pin_memory: bool = True,
    missing_policy: str = "dummy",
    return_meta: bool = True,
) -> DataLoader:
    if batch_seeg % 2 != 0:
        raise ValueError("For balanced training batches, batch_seeg must be even (pos=neg).")
    k_per_class = batch_seeg // 2
    patients = load_split_patients(splits_json, split_name)
    seeg_samples, _seeg_map, ieeg_map, ieeg_pool = build_feature_index(
        feat_root, folders=folders, patients=patients
    )
    ds = DistillFeatureDataset(seeg_samples, ieeg_map, ieeg_pool, pairing=pairing)
    if steps_per_epoch is None:
        steps_per_epoch = max(len(ds) // (2 * k_per_class), 1)
    sampler = BalancedBinaryBatchSampler(
        ds, k_per_class=k_per_class, steps_per_epoch=steps_per_epoch, seed=seed
    )
    collate = DistillFeatureCollator(missing_policy=missing_policy, return_meta=return_meta)
    return DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def make_eval_loader(
    feat_root: str,
    splits_json: str,
    split_name: str,
    pairing: PairingConfig,
    eval_bs: int,
    eval_mode: str = "realistic",
    n_per_class: Optional[int] = None,
    seed: int = 42,
    folders: DataFolders = DataFolders(),
    num_workers: int = 4,
    pin_memory: bool = True,
    missing_policy: str = "dummy",
    return_meta: bool = True,
) -> DataLoader:
    patients = load_split_patients(splits_json, split_name)
    seeg_samples, _seeg_map, ieeg_map, ieeg_pool = build_feature_index(
        feat_root, folders=folders, patients=patients
    )
    eval_samples = build_eval_sample_list(
        seeg_samples, eval_mode=eval_mode, n_per_class=n_per_class, seed=seed
    )
    ds = DistillFeatureDataset(eval_samples, ieeg_map, ieeg_pool, pairing=pairing)
    collate = DistillFeatureCollator(missing_policy=missing_policy, return_meta=return_meta)
    return DataLoader(
        ds,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def make_student_train_loader(
    img_root: str,
    splits_json: str,
    split_name: str,
    batch_seeg: int,
    steps_per_epoch: Optional[int] = None,
    seed: int = 42,
    folders: DataFolders = DataFolders(),
    num_workers: int = 8,
    pin_memory: bool = True,
    img_h: int = 2048,
    img_w: int = 5248,
    text_emb_root: Optional[str] = None,
    return_meta: bool = True,
) -> DataLoader:
    if batch_seeg % 2 != 0:
        raise ValueError("For balanced training batches, batch_seeg must be even (pos=neg).")
    k_per_class = batch_seeg // 2

    patients = load_split_patients(splits_json, split_name)
    img_samples, _img_map = build_image_index(img_root, folders=folders, patients=patients)
    ds = StudentImageDataset(img_samples)

    if steps_per_epoch is None:
        steps_per_epoch = max(len(ds) // (2 * k_per_class), 1)

    sampler = BalancedBinaryBatchSampler(
        ds, k_per_class=k_per_class, steps_per_epoch=steps_per_epoch, seed=seed
    )
    collate = StudentImageCollator(
        img_h=img_h,
        img_w=img_w,
        text_emb_root=text_emb_root,
        return_meta=return_meta,
    )

    return DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


def make_student_eval_loader(
    img_root: str,
    splits_json: str,
    split_name: str,
    eval_bs: int,
    eval_mode: str = "realistic",
    n_per_class: Optional[int] = None,
    seed: int = 42,
    folders: DataFolders = DataFolders(),
    num_workers: int = 4,
    pin_memory: bool = True,
    img_h: int = 2048,
    img_w: int = 5248,
    text_emb_root: Optional[str] = None,
    return_meta: bool = True,
) -> DataLoader:
    patients = load_split_patients(splits_json, split_name)
    img_samples, _img_map = build_image_index(img_root, folders=folders, patients=patients)

    eval_samples = build_eval_sample_list(
        img_samples, eval_mode=eval_mode, n_per_class=n_per_class, seed=seed
    )
    ds = StudentImageDataset(eval_samples)
    collate = StudentImageCollator(
        img_h=img_h,
        img_w=img_w,
        text_emb_root=text_emb_root,
        return_meta=return_meta,
    )

    return DataLoader(
        ds,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


def make_distill_train_loader(
    img_root: str,
    feat_root: str,
    splits_json: str,
    split_name: str,
    pairing: PairingConfig,
    batch_seeg: int,
    steps_per_epoch: Optional[int] = None,
    seed: int = 42,
    folders: DataFolders = DataFolders(),
    num_workers: int = 8,
    pin_memory: bool = True,
    img_h: int = 2048,
    img_w: int = 5248,
    text_emb_root: Optional[str] = None,
    missing_policy: str = "dummy",
    return_meta: bool = True,
) -> DataLoader:
    if batch_seeg % 2 != 0:
        raise ValueError("For balanced training batches, batch_seeg must be even (pos=neg).")
    k_per_class = batch_seeg // 2

    patients = load_split_patients(splits_json, split_name)

    img_samples, _img_map = build_image_index(img_root, folders=folders, patients=patients)
    _seeg_samples, seeg_pt_map, ieeg_map, ieeg_pool = build_feature_index(
        feat_root, folders=folders, patients=patients
    )

    ds = DistillHybridDataset(
        seeg_img_samples=img_samples,
        seeg_pt_map=seeg_pt_map,
        ieeg_map=ieeg_map,
        ieeg_pool=ieeg_pool,
        pairing=pairing,
        require_teacher_seeg=True,
    )

    if steps_per_epoch is None:
        steps_per_epoch = max(len(ds) // (2 * k_per_class), 1)

    sampler = BalancedBinaryBatchSampler(
        ds, k_per_class=k_per_class, steps_per_epoch=steps_per_epoch, seed=seed
    )
    collate = DistillHybridCollator(
        img_h=img_h,
        img_w=img_w,
        text_emb_root=text_emb_root,
        missing_policy=missing_policy,
        return_meta=return_meta,
    )

    return DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


def make_distill_eval_loader(
    img_root: str,
    feat_root: str,
    splits_json: str,
    split_name: str,
    pairing: PairingConfig,
    eval_bs: int,
    eval_mode: str = "realistic",
    n_per_class: Optional[int] = None,
    seed: int = 42,
    folders: DataFolders = DataFolders(),
    num_workers: int = 4,
    pin_memory: bool = True,
    img_h: int = 2048,
    img_w: int = 5248,
    text_emb_root: Optional[str] = None,
    missing_policy: str = "dummy",
    return_meta: bool = True,
) -> DataLoader:
    patients = load_split_patients(splits_json, split_name)

    img_samples, _img_map = build_image_index(img_root, folders=folders, patients=patients)
    _seeg_samples, seeg_pt_map, ieeg_map, ieeg_pool = build_feature_index(
        feat_root, folders=folders, patients=patients
    )

    eval_samples = build_eval_sample_list(
        img_samples, eval_mode=eval_mode, n_per_class=n_per_class, seed=seed
    )

    ds = DistillHybridDataset(
        seeg_img_samples=eval_samples,
        seeg_pt_map=seeg_pt_map,
        ieeg_map=ieeg_map,
        ieeg_pool=ieeg_pool,
        pairing=pairing,
        require_teacher_seeg=True,
    )

    collate = DistillHybridCollator(
        img_h=img_h,
        img_w=img_w,
        text_emb_root=text_emb_root,
        missing_policy=missing_policy,
        return_meta=return_meta,
    )

    return DataLoader(
        ds,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
