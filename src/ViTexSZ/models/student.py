from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def _to_key_padding_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask != 0
    return ~valid_mask


def _to_binary_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 2 and logits.size(1) == 2:
        return logits[:, 1] - logits[:, 0]
    if logits.ndim == 2 and logits.size(1) == 1:
        return logits[:, 0]
    return logits.view(-1)


class DistillableEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, x_valid_mask: Optional[torch.Tensor], return_attn: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        xn = self.ln1(x)
        key_padding_mask = None
        if x_valid_mask is not None:
            key_padding_mask = _to_key_padding_mask(x_valid_mask)
        out, attn = self.self_attn(
            query=xn,
            key=xn,
            value=xn,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn,
            average_attn_weights=False,
        )
        x = x + self.drop1(out)
        x = x + self.ffn(x)
        return (x, attn if return_attn else None)


class DistillableTransformerEncoder(nn.Module):
    def __init__(self, num_layers: int, d_model: int, nhead: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DistillableEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, x: torch.Tensor, x_valid_mask: Optional[torch.Tensor], return_last_attn: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_last = None
        for i, layer in enumerate(self.layers):
            is_last = i == len(self.layers) - 1
            x, attn = layer(x, x_valid_mask=x_valid_mask, return_attn=return_last_attn and is_last)
            if is_last:
                attn_last = attn
        return (x, attn_last)


@dataclass
class StudentConfig:
    img_channels: int = 3
    patch: int = 16
    merge: int = 2
    img_h: int = 2048
    img_w: int = 5240
    d_model: int = 256
    depth: int = 6
    heads: int = 8
    dropout: float = 0.1
    num_tokens: Optional[int] = None
    num_classes: int = 2
    mode: str = "cls"
    attn_return: str = "cls"
    init_std: float = 0.02

    def compute_num_tokens(self) -> int:
        if self.img_h % self.patch != 0 or self.img_w % self.patch != 0:
            raise ValueError(
                f"img_h/img_w must be divisible by patch. got img=({self.img_h},{self.img_w}), patch={self.patch}"
            )
        Hp = self.img_h // self.patch
        Wp = self.img_w // self.patch
        if Hp % self.merge != 0 or Wp % self.merge != 0:
            raise ValueError(f"patch-grid (Hp,Wp)=({Hp},{Wp}) must be divisible by merge={self.merge}.")
        return Hp // self.merge * (Wp // self.merge)

    def __post_init__(self):
        if self.num_tokens == -1:
            self.num_tokens = None
        computed = self.compute_num_tokens()
        if self.num_tokens is None:
            self.num_tokens = computed
        elif int(self.num_tokens) != int(computed):
            raise ValueError(
                f"num_tokens mismatch: cfg.num_tokens={self.num_tokens} but computed={computed} from patch={self.patch}, merge={self.merge}, img=({self.img_h},{self.img_w})."
            )


class StudentModel(nn.Module):
    def __init__(self, cfg: StudentConfig):
        super().__init__()
        assert cfg.mode in ("cls", "patch")
        assert cfg.attn_return in ("none", "cls", "full")
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(
            cfg.img_channels, cfg.d_model, kernel_size=cfg.patch, stride=cfg.patch, bias=True
        )
        if cfg.merge == 1:
            self.merge_proj = None
        else:
            self.merge_proj = nn.Linear(cfg.d_model * (cfg.merge * cfg.merge), cfg.d_model)
        if cfg.mode == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            nn.init.trunc_normal_(self.cls_token, std=cfg.init_std)
        else:
            self.cls_token = None
        L = int(cfg.num_tokens) + (1 if cfg.mode == "cls" else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, L, cfg.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=cfg.init_std)
        self.pos_drop = nn.Dropout(cfg.dropout)
        self.encoder = DistillableTransformerEncoder(
            num_layers=cfg.depth, d_model=cfg.d_model, nhead=cfg.heads, dropout=cfg.dropout
        )
        self.head = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.num_classes))

    def _merge_kxk(self, x: torch.Tensor) -> torch.Tensor:
        B, D, Hp, Wp = x.shape
        k = int(self.cfg.merge)
        if k == 1:
            return x.permute(0, 2, 3, 1).contiguous().view(B, Hp * Wp, D)
        if Hp % k != 0 or Wp % k != 0:
            raise ValueError(f"(Hp,Wp)=({Hp},{Wp}) must be divisible by merge={k}")
        if self.merge_proj is None:
            raise RuntimeError("merge_proj is None but merge!=1")
        x = x.view(B, D, Hp // k, k, Wp // k, k).permute(0, 2, 4, 3, 5, 1).contiguous()
        x = x.view(B, Hp // k, Wp // k, k * k * D)
        x = self.merge_proj(x)
        x = x.view(B, Hp // k * (Wp // k), D)
        return x

    def forward_pack(
        self,
        seeg_feat: torch.Tensor,
        seeg_mask: Optional[torch.Tensor] = None,
        ieeg_feat: Optional[torch.Tensor] = None,
        ieeg_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x_img = seeg_feat
        x = self.patch_embed(x_img)
        tokens = self._merge_kxk(x)
        if tokens.size(1) != int(self.cfg.num_tokens):
            raise ValueError(
                f"num_tokens mismatch: got {tokens.size(1)} but cfg.num_tokens={self.cfg.num_tokens} (patch={self.cfg.patch}, merge={self.cfg.merge})"
            )
        if self.cfg.mode == "cls":
            cls = self.cls_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)
        want_attn = self.cfg.attn_return != "none"
        z, attn_last = self.encoder(tokens, x_valid_mask=None, return_last_attn=want_attn)
        if self.cfg.mode == "cls":
            feat = z[:, 0, :]
            logits = self.head(feat)
            attn = None
            if attn_last is not None:
                if self.cfg.attn_return == "full":
                    attn = attn_last
                else:
                    attn = attn_last[:, :, :1, :]
        else:
            feat_tokens = z
            feat_mean = feat_tokens.mean(dim=1)
            logits = self.head(feat_mean)
            attn = None
            if attn_last is not None:
                if self.cfg.attn_return != "full":
                    attn = None
                else:
                    attn = attn_last
            feat = feat_tokens
        return {"logits": logits, "feat": feat, "attn": attn}

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        return self.forward_pack(x_img)["logits"]
