from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_bool_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return mask
    return mask != 0


def _to_key_padding_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    valid_mask = _ensure_bool_mask(valid_mask)
    return ~valid_mask


def _to_binary_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 2 and logits.size(1) == 2:
        return logits[:, 1] - logits[:, 0]
    if logits.ndim == 2 and logits.size(1) == 1:
        return logits[:, 0]
    return logits.view(-1)


class CrossAttnResampler(nn.Module):
    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        if nhead <= 0 or d_model % nhead != 0:
            raise ValueError("d_model must be divisible by a positive nhead")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.psi_q = nn.Linear(d_model, d_model)
        self.psi_k = nn.Linear(d_model, d_model)
        self.psi_v = nn.Linear(d_model, d_model)
        self.omega_a = nn.Linear(2 * d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), x.size(1), self.nhead, self.head_dim).transpose(1, 2)

    def _align(
        self,
        queries: torch.Tensor,
        tokens: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch, heads, count, width = queries.shape
        if tokens is None or tokens.size(1) == 0:
            return queries.new_zeros((batch, count, heads * width))

        mask = None
        present = None
        if valid_mask is not None:
            valid = _ensure_bool_mask(valid_mask)
            present = valid.any(dim=1, keepdim=True)
            mask = (valid | ~present)[:, None, None, :]

        aligned = F.scaled_dot_product_attention(
            queries,
            self._split_heads(self.psi_k(tokens)),
            self._split_heads(self.psi_v(tokens)),
            attn_mask=mask,
            scale=1.0,
        )
        aligned = aligned.transpose(1, 2).reshape(batch, count, heads * width)
        if present is not None:
            aligned = aligned.masked_fill(~present.unsqueeze(-1), 0.0)
        return aligned

    def forward(
        self,
        q: torch.Tensor,
        seeg: torch.Tensor,
        seeg_mask: torch.Tensor,
        ieeg: Optional[torch.Tensor] = None,
        ieeg_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        queries = self._split_heads(self.psi_q(q))
        scalp = self._align(queries, seeg, seeg_mask)
        intracranial = self._align(queries, ieeg, ieeg_mask)
        return self.omega_a(torch.cat((scalp, intracranial), dim=-1)) + q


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
        self, x: torch.Tensor, x_valid_mask: Optional[torch.Tensor] = None, return_attn: bool = False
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
        self, x: torch.Tensor, x_valid_mask: Optional[torch.Tensor], return_last_attn: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_last = None
        for i, layer in enumerate(self.layers):
            is_last = i == len(self.layers) - 1
            x, attn = layer(x, x_valid_mask=x_valid_mask, return_attn=return_last_attn and is_last)
            if is_last:
                attn_last = attn
        return (x, attn_last)


@dataclass
class TeacherConfig:
    vlm_dim: int = 2560
    d_model: int = 256
    num_queries: int = 10496
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    num_classes: int = 2
    mode: str = "cls"
    label_smoothing: float = 0.0
    init_std: float = 0.02
    attn_return: str = "none"


class TeacherModel(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        assert cfg.mode in ("cls", "patch")
        assert cfg.attn_return in ("none", "cls", "full")
        self.cfg = cfg
        self.pe_s = nn.Parameter(torch.zeros(1, 1, cfg.vlm_dim))
        self.pe_i = nn.Parameter(torch.zeros(1, 1, cfg.vlm_dim))
        nn.init.trunc_normal_(self.pe_s, std=cfg.init_std)
        nn.init.trunc_normal_(self.pe_i, std=cfg.init_std)
        self.input_proj = nn.Linear(cfg.vlm_dim, cfg.d_model)
        self.q = nn.Parameter(torch.zeros(1, cfg.num_queries, cfg.d_model))
        nn.init.trunc_normal_(self.q, std=cfg.init_std)
        if cfg.mode == "cls":
            self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            nn.init.trunc_normal_(self.cls, std=cfg.init_std)
        else:
            self.cls = None
        self.resampler = CrossAttnResampler(d_model=cfg.d_model, nhead=cfg.num_heads)
        self.encoder = DistillableTransformerEncoder(
            num_layers=cfg.num_layers, d_model=cfg.d_model, nhead=cfg.num_heads, dropout=cfg.dropout
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.num_classes)
        )

    def forward_pack(
        self,
        seeg_feat: torch.Tensor,
        seeg_mask: torch.Tensor,
        ieeg_feat: Optional[torch.Tensor] = None,
        ieeg_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = seeg_feat.size(0)
        xs = self.input_proj(seeg_feat + self.pe_s)
        xi = self.input_proj(ieeg_feat + self.pe_i) if ieeg_feat is not None else None
        q = self.q.expand(B, -1, -1)
        if self.cfg.mode == "cls":
            cls = self.cls.expand(B, -1, -1)
            q = torch.cat([cls, q], dim=1)
        z0 = self.resampler(q, xs, seeg_mask, xi, ieeg_mask)
        want_attn = self.cfg.attn_return != "none"
        z, attn_last = self.encoder(z0, x_valid_mask=None, return_last_attn=want_attn)
        if self.cfg.mode == "cls":
            feat = z[:, 0, :]
            logits = self.classifier(feat)
            attn = attn_last[:, :, :1, :] if attn_last is not None else None
        else:
            feat_tokens = z
            feat = feat_tokens.mean(dim=1)
            logits = self.classifier(feat)
            attn = attn_last
        pack: Dict[str, torch.Tensor] = {
            "logits": logits,
            "feat": z if self.cfg.mode == "patch" else feat,
            "attn": attn,
        }
        return pack

    def forward(
        self,
        seeg_feat: torch.Tensor,
        seeg_mask: torch.Tensor,
        ieeg_feat: Optional[torch.Tensor] = None,
        ieeg_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_pack: bool = False,
    ):
        pack = self.forward_pack(seeg_feat, seeg_mask, ieeg_feat, ieeg_mask)
        logits = pack["logits"]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits, labels.long(), label_smoothing=float(self.cfg.label_smoothing)
            )
        if return_pack:
            return {"loss": loss, **pack}
        return (loss, logits)
