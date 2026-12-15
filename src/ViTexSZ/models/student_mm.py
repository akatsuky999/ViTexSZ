from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from ViTexSZ.models.student import DistillableTransformerEncoder, StudentConfig


@dataclass
class StudentMMConfig(StudentConfig):
    text_dim: int = 1024
    film_hidden: int = 512

    def __post_init__(self):
        self.mode = "patch"
        super().__post_init__()


class StudentMMModel(nn.Module):
    def __init__(self, cfg: StudentMMConfig):
        super().__init__()
        if cfg.mode != "patch":
            raise ValueError("StudentMMModel only supports patch mode; CLS is intentionally disabled.")
        if cfg.text_dim <= 0:
            raise ValueError(f"text_dim must be positive, got {cfg.text_dim}")
        if cfg.film_hidden <= 0:
            raise ValueError(f"film_hidden must be positive, got {cfg.film_hidden}")

        self.cfg = cfg

        self.patch_embed = nn.Conv2d(
            cfg.img_channels,
            cfg.d_model,
            kernel_size=cfg.patch,
            stride=cfg.patch,
            bias=True,
        )
        self.merge_proj = (
            None
            if cfg.merge == 1
            else nn.Linear(
                cfg.d_model * (cfg.merge * cfg.merge),
                cfg.d_model,
            )
        )

        self.text_norm = nn.LayerNorm(cfg.text_dim)
        self.film = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.film_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.film_hidden, cfg.d_model * 2),
        )
        final_film = self.film[-1]
        if isinstance(final_film, nn.Linear):
            nn.init.zeros_(final_film.weight)
            nn.init.zeros_(final_film.bias)

        self.pos_embed = nn.Parameter(torch.zeros(1, int(cfg.num_tokens), cfg.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=cfg.init_std)
        self.pos_drop = nn.Dropout(cfg.dropout)

        self.encoder = DistillableTransformerEncoder(
            num_layers=cfg.depth,
            d_model=cfg.d_model,
            nhead=cfg.heads,
            dropout=cfg.dropout,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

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
        x = x.view(B, Hp // k, Wp // k, (k * k) * D)
        x = self.merge_proj(x)
        x = x.view(B, (Hp // k) * (Wp // k), D)
        return x

    def _apply_film(self, tokens: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        if text_feat is None:
            raise ValueError("StudentMMModel requires text_feat [B,text_dim].")
        if text_feat.ndim != 2:
            raise ValueError(f"text_feat must be 2D [B,text_dim], got {tuple(text_feat.shape)}")
        if text_feat.size(0) != tokens.size(0):
            raise ValueError(f"Batch size mismatch: image B={tokens.size(0)} text B={text_feat.size(0)}")
        if text_feat.size(1) != int(self.cfg.text_dim):
            raise ValueError(f"text_dim mismatch: got {text_feat.size(1)} expected {self.cfg.text_dim}")

        text_feat = text_feat.to(dtype=tokens.dtype)
        gamma_beta = self.film(self.text_norm(text_feat))
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return tokens * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

    def forward_pack(
        self,
        seeg_feat: torch.Tensor,
        seeg_mask: Optional[torch.Tensor] = None,
        ieeg_feat: Optional[torch.Tensor] = None,
        ieeg_mask: Optional[torch.Tensor] = None,
        text_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x_img = seeg_feat

        x = self.patch_embed(x_img)
        tokens = self._merge_kxk(x)
        if tokens.size(1) != int(self.cfg.num_tokens):
            raise ValueError(
                f"num_tokens mismatch: got {tokens.size(1)} but cfg.num_tokens={self.cfg.num_tokens} "
                f"(patch={self.cfg.patch}, merge={self.cfg.merge})"
            )

        tokens = self._apply_film(tokens, text_feat)
        tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        want_attn = self.cfg.attn_return == "full"
        z, attn_last = self.encoder(tokens, x_valid_mask=None, return_last_attn=want_attn)

        feat_tokens = z
        feat_mean = feat_tokens.mean(dim=1)
        logits = self.head(feat_mean)

        return {
            "logits": logits,
            "feat": feat_tokens,
            "attn": attn_last if want_attn else None,
        }

    def forward(self, x_img: torch.Tensor, text_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward_pack(x_img, text_feat=text_feat)["logits"]
