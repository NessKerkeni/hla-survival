from __future__ import annotations
from typing import Dict, List
import torch
import torch.nn as nn

from .config import Config


class SequenceEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int,
                 max_len: int, dropout: float):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.register_buffer("pos_ids", torch.arange(max_len).unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        key_padding_mask = (x == 0)
        h = self.token_emb(x) + self.pos_emb(self.pos_ids[:, :L])
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        return h[:, 0]


class AlleleEncoder(nn.Module):
    def __init__(self, n_alleles: int, d_embed: int):
        super().__init__()
        self.emb = nn.Embedding(n_alleles, d_embed, padding_idx=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)


class ClinicalEncoder(nn.Module):
    def __init__(self, n_features: int, hidden: List[int], dropout: float = 0.1):
        super().__init__()
        layers: List[nn.Module] = []
        prev = n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def mismatch_features(donor_emb: torch.Tensor, recip_emb: torch.Tensor) -> torch.Tensor:
    # donor_emb, recip_emb: (B, A, D) -> (B, 3*D + 2)
    dists = torch.cdist(donor_emb, recip_emb)
    closest = dists.min(dim=2).values
    far_mean = closest.mean(dim=1, keepdim=True)
    far_max = closest.max(dim=1, keepdim=True).values
    pooled_donor = donor_emb.mean(dim=1)
    pooled_recip = recip_emb.mean(dim=1)
    diff = (pooled_donor - pooled_recip).abs()
    return torch.cat([pooled_donor, pooled_recip, diff, far_mean, far_max], dim=-1)


class HLASurvivalModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.seq_encoder = SequenceEncoder(
            vocab_size=cfg.sequence.vocab_size,
            d_model=cfg.sequence.d_model,
            n_heads=cfg.sequence.n_heads,
            n_layers=cfg.sequence.n_layers,
            max_len=cfg.sequence.max_len,
            dropout=cfg.sequence.dropout,
        )
        self.allele_encoder = AlleleEncoder(
            n_alleles=cfg.allele.n_alleles,
            d_embed=cfg.allele.d_embed,
        )
        self.clinical_encoder = ClinicalEncoder(
            n_features=cfg.clinical.n_features,
            hidden=cfg.clinical.hidden,
            dropout=cfg.clinical.dropout,
        )

        seq_feat_dim = 3 * cfg.sequence.d_model + 2
        allele_feat_dim = 3 * cfg.allele.d_embed + 2
        fusion_in = seq_feat_dim + allele_feat_dim + self.clinical_encoder.out_dim

        layers: List[nn.Module] = []
        prev = fusion_in
        for h in cfg.fusion.hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(cfg.fusion.dropout)]
            prev = h
        self.fusion = nn.Sequential(*layers)
        self.repr_dim = prev

        if cfg.survival.head_type == "cox":
            self.head = nn.Linear(prev, 1)
        elif cfg.survival.head_type == "deephit":
            self.head = nn.Linear(prev, cfg.survival.n_time_bins)
        else:
            raise ValueError(f"Unknown head_type: {cfg.survival.head_type}")

    def _encode_seq_alleles(self, seq_batch: torch.Tensor) -> torch.Tensor:
        B, A, L = seq_batch.shape
        flat = seq_batch.reshape(B * A, L)
        emb = self.seq_encoder(flat)
        return emb.reshape(B, A, -1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        donor_seq = self._encode_seq_alleles(batch["donor_seq"])
        recip_seq = self._encode_seq_alleles(batch["recipient_seq"])
        seq_feats = mismatch_features(donor_seq, recip_seq)

        donor_all = self.allele_encoder(batch["donor_alleles"])
        recip_all = self.allele_encoder(batch["recipient_alleles"])
        allele_feats = mismatch_features(donor_all, recip_all)

        clin_feats = self.clinical_encoder(batch["clinical"])

        z = torch.cat([seq_feats, allele_feats, clin_feats], dim=-1)
        z = self.fusion(z)
        return self.head(z)
