from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Literal


@dataclass
class SequenceConfig:
    loci: List[str] = field(default_factory=lambda: ["A", "B", "C", "DRB1", "DQB1", "DPB1"])
    max_len: int = 365
    vocab_size: int = 22
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1


@dataclass
class AlleleConfig:
    n_alleles: int = 5000
    d_embed: int = 32


@dataclass
class ClinicalConfig:
    n_features: int = 12
    hidden: List[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.1


@dataclass
class FusionConfig:
    hidden: List[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.2


@dataclass
class SurvivalConfig:
    head_type: Literal["cox", "deephit"] = "cox"
    n_time_bins: int = 20
    t_max_years: float = 15.0
    deephit_rank_alpha: float = 0.5


@dataclass
class TrainConfig:
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    n_epochs: int = 50
    device: str = "cuda"
    seed: int = 42
    grad_clip: float = 1.0


@dataclass
class Config:
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    allele: AlleleConfig = field(default_factory=AlleleConfig)
    clinical: ClinicalConfig = field(default_factory=ClinicalConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    survival: SurvivalConfig = field(default_factory=SurvivalConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
