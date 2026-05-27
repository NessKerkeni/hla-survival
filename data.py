from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List
import numpy as np
import torch
from torch.utils.data import Dataset


AA_VOCAB = "ACDEFGHIKLMNPQRSTVWY"
PAD_IDX = 0
CLS_IDX = 1
AA_TO_IDX: Dict[str, int] = {aa: i + 2 for i, aa in enumerate(AA_VOCAB)}

LOCI: Tuple[str, ...] = ("A", "B", "C", "DRB1", "DQB1", "DPB1")


def encode_sequence(seq: str, max_len: int) -> np.ndarray:
    arr = np.full(max_len, PAD_IDX, dtype=np.int64)
    arr[0] = CLS_IDX
    for i, aa in enumerate(seq[: max_len - 1]):
        arr[i + 1] = AA_TO_IDX.get(aa.upper(), PAD_IDX)
    return arr


@dataclass
class TransplantRecord:
    donor_sequences: Dict[str, Tuple[str, str]]
    recipient_sequences: Dict[str, Tuple[str, str]]
    donor_alleles: Dict[str, Tuple[int, int]]
    recipient_alleles: Dict[str, Tuple[int, int]]
    clinical: np.ndarray
    time: float
    event: int


class HLATransplantDataset(Dataset):
    def __init__(
        self,
        records: List[TransplantRecord],
        seq_max_len: int = 365,
        loci: Tuple[str, ...] = LOCI,
    ):
        self.records = records
        self.seq_max_len = seq_max_len
        self.loci = loci

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.records[idx]
        d_seqs, r_seqs = [], []
        d_alleles, r_alleles = [], []
        for loc in self.loci:
            for a in (0, 1):
                d_seqs.append(encode_sequence(r.donor_sequences[loc][a], self.seq_max_len))
                r_seqs.append(encode_sequence(r.recipient_sequences[loc][a], self.seq_max_len))
                d_alleles.append(r.donor_alleles[loc][a])
                r_alleles.append(r.recipient_alleles[loc][a])

        return {
            "donor_seq": torch.from_numpy(np.stack(d_seqs)),
            "recipient_seq": torch.from_numpy(np.stack(r_seqs)),
            "donor_alleles": torch.tensor(d_alleles, dtype=torch.long),
            "recipient_alleles": torch.tensor(r_alleles, dtype=torch.long),
            "clinical": torch.from_numpy(r.clinical).float(),
            "time": torch.tensor(r.time, dtype=torch.float32),
            "event": torch.tensor(r.event, dtype=torch.float32),
        }


def _random_sequence(rng: np.random.Generator, length: int) -> str:
    return "".join(rng.choice(list(AA_VOCAB), size=length))


def make_synthetic_records(
    n: int,
    n_clinical: int = 12,
    seq_len: int = 365,
    allele_pool_size: int = 200,
    censoring_rate: float = 0.4,
    t_horizon: float = 15.0,
    seed: int = 0,
) -> List[TransplantRecord]:
    rng = np.random.default_rng(seed)
    pool_seqs = {
        loc: [_random_sequence(rng, seq_len) for _ in range(allele_pool_size)]
        for loc in LOCI
    }
    beta_clinical = rng.normal(0, 0.3, size=n_clinical)
    records: List[TransplantRecord] = []

    for _ in range(n):
        d_seqs, r_seqs, d_alleles, r_alleles = {}, {}, {}, {}
        mismatch_total = 0
        for loc in LOCI:
            d_a, d_b = rng.integers(1, allele_pool_size, size=2)
            r_a, r_b = rng.integers(1, allele_pool_size, size=2)
            d_alleles[loc] = (int(d_a), int(d_b))
            r_alleles[loc] = (int(r_a), int(r_b))
            d_seqs[loc] = (pool_seqs[loc][d_a], pool_seqs[loc][d_b])
            r_seqs[loc] = (pool_seqs[loc][r_a], pool_seqs[loc][r_b])
            mismatch_total += int(d_a not in (r_a, r_b)) + int(d_b not in (r_a, r_b))

        clinical = rng.normal(0, 1, size=n_clinical).astype(np.float32)
        log_hazard = float(beta_clinical @ clinical) + 0.15 * mismatch_total
        scale = 1.0 / (0.1 * np.exp(log_hazard))
        t_event = rng.exponential(scale=scale)
        t_censor = rng.exponential(scale=8.0)
        time = float(min(t_event, t_censor, t_horizon))
        event = int(t_event <= min(t_censor, t_horizon))
        if rng.random() < censoring_rate and event == 1:
            event = 0

        records.append(TransplantRecord(
            donor_sequences=d_seqs,
            recipient_sequences=r_seqs,
            donor_alleles=d_alleles,
            recipient_alleles=r_alleles,
            clinical=clinical,
            time=time,
            event=event,
        ))
    return records
