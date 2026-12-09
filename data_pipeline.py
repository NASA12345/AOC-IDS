"""Data loading and leakage-safe scaling for AOC-IDS and UEFT-IDS.

The released AOC-IDS code fits a separate MinMaxScaler on the test file. Here the scaler is fitted once:
  train   on the training file, applied to test (default)
  seed    on the labelled seed only (values clipped)
  legacy  the original behaviour, only to reproduce the released code
Optional `--input_tf log1p` applies log(1 + x) to every raw feature before scaling (element-wise, no
statistics). Paper hyper-parameters are the per-dataset defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

# AOC-IDS paper settings (Sec. IV-A-3)
PAPER_DEFAULTS = {
    "nsl": dict(epochs=4, epoch_1=1, flip_percent=0.20, sample_interval=2000),
    "unsw": dict(epochs=300, epoch_1=3, flip_percent=0.05, sample_interval=2784),
}

DATASETS = {
    "nsl": dict(
        train="NSL_pre_data/PKDDTrain+.csv",
        test="NSL_pre_data/PKDDTest+.csv",
        drop=["labels5", "labels2"],
        family="labels5",
    ),
    "unsw": dict(
        train="UNSW_pre_data/UNSWTrain.csv",
        test="UNSW_pre_data/UNSWTest.csv",
        drop=["label"],
        family=None,  # the provided UNSW CSVs carry no attack_cat column
    ),
}


@dataclass
class RawData:
    x_train: np.ndarray            # float64, un-normalised
    y_train: np.ndarray            # int64, 0 normal / 1 attack
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    family_test: Optional[np.ndarray]  # NSL: DoS/Probe/R2L/U2R/normal
    family_train: Optional[np.ndarray] = None  # NSL only; used by --shift family to pick rows, never as a feature


def _labels(df: pd.DataFrame, dataset: str) -> np.ndarray:
    if dataset == "nsl":
        return (df["labels2"] != "normal").to_numpy().astype(np.int64)
    return df["label"].to_numpy().astype(np.int64)


def load_raw(dataset: str, root: Path) -> RawData:
    if dataset not in DATASETS:
        raise ValueError("--dataset must be 'nsl' or 'unsw'")
    spec = DATASETS[dataset]
    tr = pd.read_csv(Path(root) / spec["train"])
    te = pd.read_csv(Path(root) / spec["test"])
    y_tr, y_te = _labels(tr, dataset), _labels(te, dataset)
    fam = te[spec["family"]].to_numpy().astype(str) if spec["family"] else None
    fam_tr = tr[spec["family"]].to_numpy().astype(str) if spec["family"] else None
    x_tr = tr.drop(columns=spec["drop"])
    # align test columns to train order (one-hot columns must match by name)
    x_te = te.drop(columns=spec["drop"]).reindex(columns=x_tr.columns, fill_value=0)
    return RawData(
        x_train=x_tr.to_numpy(dtype=np.float64),
        y_train=y_tr,
        x_test=x_te.to_numpy(dtype=np.float64),
        y_test=y_te,
        feature_names=list(x_tr.columns),
        family_test=fam,
        family_train=fam_tr,
    )


INPUT_TRANSFORMS = ("none", "log1p")


def apply_input_transform(raw: RawData, kind: str = "none") -> RawData:
    """Element-wise, label-free transform of the raw features (train and test alike)."""
    if kind not in INPUT_TRANSFORMS:
        raise ValueError(f"input_tf must be one of {INPUT_TRANSFORMS}")
    if kind == "log1p":
        # sign-preserving; equals log1p(x) for the non-negative provided CSVs
        f = lambda x: np.sign(x) * np.log1p(np.abs(x))  # noqa: E731
        raw.x_train, raw.x_test = f(raw.x_train), f(raw.x_test)
    return raw


class Normalizer:
    """MinMax (baseline) or z-score (report Eq. 1) scaler with explicit fit set."""

    def __init__(self, kind: str = "minmax", clip: Optional[tuple] = None):
        if kind not in {"minmax", "zscore"}:
            raise ValueError("scaler must be minmax or zscore")
        self.kind, self.clip = kind, clip

    def fit(self, x: np.ndarray) -> "Normalizer":
        if self.kind == "minmax":
            self.shift = x.min(axis=0)
            scale = x.max(axis=0) - self.shift
        else:
            self.shift = x.mean(axis=0)
            scale = x.std(axis=0)
        scale[scale == 0] = 1.0  # same convention as sklearn MinMaxScaler
        self.scale = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.shift) / self.scale
        if self.clip is not None:
            out = np.clip(out, *self.clip)
        return out.astype(np.float32)


def prepare_features(raw: RawData, norm_fit: str = "train", scaler: str = "minmax",
                     fit_rows: Optional[np.ndarray] = None):
    """Return (x_train, x_test) float32 arrays normalised per `norm_fit`."""
    if norm_fit == "legacy":
        xtr = Normalizer(scaler).fit(raw.x_train).transform(raw.x_train)
        xte = Normalizer(scaler).fit(raw.x_test).transform(raw.x_test)
        return xtr, xte
    if norm_fit == "train":
        n = Normalizer(scaler).fit(raw.x_train)
        return n.transform(raw.x_train), n.transform(raw.x_test)
    if norm_fit == "seed":
        if fit_rows is None:
            raise ValueError("norm_fit='seed' needs fit_rows")
        clip = (0.0, 1.0) if scaler == "minmax" else (-10.0, 10.0)
        n = Normalizer(scaler, clip=clip).fit(raw.x_train[fit_rows])
        return n.transform(raw.x_train), n.transform(raw.x_test)
    raise ValueError("norm_fit must be legacy | train | seed")
