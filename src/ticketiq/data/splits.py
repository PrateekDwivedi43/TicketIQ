"""Train/validation/test assignment."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

_FOLDS = 20
_TRAIN_FOLDS = 14  # 14 + 3 + 3 folds = 70 / 15 / 15
_VAL_FOLDS = 3


def group_stratified_split(labels: pd.Series, groups: np.ndarray, seed: int) -> np.ndarray:
    """70/15/15 split that keeps each group whole and label proportions close.

    The data is cut into 20 stratified, group-disjoint folds which are then combined.
    """
    splitter = StratifiedGroupKFold(n_splits=_FOLDS, shuffle=True, random_state=seed)
    split = np.empty(len(labels), dtype=object)
    for fold, (_, members) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        if fold < _TRAIN_FOLDS:
            split[members] = "train"
        elif fold < _TRAIN_FOLDS + _VAL_FOLDS:
            split[members] = "val"
        else:
            split[members] = "test"
    return split


def time_split(years: pd.Series, train_until: int, val_year: int) -> np.ndarray:
    """Train on the past, evaluate on the future."""
    if val_year <= train_until:
        raise ValueError("val_year must be after train_until")
    return np.select([years <= train_until, years <= val_year], ["train", "val"], default="test")
