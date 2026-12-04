import numpy as np
import pandas as pd
import pytest
from conftest import distinct_text

from ticketiq.data.grouping import group_ids, similar_pairs
from ticketiq.data.splits import group_stratified_split, time_split


def test_near_duplicates_share_a_group():
    base = distinct_text(1) + " " + distinct_text(2)
    texts = [base, base + " please", distinct_text(3)]
    groups = group_ids(3, similar_pairs(texts, 0.7, batch_size=2), 0.7)
    assert groups[0] == groups[1] != groups[2]


def test_batching_does_not_change_pairs():
    texts = [distinct_text(i % 5) for i in range(12)]
    small = similar_pairs(texts, 0.9, batch_size=3)
    large = similar_pairs(texts, 0.9, batch_size=100)
    assert set(zip(small[0], small[1], strict=True)) == set(zip(large[0], large[1], strict=True))
    assert all(i < j for i, j in zip(small[0], small[1], strict=True))


def test_group_split_is_disjoint_proportional_and_reproducible():
    labels = pd.Series(["a", "b"] * 500)
    groups = np.repeat(np.arange(500), 2)
    split = group_stratified_split(labels, groups, seed=1)
    assert (pd.DataFrame({"g": groups, "s": split}).groupby("g")["s"].nunique() == 1).all()
    shares = pd.Series(split).value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.02)
    assert shares["val"] == pytest.approx(0.15, abs=0.02)
    assert (split == group_stratified_split(labels, groups, seed=1)).all()


def test_time_split():
    split = time_split(pd.Series([2020, 2022, 2023, 2024]), 2022, 2023)
    assert list(split) == ["train", "train", "val", "test"]
    with pytest.raises(ValueError):
        time_split(pd.Series([2020]), 2023, 2023)
