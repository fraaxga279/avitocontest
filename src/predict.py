import sys
from pathlib import Path

import numpy as np
import polars as pl

ACTIVE_WEIGHT = 0.65
PAIR_WEIGHT = 0.75
TITLE_WEIGHT = 0.15
NEURAL_SHARE = 0.5
RECENT_SHARE = 0.5


def scores():
    trees = np.load("trees.npy")
    active = ACTIVE_WEIGHT * np.load("active.npy")
    pairs = PAIR_WEIGHT * np.load("all_pairs.npy")
    title = TITLE_WEIGHT * np.load("test_words.npy")
    next_query = np.load("test_refine.npy")[:, 0]
    base = trees + active + pairs + title + next_query
    neural = np.mean(
        [
            np.load(f"test_{seed}_{epoch}.npy")
            for seed in [42, 73]
            for epoch in range(5, 10)
        ],
        axis=0,
    )
    ranking = base + NEURAL_SHARE * (neural - trees)
    context = ranking + np.load("similarity.npy") + np.load("history.npy")
    return context + RECENT_SHARE * (np.load("recent.npy") - (active + pairs))


def write(raw, output):
    keys = ["search_id", "item_id"]
    template = pl.read_csv(raw / "sample_submission.csv", columns=keys)
    ids = pl.read_parquet("test_feat.parquet", columns=keys)
    assert template.equals(ids)
    prediction = scores()
    assert np.isfinite(prediction).all()
    ids.with_columns(pl.Series("score", prediction)).write_csv(
        output / "submission.csv"
    )


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
