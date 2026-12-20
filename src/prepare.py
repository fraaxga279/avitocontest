import sys
from pathlib import Path

import polars as pl

import context
import data
import features
import pairs
import repeat


def prepare(raw):
    for name, days in [("train", range(5)), ("test", range(8, 13))]:
        features.make(name, raw)
        print("Context", name, flush=True)
        context.make(name)
        data.prepare(name)
        for label, make in [
            ("repeat", repeat.repeats),
            ("temporal", repeat.differences),
        ]:
            print(label, name, flush=True)
            pl.concat([make(name, k) for k in days]).sort(
                "search_id", "item_id"
            ).write_parquet(f"{name}_{label}.parquet")
        print("Pairs", name, flush=True)
        prefix = "all" if name == "train" else "test"
        pl.concat([pairs.build(name, k) for k in days]).write_parquet(
            f"{prefix}_pairs.parquet"
        )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
