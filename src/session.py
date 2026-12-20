import numpy as np
import polars as pl

import intent
import preference
import refine


def session_scores():
    keys = ["search_id", "item_id"]
    ids = pl.read_parquet("test_feat.parquet", columns=keys)
    similar = pl.concat([preference.correction(day) for day in range(8, 13)]).sort(keys)
    assert ids.equals(similar.select(keys))
    queries = pl.concat([intent.build(day) for day in range(8, 13)]).sort(keys)
    assert ids.equals(queries.select(keys))
    repeats = pl.read_parquet("test_pairs.parquet", columns=["search_id"])[
        "search_id"
    ].unique()
    single = ~ids["search_id"].is_in(repeats.implode()).to_numpy()
    terms = (0.5 * (queries["past"] + queries["far"]) + queries["missing"]).to_numpy()
    return similar["adjustment"].to_numpy(), terms * single


if __name__ == "__main__":
    refine.make("test")
    similarity, history = session_scores()
    np.save("similarity", similarity)
    np.save("history", history)
