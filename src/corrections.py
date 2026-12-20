import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from polars import col as c

import boost

KEYS = ["search_id", "item_id"]


SHARED_COLUMNS = [
    "user_views_7d",
    "user_item_views_7d",
    "rank",
    "size",
    "avg",
    "later_size",
    "shared",
    "gap",
    "lag",
    "timeerror",
    "same_query",
    "same_geo",
    "change_price",
    "coverage",
    "coverage2",
]


BASE_COLUMNS = ["category", "pctr", *SHARED_COLUMNS]
RECENT_COLUMNS = ["pctr", "category", *SHARED_COLUMNS, "z"]
RECENT_START_DAY = 3


def align(ids, pairs, delta):
    updates = pairs.select(KEYS).with_columns(pl.Series("delta", delta))
    return (
        ids.join(updates, on=KEYS, how="left", maintain_order="left")["delta"]
        .fill_null(0)
        .to_numpy()
    )


def active(ids):
    train = boost.read("train")
    test = boost.read("test")
    delta = np.zeros(len(ids))
    full = boost.predict(train, test, with_changes=True)
    prior = boost.predict(train, test, with_changes=False)
    delta[test["index"].to_numpy()] = full - prior
    return delta


def recent_features(name):
    pairs = pl.read_parquet(name + "_pairs.parquet")
    return pairs.with_columns(
        ((c("later_pctr") + 0.0001) / (c("pctr") + 0.0001))
        .log()
        .abs()
        .alias("magnitude"),
        (c("later_pctr") - c("pctr")).abs().alias("change"),
        ((c("later_pctr") - c("pctr")) / (c("avg") + 0.001)).alias("scaled"),
        (c("later_avg") - c("avg")).alias("shift"),
        (c("later_rank") / c("later_size") - c("rank") / c("size")).alias("rank_gain"),
        (c("later_pctr") - c("later_avg")).alias("later_z"),
        (c("pctr") - c("avg")).alias("z"),
        (c("delta") / (c("delta_sd") + 0.00001)).alias("contrast"),
    )


def predict(train, test, columns, seed, iterations, depth):
    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=0.115,
        l2_leaf_reg=6,
        random_seed=seed,
        thread_count=6,
        verbose=False,
        allow_writing_files=False,
        border_count=96,
    )
    model.fit(
        train.select(columns).cast(pl.Float32).to_numpy(),
        train["target"].to_numpy() > 0,
    )
    return model.predict(
        test.select(columns).cast(pl.Float32).to_numpy(),
        prediction_type="RawFormulaVal",
    )


def pair_adjustment(
    ids, train, test, base_columns, seeds, depth, full_iterations, base_iterations
):
    full_columns = train.drop(*KEYS, "day", "target").columns
    changes = []
    for seed in seeds:
        full = predict(train, test, full_columns, seed, full_iterations, depth)
        prior = predict(train, test, base_columns, seed, base_iterations, depth)
        changes.append(full - prior)
    return align(ids, test, np.mean(changes, axis=0))


def all_pairs(ids):
    train = pl.read_parquet("all_pairs.parquet")
    test = pl.read_parquet("test_pairs.parquet")
    return pair_adjustment(
        ids,
        train,
        test,
        BASE_COLUMNS,
        seeds=[54, 89],
        depth=7,
        full_iterations=210,
        base_iterations=100,
    )


def recent(ids):
    train = recent_features("all").filter(c("day") >= RECENT_START_DAY)
    test = recent_features("test")
    return pair_adjustment(
        ids,
        train,
        test,
        RECENT_COLUMNS,
        seeds=[54, 89, 113],
        depth=6,
        full_iterations=135,
        base_iterations=75,
    )


if __name__ == "__main__":
    ids = pl.read_parquet("test_feat.parquet", columns=KEYS)
    models = [active, all_pairs, recent]
    for model in models:
        print(model.__name__, flush=True)
        np.save(model.__name__, model(ids))
