import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool


def sample_weights(frame):
    targets = frame["target"].to_numpy()
    group = frame["search_id"].rle_id().to_numpy().astype(int)
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    rank = np.arange(len(targets)) - starts[group]
    discount = np.where(rank < 10, 1 / np.log2(2 + rank), 0)
    ideal_dcg = np.add.reduceat(
        targets[np.lexsort((-targets, group))] * discount, starts
    )
    return np.maximum(targets, 1) / ideal_dcg[group]


def feature_matrix(frame):
    return (
        frame.drop("search_id", "item_id", "day", "target", strict=False)
        .cast(pl.Float32)
        .fill_null(-100)
        .to_numpy()
    )


def features(name):
    frame = pl.read_parquet(name + "_feat.parquet")
    unused_columns = [
        "region",
        "location_id",
        "freq_location_id",
        "freq_region",
        "share",
        "local",
        "local_diff",
        "local_rank",
        "locp",
        "locprice",
        "freq_location_id_rank",
        "freq_location_id_diff",
        "freq_location_id_sd",
        "freq_location_id_gap",
        "freq_location_id_z",
        "count_title",
        "count_location_id",
        "count_item_id",
        "count_query",
    ]
    frame = frame.drop(unused_columns)
    for extra in ("repeat", "context", "temporal"):
        feat = pl.read_parquet(name + "_" + extra + ".parquet")
        assert frame.select("search_id", "item_id").equals(
            feat.select("search_id", "item_id")
        )
        frame = frame.hstack(feat.drop("search_id", "item_id"))
    return frame


def predict():
    train = features("train")
    pool = Pool(
        feature_matrix(train),
        train["target"].to_numpy() > 0,
        weight=sample_weights(train),
    )
    del train
    test = Pool(feature_matrix(features("test")))
    predictions = []
    for seed in [43, 123, 765]:
        model = CatBoostClassifier(
            iterations=140,
            depth=7,
            learning_rate=0.115,
            l2_leaf_reg=4,
            random_seed=seed,
            thread_count=6,
            verbose=False,
            allow_writing_files=False,
            border_count=96,
        )
        model.fit(pool)
        predictions.append(model.predict(test, prediction_type="RawFormulaVal"))
        print("CatBoost", seed, flush=True)
    return np.mean(predictions, axis=0)


if __name__ == "__main__":
    np.save("trees", predict())
