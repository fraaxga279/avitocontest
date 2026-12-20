import polars as pl
from catboost import CatBoostClassifier
from polars import col as c

from train import sample_weights


def read(name):
    features = [
        "search_id",
        "item_id",
        "day",
        "pctr",
        "pctr_rank",
        "pctr_z",
        "size",
        "user_item_views_7d",
        "user_views_7d",
        "user_logcat_views_7d",
        "category",
        "trig",
        "udist_rank",
    ]
    if name == "train":
        features.append("target")
    frame = pl.read_parquet(name + "_feat.parquet", columns=features)
    for column in ["repeat", "temporal"]:
        extra = pl.read_parquet(name + "_" + column + ".parquet")
        assert frame.select("search_id", "item_id").equals(
            extra.select("search_id", "item_id")
        )
        frame = frame.hstack(extra.drop("search_id", "item_id"))
    if name == "train":
        frame = frame.with_columns(pl.Series("weight", sample_weights(frame)))
    frame = frame.with_row_index().filter(c("next_change").is_not_null())
    frame = frame.with_columns(
        (c("next_change") / (c("pctr") + 0.0001)).alias("relative"),
        (c("next_residual") / (c("next_spread") + 0.00001)).alias("standard"),
        (c("next_overlap") / c("size")).alias("coverage"),
        (c("prev_change") - c("next_change")).alias("contrast"),
        (c("seconds_2") - c("next_seconds")).alias("between"),
        (c("future_2") - c("future_1")).alias("later"),
    )
    return frame


def predict(frame, test, *, with_changes):
    fields = [
        "pctr",
        "pctr_rank",
        "pctr_z",
        "size",
        "user_item_views_7d",
        "user_views_7d",
        "user_logcat_views_7d",
        "category",
        "trig",
        "udist_rank",
        "next_seconds",
        "next_same",
        "next_overlap",
        "repeat",
        "prev_overlap",
        "prev_seconds",
        "next_shared",
        "prev_shared",
    ]
    if with_changes:
        fields += [
            column
            for column in frame.columns
            if column
            not in fields + ["index", "search_id", "item_id", "target", "weight", "day"]
        ]
    model = CatBoostClassifier(
        iterations=160 if with_changes else 85,
        depth=6,
        learning_rate=0.09,
        l2_leaf_reg=6,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        border_count=96,
    )
    model.fit(
        frame.select(fields).cast(pl.Float32).to_numpy(),
        frame["target"].to_numpy() > 0,
        sample_weight=frame["weight"].to_numpy(),
    )
    return model.predict(
        test.select(fields).cast(pl.Float32).to_numpy(), prediction_type="RawFormulaVal"
    )
