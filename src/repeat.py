import polars as pl
from polars import col as c

GROUP = ["item_id", "user_views_7d"]


def daily_impressions(name, day):
    df = pl.read_parquet(
        name + ".parquet",
        columns=[
            "day",
            "search_id",
            "item_id",
            "user_views_7d",
            "item_age_days",
            "pctr",
            "query",
            "price",
            "user_logcat_hours_since_view",
        ]
        + (["target"] if name == "train" else []),
    ).filter(c("day") == day)
    return df.with_row_index().sort(
        GROUP + ["item_age_days", "user_logcat_hours_since_view"]
    )


def repeats(name, day):
    df = daily_impressions(name, day)
    df = df.with_columns(
        pl.len().over("item_id").alias("shows"),
        pl.len().over(GROUP).alias("repeat"),
        c("pctr").mean().over("search_id").alias("avg"),
    )
    for side, step in [("next", -1), ("prev", 1)]:

        def other(k, step=step):
            return c(k).shift(step).over(GROUP)

        df = df.with_columns(
            other("search_id").alias("neighbor"),
            ((other("item_age_days") - c("item_age_days")).abs() * 86400).alias(
                "seconds"
            ),
            (other("pctr") - c("pctr")).alias("change"),
            (other("query") == c("query")).cast(pl.Int8).alias("same"),
            (other("avg") - c("avg")).alias("context"),
        )
        pair = ["search_id", "neighbor"]
        df = df.with_columns(
            pl.len().over(pair).alias("overlap"),
            c("change").median().over(pair).alias("shift"),
            c("change").std().over(pair).alias("spread"),
            (c("change") == 0).mean().over(pair).alias("fixed"),
            c("seconds").median().over(pair).alias("gap"),
        )
        df = df.with_columns(
            (c("change") - c("shift")).alias("residual"),
            (c("change").rank().over(pair) / c("overlap")).alias("percentile"),
        )
        fields = [
            "seconds",
            "change",
            "same",
            "context",
            "overlap",
            "shift",
            "spread",
            "fixed",
            "gap",
            "residual",
            "percentile",
        ]
        df = df.with_columns(
            [
                pl.when(c("neighbor").is_not_null()).then(c(k)).alias(side + "_" + k)
                for k in fields
            ]
        ).drop("neighbor", *fields)
        df = df.with_columns(
            c(side + "_overlap").max().over("search_id").alias(side + "_shared")
        )
    if name == "train":
        df = df.filter(c("target").max().over("search_id") > 0)
    return df.sort("index").select(
        "search_id", "item_id", "shows", "repeat", pl.col("^(next|prev)_.*$")
    )


def differences(name, day):
    df = daily_impressions(name, day)
    df = df.with_columns(
        c("pctr").clip(0.00001).log().alias("logp"),
        c("pctr").rank().over("search_id").alias("rank"),
    )
    fields = []
    for offset in [1, 2, 3]:

        def future(key, offset=offset):
            return c(key).shift(-offset).over(GROUP)

        pair = ["search_id", "neighbor"]
        df = df.with_columns(
            future("search_id").alias("neighbor"),
            future("pctr").alias("future"),
            (future("logp") - c("logp")).alias("delta"),
            (future("pctr") - c("pctr")).alias("diff"),
            (future("rank") - c("rank")).alias("move"),
            ((future("item_age_days") - c("item_age_days")) * 86400).alias("seconds"),
        )
        df = df.with_columns(
            c("delta").median().over(pair).alias("center"),
            c("diff").abs().median().over(pair).alias("mag"),
            pl.len().over(pair).alias("shared"),
        )
        df = df.with_columns(
            (c("delta") - c("center")).alias("res"),
            (c("diff").abs() / (0.00001 + c("mag"))).alias("ratio"),
        )
        df = df.with_columns(
            (c("res") / (0.0001 + c("res").abs().median().over(pair))).alias("scaled"),
            (c("diff").abs().rank(descending=True).over(pair)).alias("order_abs"),
            c("res").rank(descending=True).over(pair).alias("order_rel"),
        )
        keep = [
            "delta",
            "mag",
            "res",
            "scaled",
            "ratio",
            "future",
            "move",
            "order_abs",
            "order_rel",
        ]
        if offset > 1:
            keep += ["seconds", "shared", "diff"]
        df = df.with_columns(
            [
                pl.when(c("neighbor").is_not_null()).then(c(k)).alias(f"{k}_{offset}")
                for k in keep
            ]
        )
        fields.extend([f"{k}_{offset}" for k in keep])
        df = df.drop(
            "neighbor",
            "future",
            "diff",
            "delta",
            "move",
            "seconds",
            "mag",
            "res",
            "scaled",
            "ratio",
            "order_abs",
            "order_rel",
            "center",
            "shared",
        )
    if name == "train":
        df = df.filter(c("target").max().over("search_id") > 0)
    return df.select("search_id", "item_id", *fields)
