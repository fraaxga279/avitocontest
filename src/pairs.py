import polars as pl
from polars import col as c


def build(name, day):
    df = pl.read_parquet(name + ".parquet").filter(c("day") == day)
    group = ["item_id", "user_views_7d"]
    df = df.with_columns(
        pl.len().over("search_id").alias("size"),
        c("pctr").rank().over("search_id").alias("rank"),
        c("pctr").mean().over("search_id").alias("avg"),
    )
    df = df.sort(group + ["item_age_days", "user_logcat_hours_since_view"])
    fields = [
        "search_id",
        "item_age_days",
        "pctr",
        "price",
        "query",
        "rank",
        "avg",
        "location_id",
        "user_logcat_hours_since_view",
        "size",
    ]
    df = df.with_columns(
        [c(key).shift(-1).over(group).alias("later_" + key) for key in fields]
    ).filter(c("later_search_id").is_not_null())
    pair = ["search_id", "later_search_id"]
    x = c("pctr")
    y = c("later_pctr")
    df = df.with_columns(
        (y - x).alias("delta"),
        (y.clip(0.00001).log() - x.clip(0.00001).log()).alias("ratio"),
        (c("later_rank") - c("rank")).alias("movement"),
        ((c("later_item_age_days") - c("item_age_days")) * 86400).alias("gap"),
        (
            (
                c("later_user_logcat_hours_since_view")
                - c("user_logcat_hours_since_view")
            )
            * 3600
        ).alias("lag"),
        (c("later_query") == c("query")).alias("same_query"),
        (c("later_location_id") == c("location_id")).alias("same_geo"),
        (c("later_price") - c("price")).alias("change_price"),
        pl.len().over(pair).alias("shared"),
    )
    df = df.with_columns(
        (c("lag") - c("gap")).abs().alias("timeerror"),
        (y / c("later_avg").clip(0.00001) - x / c("avg").clip(0.00001)).alias("norm"),
        (c("shared") / c("size")).alias("coverage"),
        (c("shared") / c("later_size")).alias("coverage2"),
        (c("delta") == 0).mean().over(pair).alias("zeros"),
        (c("delta") > 0).mean().over(pair).alias("positive"),
        (c("delta") - c("delta").mean().over(pair)).alias("residual"),
    )
    for key in ["delta", "ratio", "movement"]:
        v = c(key)
        deviation = v - v.median().over(pair)
        df = df.with_columns(
            deviation.alias(key + "_dev"),
            v.rank().over(pair).alias(key + "_rank"),
            v.rank(descending=True).over(pair).alias(key + "_top"),
            v.abs().median().over(pair).alias(key + "_scale"),
            v.std().over(pair).alias(key + "_sd"),
            v.median().over(pair).alias(key + "_med"),
        )
        dev = c(key + "_dev")
        df = df.with_columns(
            (dev / (dev.abs().median().over(pair) + 0.00001)).alias(key + "_z"),
            (dev / (c(key + "_sd") + 0.00001)).alias(key + "_std"),
            (dev.abs() / (dev.abs().max().over(pair) + 0.00001)).alias(key + "_peak"),
        )
    df = df.with_columns(
        (c("delta") - c("delta").shift(1).over(pair, order_by="pctr")).alias(
            "relative_left"
        ),
        (c("delta") - c("delta").shift(-1).over(pair, order_by="pctr")).alias(
            "relative_right"
        ),
    )
    raw = [
        "search_id",
        "item_id",
        "day",
        "pctr",
        "category",
        "user_views_7d",
        "user_item_views_7d",
        "rank",
        "size",
        "avg",
        "later_size",
        "later_rank",
        "later_pctr",
        "later_avg",
        "shared",
        "gap",
        "lag",
        "timeerror",
        "same_query",
        "same_geo",
        "change_price",
        "norm",
        "coverage",
        "coverage2",
        "zeros",
        "positive",
        "residual",
        "relative_left",
        "relative_right",
    ]
    return df.select(
        *raw,
        *[col for col in df.columns if col.startswith(("delta", "ratio", "movement"))],
        *(["target"] if name == "train" else []),
    )
