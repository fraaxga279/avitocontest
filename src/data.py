import numpy as np
import polars as pl
from polars import col as c

columns = [
    "pctr",
    "logp",
    "pctr_rank",
    "pctr_z",
    "logp_z",
    "logp_diff",
    "logp_gap",
    "logp_sd",
    "logp_med",
    "pctr_gap",
    "pctr_diff",
    "pctr_med",
    "lp",
    "lp_rank",
    "lp_diff",
    "lp_z",
    "lp_sd",
    "lp_med",
    "dev",
    "dev_rank",
    "ending",
    "end100",
    "la",
    "la_rank",
    "la_diff",
    "la_z",
    "la_sd",
    "la_med",
    "size",
    "user_known",
    "user_history_present",
    "user_logcat_view_share_7d",
    "user_logcat_view_share_7d_diff",
    "user_logcat_view_share_7d_rank",
    "price_vs_user_logcat_median_7d",
    "udist",
    "udist_rank",
    "udist_diff",
    "qw",
    "qc",
    "tw",
    "tc",
    "hits",
    "recall",
    "precision",
    "stem",
    "exact",
    "contains",
    "starts",
    "reverse",
    "nums",
    "missnum",
    "extranum",
    "trig",
    "tprec",
    "jac",
    "idf",
    "common",
    "substr",
    "extra",
    "caps",
    "freq_title",
    "freq_price",
    "freq_user_logcat_views_7d",
    "tc_rank",
    "tc_diff",
    "trig_rank",
    "trig_diff",
    "trig_z",
    "idf_rank",
    "idf_diff",
    "recall_rank",
    "recall_diff",
    "stem_rank",
    "stem_diff",
    "common_rank",
    "common_diff",
    "jac_rank",
    "jac_diff",
]


def prepare(name):
    df = pl.read_parquet(name + "_feat.parquet")
    meta = df.select(
        "search_id", "day", "category", "size", *(["target"] if name == "train" else [])
    )
    meta.write_parquet(name + "_meta.parquet")
    features = df.select(columns).hstack(
        df.select(
            *[
                c(column).log1p()
                for column in [
                    "user_views_7d",
                    "user_item_views_7d",
                    "user_logcat_views_7d",
                    "user_item_hours_since_view",
                    "user_logcat_hours_since_view",
                    "user_logcat_median_view_price_7d",
                ]
            ],
            (c("user_item_views_7d") > 0).alias("seen"),
            c("udist").is_null().alias("missing"),
            (c("pctr_rank") == 1).alias("best"),
            (c("lp_rank") == 1).alias("expensive"),
            (c("price") % 100 == 0).alias("round"),
            (c("price") % 1000 == 0).alias("thousand"),
            (c("price") % 10 == 0).alias("ten"),
        )
    )
    del df
    context = pl.read_parquet(name + "_context.parquet").drop("search_id", "item_id")
    features = features.hstack(context).cast(pl.Float32)
    train = features.filter(meta["day"] < 3) if name == "train" else features
    if name == "train":
        center = train.mean().to_numpy().flatten()
        scale = train.std().to_numpy().flatten()
        np.savez("norm", center=center, scale=scale)
    else:
        stats = np.load("norm.npz")
        center, scale = stats["center"], stats["scale"]
    out = np.empty(features.shape, dtype="f")
    for i, column in enumerate(features.columns):
        out[:, i] = np.nan_to_num(
            (features[column].to_numpy() - center[i]) / max(scale[i], 1e-6)
        ).clip(-5, 5)
    np.save(name, out)
    print(name, out.shape)
