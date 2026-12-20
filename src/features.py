import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

col = pl.col
SEARCH = "search_id"


def tokens(t):
    return re.findall("[а-яa-z]+|[0-9]+", (t or "").lower().replace("ё", "е"))


def grams(s):
    return {s[i : i + 3] for i in range(len(s) - 2)}


def text_features(frame):
    out = []
    for _, query, titles in (
        frame.group_by(SEARCH, maintain_order=True)
        .agg(col("query").first(), col("title"))
        .iter_rows()
    ):
        query_words = tokens(query)
        query_text = "".join(query_words)
        query_set = set(query_words)
        nums = {x for x in query_words if x.isdigit()}
        stems = {x[:4] for x in query_words}
        query_grams = grams(query_text)
        batch = [tokens(t) for t in titles]
        freq = Counter(x for title_words in batch for x in set(title_words))
        weights = {x: math.log((len(batch) + 1) / (freq[x] + 1)) for x in query_set}
        for title, title_words in zip(titles, batch):
            title_text = "".join(title_words)
            title_set = set(title_words)
            match = query_set & title_set
            title_grams = grams(title_text)
            shared_grams = len(query_grams & title_grams)
            out.append(
                (
                    len(query_words),
                    len(query_text),
                    len(title_words),
                    len(title or ""),
                    len(title_text),
                    len(match),
                    len(match) / max(len(query_set), 1),
                    len(match) / max(len(title_set), 1),
                    len(stems & {x[:4] for x in title_words}) / max(len(stems), 1),
                    query_text == title_text,
                    query_text in title_text,
                    title_text.startswith(query_text),
                    title_text in query_text,
                    len(nums),
                    len(nums - title_set),
                    sum(x.isdigit() for x in title_set - nums),
                    shared_grams / max(1, len(query_grams)),
                    shared_grams / max(1, len(title_grams)),
                    shared_grams / max(1, len(title_grams | query_grams)),
                    sum(weights[x] for x in match),
                    sum(freq[x] for x in title_set)
                    / len(batch)
                    / max(1, len(title_set)),
                    sum(x in title_text for x in query_set) / max(1, len(query_set)),
                    len(title_set - query_set),
                    sum(x.isupper() for x in title or ""),
                )
            )
    return pl.DataFrame(
        np.asarray(out, dtype="f"),
        schema=[
            "qw",
            "qc",
            "tw",
            "tc",
            "cleanlen",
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
        ],
        orient="row",
    )


def make(name, raw):
    path = Path(name + ".parquet")
    pl.read_csv(raw / (name + ".csv.gz"), infer_schema_length=10000).write_parquet(path)
    frame = pl.read_parquet(path)
    assert frame[SEARCH].is_sorted()
    if name == "train":
        frame = frame.filter(col("target").max().over(SEARCH) > 0)
    print(name, len(frame), flush=True)
    frame = frame.hstack(text_features(frame))
    print("text done", flush=True)
    frame = frame.with_columns(
        pl.len().over(SEARCH).alias("size"),
        col("price").clip(1).log().alias("lp"),
        col("item_age_days").clip(0).log1p().alias("la"),
        col("price_vs_user_logcat_median_7d").abs().alias("udist"),
        (col("location_id") // 1000).alias("region"),
        (col("price") % 1000).alias("ending"),
        (col("price") % 100).alias("end100"),
        col("pctr").clip(0.00001).log().alias("logp"),
    )
    frame = frame.with_columns(
        [
            pl.len().over(SEARCH, k).alias("freq_" + k)
            for k in ["location_id", "region", "title", "price", "user_logcat_views_7d"]
        ]
        + [
            pl.len().over(k).alias("count_" + k)
            for k in ["item_id", "location_id", "query", "title"]
        ]
    )
    frame = frame.with_columns(
        (col("freq_location_id") / col("size")).alias("share"),
        (col("freq_location_id") / col("count_location_id")).alias("local"),
        (col("lp") - col("lp").median().over(SEARCH)).abs().alias("dev"),
        (col("lp") - col("lp").median().over(SEARCH, "location_id")).alias("locprice"),
        (col("logp") - col("logp").mean().over(SEARCH, "location_id")).alias("locp"),
    )
    expr = []
    for k in [
        "lp",
        "la",
        "pctr",
        "logp",
        "tc",
        "trig",
        "idf",
        "recall",
        "stem",
        "common",
        "jac",
        "udist",
        "user_logcat_view_share_7d",
        "freq_location_id",
        "local",
        "dev",
    ]:
        x = col(k)
        expr.extend(
            [
                (x.rank("average").over(SEARCH) / col("size")).alias(k + "_rank"),
                (x - x.mean().over(SEARCH)).alias(k + "_diff"),
            ]
        )
        if k in [
            "lp",
            "la",
            "pctr",
            "logp",
            "trig",
            "recall",
            "tc",
            "freq_location_id",
        ]:
            expr.extend(
                [
                    (x - x.max().over(SEARCH)).alias(k + "_gap"),
                    x.std().over(SEARCH).alias(k + "_sd"),
                    ((x - x.mean().over(SEARCH)) / (x.std().over(SEARCH) + 1e-6)).alias(
                        k + "_z"
                    ),
                ]
            )
        if k in ["lp", "la", "pctr", "logp"]:
            expr.extend(
                [
                    (x - x.min().over(SEARCH)).alias(k + "_min"),
                    (x - x.median().over(SEARCH)).alias(k + "_med"),
                ]
            )
    frame = frame.with_columns(expr)
    frame.drop("title", "query").write_parquet(name + "_feat.parquet")
