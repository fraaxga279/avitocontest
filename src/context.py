import re

import numpy as np
import polars as pl
from polars import col as c


def words(title):
    return set(
        re.findall("[а-яa-z]{1,5}|[0-9]+", (title or "").lower().replace("ё", "е"))
    )


def context(group):
    titles, _query, price, pctr, age, similarity, preference = group
    price, pctr, age, similarity, preference = (
        np.asarray(values, dtype=float)
        for values in [price, pctr, age, similarity, preference]
    )
    n = len(price)
    terms = [words(title) for title in titles]
    vocab = {word: i for i, word in enumerate(sorted(set.union(*terms)))}
    counts = np.zeros((n, len(vocab)))
    for i, tokens in enumerate(terms):
        for token in tokens:
            counts[i, vocab[token]] = 1
    counts /= np.sqrt(np.maximum(1, counts.sum(axis=1, keepdims=True)))
    similarity_matrix = counts @ counts.T
    np.fill_diagonal(similarity_matrix, 0)
    distance = price[:, None] - price
    near = np.exp(-np.abs(distance) * 3)
    np.fill_diagonal(near, 0)
    out = {}
    for name, weights in [
        ("text", similarity_matrix**2),
        ("cost", near),
        ("match", np.tile(similarity**2, (n, 1))),
        ("history", np.tile(np.exp(-np.nan_to_num(preference, nan=5)), (n, 1))),
    ]:
        np.fill_diagonal(weights, 0)
        out[name + "_mass"] = weights.sum(axis=1)
        weights = (weights + 0.005) / (weights.sum(axis=1, keepdims=True) + 0.005 * n)
        for k, values in [
            ("cost", price),
            ("pctr", pctr),
            ("age", age),
            ("match", similarity),
        ]:
            out[name + "_" + k] = values - weights @ values
    out["strongest"] = similarity_matrix.max(axis=1)
    out["nearest_cost"] = near.max(axis=1)
    out["underpriced"] = ((distance < 0) * similarity_matrix).sum(axis=1)
    out["similar_cheap"] = ((distance > 0) * similarity_matrix).sum(axis=1)
    out["typical"] = similarity_matrix.mean(axis=1)
    out["apparent_value"] = pctr - (near @ pctr) / (near.sum(axis=1) + 0.0001)
    out["absolute_cost"] = np.abs(out["text_cost"])
    out["age_price"] = np.full(n, np.mean((age - age.mean()) * (price - price.mean())))
    out["age_pctr"] = np.full(n, np.mean((age - age.mean()) * (pctr - pctr.mean())))
    out["price_pctr"] = np.full(
        n, np.mean((price - price.mean()) * (pctr - pctr.mean()))
    )
    out["punct"] = [len(re.findall(r"[^\w\s]", title or "")) for title in titles]
    out["commercial"] = [
        bool(
            re.search(
                "опт|достав|гарант|налич|заказ|аренд|ассорт|рассроч|прокат|склад|ремонт|выкуп|магазин|производ|обмен|сда[мю]",
                title or "",
                re.IGNORECASE,
            )
        )
        for title in titles
    ]
    out["new"] = [
        bool(
            re.search(
                "новы|нова|ново|оригин|нов\b|запечата|новая", title or "", re.IGNORECASE
            )
        )
        for title in titles
    ]
    out["used"] = [
        bool(
            re.search(
                "б/у|бу\\b|состояни|дефект|запчаст|нерабоч|разбор",
                title or "",
                re.IGNORECASE,
            )
        )
        for title in titles
    ]
    return np.column_stack(list(out.values())).astype("f"), list(out)


def make(name):
    df = pl.read_parquet(
        name + ".parquet",
        columns=["search_id", "title", "query"]
        + (["target"] if name == "train" else []),
    )
    if name == "train":
        df = df.filter(c("target").max().over("search_id") > 0)
    feat = pl.read_parquet(
        name + "_feat.parquet",
        columns=["search_id", "item_id", "lp", "logp", "la", "trig", "udist"],
    )
    groups = (
        feat.hstack(df.select("title", "query"))
        .group_by("search_id", maintain_order=True)
        .agg(
            c("title"),
            c("query").first(),
            c("lp"),
            c("logp"),
            c("la"),
            c("trig"),
            c("udist"),
        )
    )
    rows = []
    for group in groups.iter_rows():
        row, labels = context(group[1:])
        rows.append(row)
    result = pl.DataFrame(np.vstack(rows), schema=labels, orient="row")
    feat.select("search_id", "item_id").hstack(result).write_parquet(
        name + "_context.parquet"
    )
