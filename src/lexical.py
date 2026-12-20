import re
from collections import Counter

import numpy as np
import polars as pl
from polars import col as c
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

MIN_FREQUENCY = 35
REGULARIZATION = 8


def features(query, title, category):
    tokens = re.findall("[а-яa-z]+|[0-9]+", (title or "").lower().replace("ё", "е"))
    for i, word in enumerate(tokens):
        token = word[:5]
        yield token
        yield (category, token)
        if i == 0:
            yield ("start", token)
        if word not in query:
            yield ("extra", token)
        if i:
            yield (tokens[i - 1][:5], token)
    yield ("entire", title)


def texts(name):
    frame = pl.read_parquet(
        name + ".parquet",
        columns=["search_id", "day", "title", "query", "category"]
        + (["target"] if name == "train" else []),
    )
    if name == "train":
        frame = frame.filter(c("target").max().over("search_id") > 0)
    return frame.select("query", "title", "category")


def matrix(frame, vocab):
    rows = [0]
    indices = []
    last = None
    tokens = set()
    for query, title, category in frame.iter_rows():
        if query != last:
            last = query
            tokens = set(
                re.findall("[а-яa-z]+|[0-9]+", (query or "").lower().replace("ё", "е"))
            )
        for key in features(tokens, title, category):
            if key in vocab:
                indices.append(vocab[key])
        rows.append(len(indices))
    return csr_matrix(
        (
            np.ones(len(indices), dtype="f"),
            np.array(indices, dtype="i"),
            np.array(rows, dtype="i"),
        ),
        shape=(len(frame), len(vocab)),
    )


def run():
    frame = texts("train")
    counts = Counter()
    for title, category in frame.select("title", "category").iter_rows():
        counts.update(features(set(), title, category))
    vocab = {
        key: i
        for i, (key, n) in enumerate(p for p in counts.items() if p[1] >= MIN_FREQUENCY)
    }
    del counts
    print(len(vocab))
    design = matrix(frame, vocab)
    labels = pl.read_parquet(
        "train_feat.parquet", columns=["target", "day", "search_id"]
    )
    group = labels["search_id"].rle_id().to_numpy()
    target = labels["target"].to_numpy()
    relevance = (target > 0).astype(float) + 0.25 * (target == 3)
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    total = np.add.reduceat(relevance, starts)

    def loss(coefficients):
        scores = design @ coefficients
        exp_scores = np.exp(scores)
        mass = np.add.reduceat(exp_scores, starts)
        residual = exp_scores * (total / mass)[group] - relevance
        return float(
            np.sum(total * np.log(mass))
            - np.sum(relevance * scores)
            + REGULARIZATION * np.sum(coefficients * coefficients)
        ), design.T @ residual + 2 * REGULARIZATION * coefficients

    coef = minimize(
        loss,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 32},
    ).x
    test = texts("test")
    scores = matrix(test, vocab) @ coef
    np.save("test_words", scores)


if __name__ == "__main__":
    run()
