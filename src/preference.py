import numpy as np
import polars as pl
from polars import col as c
from scipy.sparse import csr_matrix


def title_vectors(frame):
    words = (
        frame.select(
            c(k)
            .fill_null("")
            .str.to_lowercase()
            .str.replace_all("ё", "е")
            .str.extract_all("[а-яa-z]+|[0-9]+")
            .list.unique()
            for k in ["title", "query"]
        )
        .select(c("title").list.set_difference("query").alias("word"))
        .with_row_index()
    )
    terms = (
        words.explode("word")
        .drop_nulls()
        .with_columns(c("word").rank("dense").alias("id"))
    )
    word_ids = terms["id"].to_numpy()
    weight = np.sqrt(np.log1p(len(frame) / np.bincount(word_ids)[word_ids])).astype("f")
    matrix = csr_matrix(
        (weight, (terms["index"].to_numpy(), word_ids)),
        shape=(len(frame), word_ids.max() + 1),
    )
    norm = np.sqrt(matrix.multiply(matrix).sum(axis=1).A1).clip(0.01)
    return matrix.multiply(1 / norm[:, None]).tocsr()


def neighbor_links(frame):
    group = [
        "location_id",
        "category",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    searches = (
        frame.group_by("search_id", maintain_order=True)
        .agg(
            *[c(k).first() for k in group],
            c("user_logcat_hours_since_view").median().alias("t"),
            c("index").min().alias("start"),
            pl.len().alias("n"),
        )
        .with_row_index("qid")
    )
    ordered = searches.drop_nulls("t").sort(group + ["t", "qid"])
    edges = []
    for offset in [-2, -1, 1, 2, 3, 4]:
        next_id = c("qid").shift(-offset).over(group)
        lag = (c("t").shift(-offset).over(group) - c("t")) * 3600
        edges.append(
            ordered.select("qid", next_id.alias("other"), lag.alias("lag")).filter(
                c("lag").abs().is_between(1, 3600)
            )
        )
    return searches, pl.concat(edges)


def correction(day):
    frame = (
        pl.read_parquet("test.parquet")
        .filter(c("day") == day)
        .with_columns(
            (
                (c("pctr") - c("pctr").mean().over("search_id"))
                / c("pctr").std().over("search_id").fill_null(0).clip(0.001)
            ).alias("z"),
        )
        .with_row_index()
    )
    searches, edges = neighbor_links(frame)
    words = title_vectors(frame)
    sizes = searches["n"].to_numpy().astype(int)
    starts = searches["start"].to_numpy().astype(int)
    ids = frame["item_id"].rank("dense").to_numpy()
    log_price = np.log1p(frame["price"].to_numpy().clip(0))
    standard_pctr = frame["z"].to_numpy()
    neighbors = [[] for _ in sizes]
    for search, neighbor, lag in edges.iter_rows():
        neighbors[search].append((neighbor, lag))
    result = np.zeros(len(frame), dtype="f")

    def rows(current):
        return np.arange(starts[current], starts[current] + sizes[current])

    for current in range(len(sizes)):
        rows_here = rows(current)
        for pages in [
            [(current, 0)],
            [(neighbor, delay) for neighbor, delay in neighbors[current] if delay < 0],
            [(neighbor, delay) for neighbor, delay in neighbors[current] if delay > 0],
        ]:
            if not pages:
                continue
            other_rows = np.concatenate([rows(neighbor) for neighbor, delay in pages])
            lag = np.repeat(
                [abs(delay) for neighbor, delay in pages],
                sizes[[neighbor for neighbor, delay in pages]],
            )
            time_weight = (ids[rows_here, None] != ids[other_rows]) * (
                1 + lag / 200
            ) ** (-0.5)
            similarity = (words[rows_here] @ words[other_rows].T).toarray()
            price_similarity = np.exp(
                -4 * np.abs(log_price[rows_here, None] - log_price[other_rows])
            )
            values = []
            for match in [price_similarity, similarity, price_similarity * similarity]:
                weights = match * time_weight
                values.append(
                    (
                        (weights * standard_pctr[other_rows]).sum(1)
                        / (weights.sum(1) + 1)
                    ).astype("f")
                )
            result[rows_here] += sum(values) / 3
    return frame.with_columns(pl.Series("adjustment", result * 0.5)).select(
        "search_id", "item_id", "adjustment"
    )
