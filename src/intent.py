from __future__ import annotations

import re
from collections import Counter
from typing import NamedTuple

import numpy as np
import polars as pl
from polars import col as c

TIME_GROUPS = ("past", "far", "missing")
HISTORY = [
    "location_id",
    "user_views_7d",
    "category",
    "user_logcat_views_7d",
    "user_logcat_median_view_price_7d",
]


class Search(NamedTuple):
    search_id: str
    words: set
    hours: float | None


def terms(text):
    words = re.findall("[а-яa-z]+|[0-9]+", (text or "").lower().replace("ё", "е"))
    return {word[:5] for word in words if len(word) > 1 or word.isdigit()}


def time_group(current, other):
    if current is None or other is None:
        return "missing"
    if 0 <= other - current <= 1:
        return None
    return "past" if 0 < current - other <= 1 else "far"


def related_terms(current, searches):
    scores = {}
    for other in searches:
        new_words = other.words - current.words
        if not new_words:
            continue
        period = time_group(current.hours, other.hours)
        if period is None:
            continue
        overlap = len(other.words & current.words) / max(1, len(current.words))
        strength = (0.6 + 0.4 * overlap) / np.sqrt(len(new_words))
        for word in new_words:
            key = period, word
            scores[key] = max(scores.get(key, 0), strength)
    return scores


def query_history(frame):
    queries = frame.group_by("search_id").agg(
        *[c(key).first() for key in HISTORY],
        c("query").first(),
        c("user_logcat_hours_since_view").median().alias("hours"),
    )
    history = {}
    for group in queries.filter(c("user_views_7d") > 0).partition_by(HISTORY):
        if len(group) < 2:
            continue
        searches = [
            Search(search_id, terms(query), hours)
            for search_id, query, hours in group.select(
                "search_id", "query", "hours"
            ).iter_rows()
        ]
        for search in searches:
            scores = related_terms(search, searches)
            if scores:
                history[search.search_id] = scores
    return history


def title_scores(titles, scores):
    tokens = [terms(title) for title in titles]
    counts = Counter(word for words in tokens for word in words)
    result = np.zeros((len(titles), len(TIME_GROUPS)), dtype="f")
    for row, words in enumerate(tokens):
        for word in words:
            for column, period in enumerate(TIME_GROUPS):
                strength = scores.get((period, word), 0)
                if strength:
                    result[row, column] += strength / np.sqrt(counts[word])
    return result


def build(day):
    frame = pl.read_parquet("test.parquet").filter(c("day") == day)
    history = query_history(frame)
    result = np.zeros((len(frame), len(TIME_GROUPS)), dtype="f")
    start = 0
    for search_id, titles in (
        frame.group_by("search_id", maintain_order=True).agg("title").iter_rows()
    ):
        end = start + len(titles)
        if search_id in history:
            result[start:end] = title_scores(titles, history[search_id])
        start = end
    return frame.select("search_id", "item_id").hstack(
        pl.DataFrame(result, schema=list(TIME_GROUPS), orient="row")
    )
