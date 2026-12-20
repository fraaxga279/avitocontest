import re
from collections import Counter

import numpy as np
import polars as pl
from polars import col as c

MAX_FOLLOWUPS = 8


def stem(s):
    return {
        x[:5]
        for x in re.findall("[а-яa-z]+|[0-9]+", (s or "").lower().replace("ё", "е"))
    }


def refinements(df):
    keys = [
        "day",
        "location_id",
        "user_views_7d",
        "category",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    searches = (
        df.group_by("search_id")
        .agg(
            *[c(k).first() for k in keys],
            c("user_logcat_hours_since_view").first().alias("time"),
            c("query").first().fill_null(""),
        )
        .sort(keys + ["time", "search_id"])
    )
    lookups = {}
    for tags, queries, times in (
        searches.group_by(keys, maintain_order=True)
        .agg("search_id", "query", "time")
        .select("search_id", "query", "time")
        .iter_rows()
    ):
        tokens = [stem(query) for query in queries]
        for i, search_id in enumerate(tags):
            current = tokens[i]
            related = []
            if times[i] is None:
                continue
            for j in range(i + 1, min(i + MAX_FOLLOWUPS + 1, len(tags))):
                if times[j] is None or times[j] - times[i] > 1:
                    break
                new = tokens[j] - current
                if new:
                    related.append((new, tokens[j], j - i, times[j] - times[i]))
            if related:
                lookups[search_id] = related
    return lookups


def match_score(title_words, related, frequency):
    best = [0.0] * 5
    for new_words, query, distance, delay in related:
        hits = new_words & title_words
        if not hits:
            continue
        coverage = len(hits) / len(new_words)
        jaccard = len(title_words & query) / len(title_words | query)
        rarity = sum(1 / frequency[word] for word in hits)
        score = (
            (0.45 * coverage + 0.55 * jaccard)
            * (0.7 + 0.3 * min(1, rarity))
            * distance ** (-0.45)
        )
        if score > best[0]:
            best = [np.float32(score), coverage, jaccard, rarity, delay]
    return best


def make(name):
    frame = pl.read_parquet(name + ".parquet")
    lookup = refinements(frame)
    result = np.zeros((len(frame), 5), dtype="f")
    start = 0
    for search_id, titles in (
        frame.group_by("search_id", maintain_order=True).agg("title").iter_rows()
    ):
        end = start + len(titles)
        if search_id in lookup:
            batch = [stem(title) for title in titles]
            frequency = Counter(word for words in batch for word in words)
            result[start:end] = [
                match_score(words, lookup[search_id], frequency) for words in batch
            ]
        start = end
    np.save(name + "_refine", result)
