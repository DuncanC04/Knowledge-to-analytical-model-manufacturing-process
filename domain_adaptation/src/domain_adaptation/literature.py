"""Retrieve compact passages from migrated, locally parsed literature."""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def retrieve_passages(directory: Path, query: str, limit: int, words_per_passage: int):
    passages = []
    for path in sorted(directory.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        words = document["markdown"].split()
        passages.extend(
            {"source": Path(document["source_file"]).name, "offset": offset,
             "text": " ".join(words[offset:offset + words_per_passage])}
            for offset in range(0, len(words), words_per_passage)
        )
    if not passages:
        raise ValueError("No locally parsed literature passages found")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    index = vectorizer.fit_transform([passage["text"] for passage in passages])
    similarity = (index @ vectorizer.transform([query]).T).toarray().ravel()
    return [passages[index] for index in np.argsort(-similarity, kind="stable")[:limit]
            if similarity[index] > 0]
