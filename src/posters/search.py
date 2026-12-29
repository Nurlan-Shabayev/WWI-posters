"""Search the extracted posters.

    python -m posters.search "women in factories"
    python -m posters.search "save wheat" --embeddings    # adds meaning-based search (pip install -e ".[embeddings]")

BM25 keyword search on the English translation, summary and topics. With
--embeddings it mixes in cosine similarity from a small sentence-transformers
model, so "save wheat" also finds "eat less bread".
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from posters import config
from posters.extract import load_records
from posters.io import read_jsonl

STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with you "
    "your our we us".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def document(pid: str, rec: dict, meta: dict | None) -> str:
    meta = meta or {}
    parts = [
        rec.get("title", ""),
        rec.get("english_translation", ""),
        rec.get("summary", ""),
        " ".join(rec.get("topics", [])),
        (rec.get("poster_type") or "").replace("_", " "),
        rec.get("country") or "",
        str(rec.get("year") or ""),
        rec.get("issuer") or "",
        meta.get("title", ""),
        " ".join(meta.get("subjects", [])),
    ]
    return "\n".join(p for p in parts if p)


@dataclass
class Hit:
    id: str
    score: float
    title: str
    summary: str


class Index:
    def __init__(self, records: dict[str, dict], meta: dict[str, dict] | None = None, embeddings: bool = False):
        self.ids = sorted(records)
        self.records, self.meta = records, meta or {}
        self.docs = [document(i, records[i], self.meta.get(i)) for i in self.ids]
        self.toks = [tokens(d) for d in self.docs]
        self.avg_len = sum(map(len, self.toks)) / max(1, len(self.toks))
        self.df = Counter(t for doc in self.toks for t in set(doc))
        self.tf = [Counter(doc) for doc in self.toks]
        self.encoder = self.vectors = None
        if embeddings:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(config.EMBEDDING_MODEL)
            self.vectors = self.encoder.encode(self.docs, normalize_embeddings=True)

    def bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self.ids)
        scores = np.zeros(n)
        for q in set(tokens(query)):
            if q not in self.df:
                continue
            idf = math.log(1 + (n - self.df[q] + 0.5) / (self.df[q] + 0.5))
            for j, tf in enumerate(self.tf):
                f = tf.get(q, 0)
                if f:
                    scores[j] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(self.toks[j]) / self.avg_len))
        return scores

    def search(self, query: str, k: int = 8) -> list[Hit]:
        scores = self.bm25(query)
        if scores.max() > 0:
            scores = scores / scores.max()
        if self.vectors is not None:
            q = self.encoder.encode([query], normalize_embeddings=True)[0]
            scores = 0.5 * scores + 0.5 * (self.vectors @ q)
        order = np.argsort(-scores)[:k]
        return [
            Hit(
                self.ids[j],
                float(scores[j]),
                self.records[self.ids[j]].get("title", ""),
                self.records[self.ids[j]].get("summary", ""),
            )
            for j in order
            if scores[j] > 0
        ]


def load_index(embeddings: bool = False) -> Index:
    recs = load_records()
    if not recs:
        raise SystemExit("No extracted posters yet. Run python -m posters.extract first.")
    meta = {m["id"]: m for m in read_jsonl(config.METADATA_FILE)}
    return Index(recs, meta, embeddings)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--embeddings", action="store_true")
    a = p.parse_args(argv)
    for h in load_index(a.embeddings).search(a.query, a.k):
        print(f"{h.score:.2f}  [{h.id}]  {h.title}\n      {h.summary}")


if __name__ == "__main__":
    main()
