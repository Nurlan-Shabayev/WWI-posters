"""A free baseline without an API: Tesseract OCR, a year regex and a zero-shot classifier.

    pip install -e ".[baseline]"        # plus the Tesseract program itself
    python -m posters.baseline

This is roughly what the first version of the idea used (BART zero-shot on
translated text). It shows how much the vision model adds.
Tesseract: Windows installer at https://github.com/UB-Mannheim/tesseract/wiki,
Linux `apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-deu`.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable

from PIL import Image

from posters import config
from posters.io import read_jsonl, write_jsonl
from posters.schema import POSTER_TYPE_HELP

ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
STOPWORDS = {
    "en": {"the", "and", "you", "your", "for", "will", "our", "buy", "help", "with", "this", "are", "war"},
    "fr": {"le", "la", "les", "des", "et", "pour", "vous", "est", "une", "du", "aux", "nous"},
    "de": {"der", "die", "das", "und", "für", "sie", "ist", "ein", "eine", "zur", "den", "wir"},
    "it": {"il", "la", "per", "che", "una", "del", "della", "gli", "con", "sono"},
}


def tesseract_ocr(path) -> str:
    import pytesseract

    langs = [lang for lang in ("eng", "fra", "deu", "ita") if lang in set(pytesseract.get_languages(config=""))]
    return pytesseract.image_to_string(Image.open(path), lang="+".join(langs) or "eng")


def guess_language(text: str) -> str | None:
    words = re.findall(r"[a-zàâäéèêëïîôöùûüçß]+", text.lower())
    scores = {lang: sum(w in sw for w in words) for lang, sw in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else None


def guess_year(text: str) -> int | None:
    years = [int(y) for y in re.findall(r"\b(191[4-9]|1920)\b", text)]
    return max(set(years), key=years.count) if years else None


def zero_shot_classifier() -> Callable[[str], str]:
    from transformers import pipeline

    clf = pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)
    labels = {f"{k.replace('_', ' ')}: {v}": k for k, v in POSTER_TYPE_HELP.items()}

    def classify(text: str) -> str:
        if len(text.strip()) < 10:
            return "other"
        return labels[clf(text[:2000], candidate_labels=list(labels))["labels"][0]]

    return classify


def run(ocr: Callable = tesseract_ocr, classify: Callable[[str], str] | None = None, limit: int | None = None):
    meta = [m for m in read_jsonl(config.METADATA_FILE) if (config.IMAGE_DIR / f"{m['id']}.jpg").exists()]
    meta = meta[:limit] if limit else meta
    classify = classify or zero_shot_classifier()
    rows = []
    for i, m in enumerate(meta, 1):
        text = ocr(config.IMAGE_DIR / f"{m['id']}.jpg")
        rows.append(
            {
                "id": m["id"],
                "transcription": text,
                "language": guess_language(text),
                "year": guess_year(text),
                "poster_type": classify(text),
                "artist": None,
                "country": None,
            }
        )
        if i % 25 == 0:
            print(f"  {i}/{len(meta)}")
    write_jsonl(config.BASELINE_FILE, rows)
    print(f"saved {len(rows)} baseline rows to {config.BASELINE_FILE}")
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None)
    run(limit=p.parse_args(argv).limit)


if __name__ == "__main__":
    main()
