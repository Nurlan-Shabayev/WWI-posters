"""Write the data files for the static demo in web/.

    python -m posters.site        # web/data/posters.json, qa.json, roleplays.json, stats.json

The page shows the images straight from the Library of Congress, so the repo
holds only the extracted text and fields.
"""

from __future__ import annotations

import argparse
import json

from posters import config
from posters.extract import load_records
from posters.io import read_jsonl

KEEP = [
    "title",
    "transcription",
    "language",
    "english_translation",
    "summary",
    "poster_type",
    "topics",
    "call_to_action",
    "issuer",
    "artist",
    "country",
    "year",
    "year_evidence",
    "legibility",
]


def build() -> dict:
    recs = load_records()
    meta = {m["id"]: m for m in read_jsonl(config.METADATA_FILE)}
    posters = []
    for pid in sorted(recs, key=lambda i: (recs[i].get("year") or 9999, i)):
        m = meta.get(pid, {})
        row = {"id": pid, **{k: recs[pid].get(k) for k in KEEP}}
        row.update(
            {
                "loc_url": m.get("url"),
                "image": m.get("image_url"),
                "thumb": m.get("thumb_url"),
                "catalogue_title": m.get("title"),
            }
        )
        posters.append(row)

    roleplays = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(config.ROLEPLAY_DIR.glob("*.json"))]
    qa = read_jsonl(config.QA_FILE)
    stats = {"posters": len(posters)}
    if (config.REPORT_DIR / "eval.json").exists():
        ev = json.loads((config.REPORT_DIR / "eval.json").read_text(encoding="utf-8"))
        stats["eval"] = {k: v for k, v in ev["gemini"].items() if v["n"]}
        stats["model"] = ", ".join(ev["usage"].get("models", []))

    config.WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, obj in [("posters", posters), ("roleplays", roleplays), ("qa", qa), ("stats", stats)]:
        (config.WEB_DATA_DIR / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    print(f"web/data: {len(posters)} posters, {len(roleplays)} role-plays, {len(qa)} answers")
    return {"posters": len(posters), "roleplays": len(roleplays), "qa": len(qa)}


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    build()


if __name__ == "__main__":
    main()
