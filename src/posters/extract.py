"""Read every poster with Gemini and save the fields as JSON Lines.

    python -m posters.extract --limit 200 --rpm 10

Posters that are already in data/processed/extracted.jsonl are skipped, so the
command can be stopped and started again. Failures are saved with their error
and retried on the next run.
"""

from __future__ import annotations

import argparse
import time
from io import BytesIO

from PIL import Image

from posters import config
from posters.io import append_jsonl, read_jsonl, write_jsonl
from posters.llm import LLM, LLMError, QuotaExhausted, add_provider_args, default_llm, llm_from_args
from posters.schema import POSTER_TYPE_HELP, PosterRecord

SYSTEM = (
    "You are an archivist who reads historical posters. You transcribe exactly what is printed, "
    "translate faithfully, and never invent text that is not on the poster. If something is unreadable, "
    "write [illegible]. If a field is not on the poster, use null or an empty list."
)

PROMPT = """Read this World War I era poster and fill in every field.

- transcription: every readable word, in the original language and spelling, top to bottom.
- english_translation: a faithful translation. If the poster is in English, repeat the transcription.
- poster_type, one of:
{types}
- year: only if printed on the poster or clearly implied by an event or campaign named on it.
  Set year_evidence to "printed", "inferred" or "unknown".
- artist: only if a signature or printed name is visible.
- Do not use outside knowledge about this specific poster. Only what you can see."""


def prompt() -> str:
    return PROMPT.format(types="\n".join(f"  {k}: {v}" for k, v in POSTER_TYPE_HELP.items()))


def image_bytes(path, max_side: int = 1600) -> bytes:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def extract_one(llm: LLM, poster_id: str) -> PosterRecord:
    data = image_bytes(config.IMAGE_DIR / f"{poster_id}.jpg", llm.image_side)
    return llm.json(prompt(), PosterRecord, image=data, system=SYSTEM, step="extract", ref=poster_id)


def run(llm: LLM | None = None, limit: int | None = None, ids: list[str] | None = None) -> dict:
    meta = read_jsonl(config.METADATA_FILE)
    if ids:
        meta = [m for m in meta if m["id"] in set(ids)]
    meta = [m for m in meta if (config.IMAGE_DIR / f"{m['id']}.jpg").exists()]
    if limit:
        meta = meta[:limit]

    previous = {r["id"]: r for r in read_jsonl(config.EXTRACTED_FILE)}
    done = {k for k, r in previous.items() if r.get("record")}
    todo = [m for m in meta if m["id"] not in done]
    print(f"{len(meta)} posters, {len(done & {m['id'] for m in meta})} already done, {len(todo)} to read")
    if not todo:
        return {"done": len(done), "failed": 0}

    llm = llm or default_llm()
    # keep successful rows, drop old failures that will be retried now
    write_jsonl(config.EXTRACTED_FILE, [r for r in previous.values() if r.get("record")])
    failed = 0
    t0 = time.time()
    for i, m in enumerate(todo, 1):
        row = {"id": m["id"], "model": llm.model}
        try:
            row["record"] = clean_record(extract_one(llm, m["id"]).model_dump(mode="json"))
        except QuotaExhausted as err:
            print(f"stopped after {i - 1} posters: {err}")
            return {"done": len(done) + i - 1 - failed, "failed": failed, "stopped": str(err)}
        except (LLMError, OSError, ValueError) as err:
            row["error"] = str(err)[:500]
            failed += 1
        append_jsonl(config.EXTRACTED_FILE, row)
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} read, {failed} failed, {time.time() - t0:.0f} s")
    return {"done": len(done) + len(todo) - failed, "failed": failed}


YEARS = range(1890, 1931)


def clean_record(rec: dict) -> dict:
    """Fix answers the schema allows but that cannot be right, like '8' for 'the 8th war loan'."""
    rec = dict(rec)
    if rec.get("year") is not None and rec["year"] not in YEARS:
        rec["year"], rec["year_evidence"] = None, "unknown"
    return rec


def load_records() -> dict[str, dict]:
    """id -> extracted record, successful rows only, cleaned."""
    return {r["id"]: clean_record(r["record"]) for r in read_jsonl(config.EXTRACTED_FILE) if r.get("record")}


def models_used() -> list[str]:
    """The models that made the saved records (not every model ever tried)."""
    return sorted({r.get("model", "?") for r in read_jsonl(config.EXTRACTED_FILE) if r.get("record")})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--id", action="append", dest="ids", help="only this poster id (repeatable)")
    add_provider_args(p)
    a = p.parse_args(argv)
    llm = llm_from_args(a)
    out = run(llm, a.limit, a.ids)
    if "stopped" not in out:
        print(f"done: {out['done']} posters read, {out['failed']} failed (run again to retry them)")


if __name__ == "__main__":
    main()
