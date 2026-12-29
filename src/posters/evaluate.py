"""How good is the extraction? Scored against the Library of Congress catalogue.

    python -m posters.evaluate                     # writes reports/eval.md, eval.json, figures/eval.png
    python -m posters.evaluate --make-hand-check   # 30 posters for you to check by hand

The catalogue was written by librarians, independently of the model, so it works
as a label set for the fields it shares with the extraction: year, artist,
country, language and (through subject headings) the kind of poster. Those
labels are not perfect, which the report says. Transcription and translation
quality have no catalogue label, so a small hand check covers them.
"""

from __future__ import annotations

import argparse
import json
import random
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from posters import config  # noqa: E402
from posters.extract import load_records  # noqa: E402
from posters.io import read_jsonl  # noqa: E402

LANGUAGES = {
    "english": "en",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "russian": "ru",
    "spanish": "es",
    "dutch": "nl",
    "flemish": "nl",
    "polish": "pl",
    "yiddish": "yi",
    "hungarian": "hu",
    "czech": "cs",
    "portuguese": "pt",
    "swedish": "sv",
    "hebrew": "he",
    "chinese": "zh",
    "japanese": "ja",
}

COUNTRY_ALIASES = {
    "usa": "united states",
    "u.s.": "united states",
    "united states of america": "united states",
    "england": "united kingdom",
    "great britain": "united kingdom",
    "britain": "united kingdom",
    "scotland": "united kingdom",
    "uk": "united kingdom",
    "germany": "germany",
    "austria-hungary": "austria",
    "russian empire": "russia",
}
CITIES = {
    "new york": "united states",
    "washington": "united states",
    "chicago": "united states",
    "philadelphia": "united states",
    "boston": "united states",
    "san francisco": "united states",
    "cleveland": "united states",
    "baltimore": "united states",
    "st. louis": "united states",
    "paris": "france",
    "lyon": "france",
    "london": "united kingdom",
    "berlin": "germany",
    "munich": "germany",
    "münchen": "germany",
    "vienna": "austria",
    "wien": "austria",
    "rome": "italy",
    "milan": "italy",
    "milano": "italy",
    "ottawa": "canada",
    "toronto": "canada",
    "montreal": "canada",
    "melbourne": "australia",
    "sydney": "australia",
    "petrograd": "russia",
    "moscow": "russia",
    "budapest": "hungary",
    "brussels": "belgium",
}
COUNTRIES = {
    "united states",
    "france",
    "united kingdom",
    "germany",
    "austria",
    "italy",
    "canada",
    "australia",
    "russia",
    "hungary",
    "belgium",
    "new zealand",
    "poland",
    "serbia",
    "czechoslovakia",
}
US_STATES = {
    "alabama",
    "california",
    "illinois",
    "massachusetts",
    "michigan",
    "minnesota",
    "missouri",
    "ohio",
    "pennsylvania",
    "new jersey",
    "texas",
    "maryland",
    "connecticut",
    "wisconsin",
    "indiana",
    "district of columbia",
    "virginia",
    "iowa",
    "oregon",
    "washington (state)",
    "new york (state)",
}

# Subject headings -> poster type. A poster gets a label only if exactly one type matches.
SUBJECT_RULES = {
    "recruitment": ["recruiting", "enlistment", "military service, voluntary", "conscription"],
    "war_bonds": [
        "liberty loan",
        "war bonds",
        "savings stamps",
        "thrift stamps",
        "war loans",
        "war finance",
        "victory loan",
        "bonds",
    ],
    "food_conservation": ["food", "rationing", "gardening", "victory gardens", "agricultur", "wheat", "sugar"],
    "relief_charity": [
        "red cross",
        "war relief",
        "relief",
        "charit",
        "refugees",
        "orphans",
        "fund raising",
        "young men's christian",
        "salvation army",
        "knights of columbus",
        "united war work",
    ],
    "war_work": ["war work", "shipbuilding", "industrial", "labor", "women--employment", "munitions", "fuel"],
}


def norm_country(text: str | None) -> str | None:
    if not text:
        return None
    t = text.strip().lower()
    t = COUNTRY_ALIASES.get(t, t)
    if t in COUNTRIES:
        return t
    for city, country in CITIES.items():
        if city in t:
            return country
    if t in US_STATES or t.endswith("(state)"):
        return "united states"
    return t


def catalogue_country(locations: list[str]) -> str | None:
    found = {c for c in (norm_country(x) for x in locations) if c in COUNTRIES}
    return found.pop() if len(found) == 1 else None


def catalogue_language(languages: list[str]) -> str | None:
    codes = {LANGUAGES.get(x.lower()) for x in languages} - {None}
    return codes.pop() if len(codes) == 1 else None


def catalogue_type(subjects: list[str]) -> str | None:
    text = " | ".join(subjects).lower()
    hits = [t for t, keys in SUBJECT_RULES.items() if any(k in text for k in keys)]
    return hits[0] if len(hits) == 1 else None


def surnames(contributors: list[str]) -> set[str]:
    """'flagg, james montgomery' -> {'flagg'}. Organisations (no comma) are skipped."""
    out = set()
    for c in contributors:
        if "," in c and not re.search(r"\b(company|co\.|inc|press|office|committee|board|printing)\b", c.lower()):
            out.add(c.split(",")[0].strip().lower())
    return out


def compare(meta: dict, rec: dict) -> dict:
    """One row: for each field, True/False when both sides have a value, None otherwise."""
    row = {"id": meta["id"]}
    y_cat, y_ext = meta.get("year"), rec.get("year")
    row["year_exact"] = None if not (y_cat and y_ext) else y_cat == y_ext
    row["year_within_1"] = None if not (y_cat and y_ext) else abs(y_cat - y_ext) <= 1
    row["year_given"] = y_ext is not None if y_cat else None

    lang = catalogue_language(meta.get("languages", []))
    row["language"] = None if not lang else (rec.get("language") or "").lower()[:2] == lang

    country = catalogue_country(meta.get("locations", []))
    row["country"] = None if not country else norm_country(rec.get("country")) == country

    names = surnames(meta.get("contributors", []))
    artist = (rec.get("artist") or "").lower()
    row["artist"] = None if not names else any(n in artist for n in names)

    ptype = catalogue_type(meta.get("subjects", []))
    row["poster_type"] = None if not ptype else rec.get("poster_type") == ptype
    row["catalogue_type"], row["predicted_type"] = ptype, rec.get("poster_type")
    return row


FIELDS = ["year_exact", "year_within_1", "year_given", "language", "country", "artist", "poster_type"]
LABELS = {
    "year_exact": "Year, exact",
    "year_within_1": "Year, within 1",
    "year_given": "Year found at all",
    "language": "Language",
    "country": "Country",
    "artist": "Artist",
    "poster_type": "Kind of poster",
}


def score(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {}
    for f in FIELDS:
        col = df[f].dropna() if f in df else pd.Series(dtype=bool)
        out[f] = {"accuracy": float(col.mean()) if len(col) else None, "n": int(len(col))}
    return out


def usage_summary() -> dict:
    log = read_jsonl(config.USAGE_FILE)
    real = [r for r in log if not r.get("cached")]
    ext = [r for r in real if r.get("step") == "extract"]
    return {
        "calls": len(real),
        "cached_calls": len(log) - len(real),
        "tokens_in": sum(r["tokens_in"] for r in real),
        "tokens_out": sum(r["tokens_out"] for r in real),
        "usd": round(sum(r.get("usd", 0) for r in real), 4),
        "extract_tokens_per_poster": round(sum(r["tokens_in"] + r["tokens_out"] for r in ext) / len(ext))
        if ext
        else None,
        "extract_seconds_per_poster": round(sum(r["seconds"] for r in ext) / len(ext), 1) if ext else None,
        "models": sorted({r["model"] for r in real}),
    }


def hand_check_summary() -> dict | None:
    if not config.HAND_CHECK_FILE.exists():
        return None
    df = pd.read_csv(config.HAND_CHECK_FILE)
    out = {}
    for col in ("transcription_ok", "translation_ok", "type_ok"):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        out[col] = {"share": float(vals.mean()) if len(vals) else None, "n": int(len(vals))}
    return out if any(v["n"] for v in out.values()) else None


def make_hand_check(n: int = 30, seed: int = config.RANDOM_STATE) -> None:
    recs = load_records()
    meta = {m["id"]: m for m in read_jsonl(config.METADATA_FILE)}
    ids = sorted(recs)
    random.Random(seed).shuffle(ids)
    rows = [
        {
            "id": i,
            "loc_url": meta.get(i, {}).get("url", ""),
            "title": recs[i]["title"],
            "poster_type": recs[i]["poster_type"],
            "transcription_ok": "",
            "translation_ok": "",
            "type_ok": "",
            "notes": "",
        }
        for i in ids[:n]
    ]
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(config.HAND_CHECK_FILE, index=False)
    print(f"saved {len(rows)} posters to {config.HAND_CHECK_FILE}")
    print("Open each loc_url, compare with data/processed/extracted.jsonl, and put 1 (right) or 0 (wrong)")
    print("in transcription_ok, translation_ok and type_ok. Then run python -m posters.evaluate again.")


def plot(results: dict, path) -> None:
    names = [f for f in FIELDS if results["gemini"][f]["accuracy"] is not None]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
    width = 0.38 if "baseline" in results else 0.6
    xs = range(len(names))
    ax.bar(
        [x - (width / 2 if "baseline" in results else 0) for x in xs],
        [results["gemini"][f]["accuracy"] for f in names],
        width,
        label="Gemini",
        color="#4C78A8",
    )
    if "baseline" in results:
        vals = [results["baseline"].get(f, {}).get("accuracy") or 0 for f in names]
        ax.bar([x + width / 2 for x in xs], vals, width, label="Tesseract + zero-shot", color="#BAB0AC")
    ax.set_xticks(list(xs), [LABELS[f] for f in names], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Agreement with catalogue")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Extracted fields vs the Library of Congress catalogue", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def write_markdown(results: dict) -> str:
    g, b = results["gemini"], results.get("baseline")
    lines = [
        "# Evaluation",
        "",
        f"Posters read: {results['n_posters']}. Labels come from the Library of Congress "
        "catalogue, so a field is only scored where the catalogue has a usable value.",
        "",
        "| Field | Gemini | " + ("Free baseline | " if b else "") + "Posters scored |",
        "|---|---|" + ("---|" if b else "") + "---|",
    ]
    for f in FIELDS:
        if g[f]["n"] == 0:
            continue
        cells = [LABELS[f], pct(g[f]["accuracy"])]
        if b:
            cells.append(pct(b[f]["accuracy"]) if b.get(f, {}).get("n") else "")
        cells.append(str(g[f]["n"]))
        lines.append("| " + " | ".join(cells) + " |")
    h = results.get("hand_check")
    if h:
        lines += ["", "Hand check (random sample, 1 = right):", ""]
        lines += [f"- {k.replace('_ok', '').capitalize()}: {pct(v['share'])} of {v['n']}" for k, v in h.items()]
    u = results["usage"]
    lines += [
        "",
        f"Model calls: {u['calls']} ({u['cached_calls']} answered from the cache). "
        f"Tokens: {u['tokens_in']:,} in, {u['tokens_out']:,} out" + (f", about ${u['usd']}" if u["usd"] else "") + ".",
    ]
    if u["extract_tokens_per_poster"]:
        lines.append(
            f"Reading one poster takes about {u['extract_tokens_per_poster']:,} tokens and "
            f"{u['extract_seconds_per_poster']} s."
        )
    if results.get("confusion"):
        lines += ["", "Kind of poster, catalogue (rows) vs Gemini (columns):", "", results["confusion"]]
    text = "\n".join(lines) + "\n"
    (config.REPORT_DIR / "eval.md").write_text(text, encoding="utf-8")
    return text


def run() -> dict:
    meta = {m["id"]: m for m in read_jsonl(config.METADATA_FILE)}
    recs = load_records()
    rows = [compare(meta[i], r) for i, r in recs.items() if i in meta]
    if not rows:
        raise SystemExit("Nothing to evaluate. Run python -m posters.extract first.")
    results = {"n_posters": len(rows), "gemini": score(rows), "usage": usage_summary()}

    base = {r["id"]: r for r in read_jsonl(config.BASELINE_FILE)}
    if base:
        brows = [compare(meta[i], base[i]) for i in recs if i in base and i in meta]
        results["baseline"] = score(brows)
    results["hand_check"] = hand_check_summary()

    df = pd.DataFrame(rows).dropna(subset=["catalogue_type"])
    if len(df):
        results["confusion"] = pd.crosstab(df["catalogue_type"], df["predicted_type"]).to_markdown()

    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot(results, config.FIGURE_DIR / "eval.png")
    (config.REPORT_DIR / "eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(write_markdown(results))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--make-hand-check", action="store_true")
    p.add_argument("--n", type=int, default=30)
    a = p.parse_args(argv)
    if a.make_hand_check:
        make_hand_check(a.n)
    else:
        run()


if __name__ == "__main__":
    main()
