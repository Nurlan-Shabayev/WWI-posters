import json

import pandas as pd

from posters import baseline, config, evaluate, extract


def test_catalogue_helpers():
    assert evaluate.catalogue_country(["new york", "united states"]) == "united states"
    assert evaluate.catalogue_country(["paris", "london"]) is None  # two countries, no label
    assert evaluate.norm_country("England") == "united kingdom"
    assert evaluate.catalogue_language(["english"]) == "en"
    assert evaluate.catalogue_type(["liberty loans", "world war, 1914-1918"]) == "war_bonds"
    assert evaluate.catalogue_type(["red cross", "liberty loans"]) is None  # ambiguous
    assert evaluate.surnames(["flagg, james montgomery", "u.s. printing office"]) == {"flagg"}


def test_compare_counts_only_labelled_fields():
    meta = {
        "id": "1",
        "year": 1918,
        "languages": ["english"],
        "locations": ["chicago"],
        "contributors": [],
        "subjects": ["posters"],
    }
    rec = {"year": 1917, "language": "en", "country": "USA", "artist": None, "poster_type": "other"}
    row = evaluate.compare(meta, rec)
    assert row["year_exact"] is False and row["year_within_1"] is True
    assert row["language"] is True and row["country"] is True
    assert row["artist"] is None and row["poster_type"] is None


def test_end_to_end_report_with_baseline_and_hand_check(downloaded, fake_llm):
    extract.run(fake_llm)
    baseline.run(ocr=lambda path: "Buy bonds and help the war 1918 for you", classify=lambda t: "war_bonds")
    evaluate.make_hand_check(n=3)
    df = pd.read_csv(config.HAND_CHECK_FILE)
    df["transcription_ok"], df["translation_ok"], df["type_ok"] = 1, 1, [1, 0, 1]
    df.to_csv(config.HAND_CHECK_FILE, index=False)

    out = evaluate.run()
    g = out["gemini"]
    assert g["year_exact"] == {"accuracy": 1.0, "n": 4}
    assert g["language"]["accuracy"] == 1.0 and g["country"]["accuracy"] == 1.0
    assert g["artist"]["n"] == 2 and g["artist"]["accuracy"] == 1.0
    assert g["poster_type"]["accuracy"] == 1.0
    assert out["baseline"]["poster_type"]["accuracy"] == 0.25
    assert abs(out["hand_check"]["type_ok"]["share"] - 2 / 3) < 1e-9
    assert (config.FIGURE_DIR / "eval.png").exists()
    assert "Free baseline" in (config.REPORT_DIR / "eval.md").read_text()
    assert json.loads((config.REPORT_DIR / "eval.json").read_text())["usage"]["calls"] == 4


def test_impossible_years_are_dropped():
    rec = extract.clean_record({"year": 8, "year_evidence": "inferred", "title": "8. Kriegsanleihe"})
    assert rec["year"] is None and rec["year_evidence"] == "unknown"
    assert extract.clean_record({"year": 1917, "year_evidence": "printed"})["year"] == 1917
