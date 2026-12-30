import json

from posters import ask, config, extract, roleplay
from posters.search import Index, load_index


def test_bm25_ranks_the_matching_poster_first():
    recs = {
        "a": {"title": "Enlist", "english_translation": "Join the navy now", "summary": "", "topics": ["navy"]},
        "b": {"title": "Bonds", "english_translation": "Buy liberty bonds", "summary": "", "topics": ["bonds"]},
        "c": {"title": "Food", "english_translation": "Eat less bread, save wheat", "summary": "", "topics": []},
    }
    idx = Index(recs)
    assert idx.search("liberty bonds")[0].id == "b"
    assert idx.search("wheat")[0].id == "c"
    assert idx.search("zeppelin") == []


def test_ask_removes_citations_to_posters_not_shown(downloaded, fake_llm):
    extract.run(fake_llm)
    out = ask.ask("Which posters are about bonds?", load_index(), fake_llm)
    assert out["retrieved"][0] == "2002712002"
    assert out["dropped_ids"] == ["9999999999"]
    assert "9999999999" not in out["answer"]
    assert out["answer"].endswith("].")  # no dangling "and" left behind
    assert out["cited_ids"] and set(out["cited_ids"]) <= set(out["retrieved"])


def test_roleplay_turns_alternate_and_get_checked(downloaded, fake_llm):
    extract.run(fake_llm)
    recs = extract.load_records()
    r = roleplay.roleplay(fake_llm, "2002712001", recs["2002712001"], turns=4)
    assert [t["speaker"] for t in r["turns"]] == ["Mary", "Hans", "Mary", "Hans"]
    assert r["turns"][1]["text"].startswith("I am Hans")
    assert r["claims"] == 2 and r["flagged"] == 1 and r["supported_share"] == 0.5
    roleplay.save(r)
    s = roleplay.summarise()
    assert s == {"conversations": 1, "claims": 2, "flagged": 1, "supported_share": 0.5}
    assert json.loads((config.ROLEPLAY_DIR / "2002712001.json").read_text())["personas"][0]["name"] == "Mary"


def test_custom_personas_reach_the_prompt(downloaded, fake_llm):
    extract.run(fake_llm)
    seen = []
    original = fake_llm.responder

    def spy(prompt, schema, image):
        seen.append(prompt)
        return original(prompt, schema, image)

    fake_llm.responder = spy
    recs = extract.load_records()
    roleplay.roleplay(
        fake_llm, "2002712003", recs["2002712003"], turns=2, first="a German soldier", second="a Belgian citizen"
    )
    assert "a German soldier" in seen[0] and "a Belgian citizen" in seen[0]


def test_site_data(downloaded, fake_llm):
    from posters import site

    extract.run(fake_llm)
    roleplay.save(roleplay.roleplay(fake_llm, "2002712001", extract.load_records()["2002712001"], turns=2))
    out = site.build()
    assert out == {"posters": 4, "roleplays": 1, "qa": 0}
    posters = json.loads((config.WEB_DATA_DIR / "posters.json").read_text())
    assert posters[0]["year"] == 1917 and posters[0]["image"].startswith("https://tile.loc.gov")


def test_grouped_citations_are_split():
    assert ask.split_citations("Women [111, 222; 333] and men [444].") == "Women [111] [222] [333] and men [444]."
