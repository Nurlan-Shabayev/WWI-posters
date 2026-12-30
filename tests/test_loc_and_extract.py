import json

from conftest import POSTERS, FakeLocSession

from posters import config, extract, loc
from posters.io import read_jsonl
from posters.llm import FakeLLM, LLMError


def test_best_image_picks_largest_jpeg():
    urls = ["//x/a_150px.jpg#h=150&w=100", "//x/a.gif", "//x/av.jpg#h=1024&w=700", "//x/ar.jpg#h=640&w=430"]
    assert loc.best_image(urls) == "https://x/av.jpg"


def test_metadata_pages_and_skips_collections(root):
    session = FakeLocSession()
    records = loc.fetch_metadata(
        "https://www.loc.gov/photos/?fa=partof:world+war+i+posters", session=session, sleep=lambda s: None
    )
    assert [r["id"] for r in records] == [p[0] for p in POSTERS]
    assert all("fo=json" in u for u in session.calls)
    first = records[0]
    assert first["year"] == 1917 and first["contributors"] == ["flagg, james montgomery"]
    assert first["image_url"].endswith("v.jpg") and first["thumb_url"].endswith("r.jpg")


def test_limit_stops_early(root):
    records = loc.fetch_metadata("https://x/?q=1", limit=1, session=FakeLocSession(), sleep=lambda s: None)
    assert len(records) == 1


def test_images_survive_a_429(downloaded):
    assert len(list(config.IMAGE_DIR.glob("*.jpg"))) == len(POSTERS)


def test_extract_saves_records_and_resumes(downloaded, fake_llm):
    out = extract.run(fake_llm)
    assert out == {"done": 4, "failed": 0}
    rows = read_jsonl(config.EXTRACTED_FILE)
    assert {r["id"] for r in rows} == {p[0] for p in POSTERS}
    assert rows[2]["record"]["language"] == "fr"
    calls = fake_llm.calls
    extract.run(fake_llm)  # nothing left to do
    assert fake_llm.calls == calls


def test_failures_are_kept_and_retried(downloaded):
    def broken(prompt, schema, image):
        return "this is not json"

    out = extract.run(FakeLLM(broken), limit=2)
    assert out["failed"] == 2
    assert all("error" in r for r in read_jsonl(config.EXTRACTED_FILE))
    from conftest import fake_responder

    out = extract.run(FakeLLM(fake_responder), limit=2)
    assert out == {"done": 2, "failed": 0}
    assert len(read_jsonl(config.EXTRACTED_FILE)) == 2  # old failures replaced


def test_cache_and_usage_log(root):
    from conftest import fake_responder

    llm = FakeLLM(fake_responder, cache=True)
    a = llm.text("You are Mary, say hi", step="t")
    b = llm.text("You are Mary, say hi", step="t")
    assert a == b and llm.calls == 1
    log = [json.loads(x) for x in config.USAGE_FILE.read_text().splitlines()]
    assert [r["cached"] for r in log] == [False, True]


def test_retries_then_gives_up(root):
    class Flaky(FakeLLM):
        def _retryable(self, err):
            return isinstance(err, TimeoutError)

    state = {"n": 0}

    def responder(prompt, schema, image):
        state["n"] += 1
        if state["n"] < 3:
            raise TimeoutError
        return "ok"

    llm = Flaky(responder, sleep=lambda s: None)
    assert llm.text("hello") == "ok" and state["n"] == 3

    def never(prompt, schema, image):
        raise LLMError("bad request")

    try:
        Flaky(never, sleep=lambda s: None).text("x")
    except LLMError:
        pass
    else:
        raise AssertionError("should raise")


def test_403_stops_at_once(root):
    from conftest import FakeResponse

    class Refusing:
        calls = 0

        def get(self, url, timeout=None, headers=None):
            Refusing.calls += 1
            return FakeResponse(status=403, ctype="text/html")

    waited = []
    try:
        loc.fetch_metadata("https://x/?q", session=Refusing(), sleep=waited.append)
    except loc.Blocked as err:
        assert "GitHub" in str(err)
    else:
        raise AssertionError("should raise")
    assert Refusing.calls == 1 and waited == []


def test_records_from_saved_json(root, tmp_path):
    from conftest import POSTERS, loc_result

    page = tmp_path / "page1.json"
    page.write_text(json.dumps({"results": [loc_result(p) for p in POSTERS]}))
    records = loc.records_from_json([str(page)])
    assert [r["id"] for r in records] == [p[0] for p in POSTERS]


def test_daily_quota_stops_the_run(downloaded):
    from posters.llm import QuotaExhausted

    def quota(prompt, schema, image):
        raise QuotaExhausted("Daily request limit is used up")

    out = extract.run(FakeLLM(quota))
    assert out["done"] == 0 and out["failed"] == 0 and "Daily" in out["stopped"]
    assert read_jsonl(config.EXTRACTED_FILE) == []  # nothing saved as a failure
