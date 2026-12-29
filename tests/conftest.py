"""Fakes for loc.gov and Gemini, and generated poster images, so tests run offline."""

from __future__ import annotations

import json
import re
from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from posters import config
from posters.schema import Answer, Claim, FactCheck, Persona, Personas, PosterRecord, PosterType

POSTERS = [
    (
        "2002712001",
        "Enlist now",
        "Join the Navy. Enlist now! 1917",
        "recruitment",
        1917,
        "united states",
        "english",
        ["flagg, james montgomery"],
        ["recruiting & enlistment", "world war, 1914-1918"],
    ),
    (
        "2002712002",
        "Buy Liberty Bonds",
        "Buy Liberty Bonds. Fourth Liberty Loan 1918",
        "war_bonds",
        1918,
        "united states",
        "english",
        ["christy, howard chandler"],
        ["liberty loans", "world war, 1914-1918"],
    ),
    (
        "2002712003",
        "Mangez moins de pain",
        "Mangez moins de pain. Economisez le ble. 1917",
        "food_conservation",
        1917,
        "france",
        "french",
        [],
        ["food conservation", "world war, 1914-1918"],
    ),
    (
        "2002712004",
        "Red Cross",
        "Give to the Red Cross Christmas roll call 1918",
        "relief_charity",
        1918,
        "united states",
        "english",
        [],
        ["red cross", "war relief"],
    ),
]


def background(text: str) -> tuple[int, int, int]:
    i = next(k for k, p in enumerate(POSTERS) if p[2] == text)
    return (60 + 50 * i, 200, 160)  # one colour per poster, so the fake Gemini can tell them apart


def poster_image(text: str) -> bytes:
    img = Image.new("RGB", (300, 420), background(text))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(re.findall(r".{1,22}(?:\s|$)", text)):
        d.text((20, 40 + 30 * i), line.strip(), fill=(20, 20, 20))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def loc_result(p) -> dict:
    pid, title, text, _type, year, location, language, contributors, subjects = p
    base = f"https://tile.loc.gov/storage-services/service/pnp/cph/{pid}"
    return {
        "id": f"http://www.loc.gov/item/{pid}/",
        "url": f"https://www.loc.gov/item/{pid}/",
        "title": title,
        "date": str(year),
        "contributor": contributors,
        "location": [location],
        "subject": subjects,
        "language": [language],
        "original_format": ["photo, print, drawing"],
        "image_url": [f"{base}_150px.jpg#h=150&w=105", f"{base}r.jpg#h=640&w=450", f"{base}v.jpg#h=1024&w=720"],
        "item": {"created_published": [f"[Washington], {year}."]},
    }


class FakeResponse:
    def __init__(self, payload=None, content=b"", status=200, ctype="application/json"):
        self._payload, self.content, self.status_code = payload, content, status
        self.headers = {"content-type": ctype}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeLocSession:
    """Two pages of search results and an image for every poster. The first image request gets a 429."""

    def __init__(self):
        self.calls, self.throttled = [], False

    def get(self, url, timeout=None, headers=None):
        self.calls.append(url)
        if "tile.loc.gov" in url:
            if not self.throttled:
                self.throttled = True
                return FakeResponse(status=429, ctype="text/plain")
            pid = re.search(r"/(\d{10})v\.jpg", url).group(1)
            text = next(p[2] for p in POSTERS if p[0] == pid)
            return FakeResponse(content=poster_image(text), ctype="image/jpeg")
        page = 2 if "sp=2" in url else 1
        results = [loc_result(p) for p in (POSTERS[:2] if page == 1 else POSTERS[2:])]
        results.append({"id": "http://www.loc.gov/collections/x/", "original_format": ["collection"]})
        nxt = "https://www.loc.gov/photos/?fa=partof:world+war+i+posters&c=2&sp=2" if page == 1 else None
        return FakeResponse({"results": results, "pagination": {"of": len(POSTERS), "next": nxt}})


def fake_record(text: str) -> PosterRecord:
    p = next(p for p in POSTERS if p[2] == text)
    _, title, text, ptype, year, location, language, contributors, _ = p
    return PosterRecord(
        title=title,
        transcription=text,
        language="fr" if language == "french" else "en",
        english_translation=text if language == "english" else "Eat less bread. Save wheat. 1917",
        summary=f"A poster asking people to {title.lower()}.",
        poster_type=PosterType(ptype),
        topics=[ptype.replace("_", " ")],
        call_to_action=title,
        issuer=None,
        artist=contributors[0].split(",")[0].title() if contributors else None,
        country="France" if location == "france" else "United States",
        year=year,
        year_evidence="printed",
        legibility="clear",
    )


def fake_responder(prompt, schema, image):
    """Answers like Gemini would, but from the fixture table."""
    if schema is PosterRecord:
        corner = Image.open(BytesIO(image)).convert("RGB").getpixel((2, 2))
        text = min(POSTERS, key=lambda p: abs(background(p[2])[0] - corner[0]))[2]
        return fake_record(text)
    if schema is Personas:
        return Personas(
            first=Persona(
                name="Mary", age=34, role="factory worker", country="United States", viewpoint="Wants to help."
            ),
            second=Persona(name="Hans", age=40, role="baker", country="Germany", viewpoint="Doubts the message."),
        )
    if schema is FactCheck:
        return FactCheck(
            claims=[
                Claim(speaker="Mary", claim="The poster asks people to enlist", verdict="supported", note="Enlist now"),
                Claim(
                    speaker="Hans",
                    claim="It promises a bonus of 100 dollars",
                    verdict="not_in_poster",
                    note="No amount on the poster",
                ),
            ]
        )
    if schema is Answer:
        ids = re.findall(r"\[(\d{10})\]", prompt)
        return Answer(answer=f"See [{ids[0]}] and [9999999999].", cited_ids=[ids[0], "9999999999"])
    speaker = re.findall(r"You are (\w+)", prompt)
    return f"I am {speaker[0] if speaker else 'someone'} and I have read the poster."


@pytest.fixture()
def root(tmp_path, monkeypatch):
    old = config.ROOT
    config.set_root(tmp_path)
    yield tmp_path
    config.set_root(old)


@pytest.fixture()
def fake_llm():
    from posters.llm import FakeLLM

    return FakeLLM(fake_responder)


@pytest.fixture()
def downloaded(root):
    """Metadata and images for the four fixture posters."""
    from posters import loc

    records = loc.fetch_metadata(
        "https://www.loc.gov/photos/?fa=partof:world+war+i+posters", session=FakeLocSession(), sleep=lambda s: None
    )
    from posters.io import write_jsonl

    write_jsonl(config.METADATA_FILE, records)
    loc.download_images(records, session=FakeLocSession(), sleep=lambda s: None)
    return records


def dump(obj) -> str:
    return json.dumps(obj, indent=1)
