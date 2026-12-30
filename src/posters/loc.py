"""Download poster records and images from the Library of Congress.

    python -m posters.loc --probe              # show what the search returns, download nothing
    python -m posters.loc --limit 200          # metadata and images for 200 posters

The loc.gov JSON API needs no key. It allows 20 search requests and 150 image
requests a minute, and blocks you for an hour above that, so this waits
between requests and backs off on 429 answers.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from io import BytesIO
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests
from PIL import Image

from posters import config
from posters.io import read_jsonl, write_jsonl

USER_AGENT = "wwi-posters-ai (https://github.com/Nurlan-Shabayev/WWI-posters)"
SEARCH_PAUSE = 3.5  # seconds between search pages, under 20 a minute
IMAGE_PAUSE = 0.5  # seconds between images, under 150 a minute


class RateLimited(RuntimeError):
    pass


class Blocked(RuntimeError):
    pass


BLOCKED_HELP = (
    "loc.gov answered 403 (refused). It sometimes refuses scripts from some networks while browsers still work. "
    "Waiting does not help. Run the download on GitHub instead: Actions > Download posters > Run workflow "
    "(see the README), or save the search pages from your browser and use --from-json."
)


def with_params(url: str, **params) -> str:
    parts = urlparse(url)
    query = dict(parse_qsl(parts.query))
    query.update({k: str(v) for k, v in params.items()})
    return urlunparse(parts._replace(query=urlencode(query)))


def get(session: requests.Session, url: str, sleep: Callable[[float], None], tries: int = 4) -> requests.Response:
    """GET with a polite back-off on 429, 503 and CAPTCHA pages."""
    wait = 60.0
    for attempt in range(tries):
        r = session.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
        if r.status_code == 403:
            raise Blocked(BLOCKED_HELP)
        captcha = "json" in url and r.headers.get("content-type", "").startswith("text/html")
        if r.status_code in (429, 503) or captcha:
            if attempt == tries - 1:
                raise RateLimited(f"{url} kept answering {r.status_code}. Wait an hour and try again.")
            print(f"  loc.gov asked us to slow down ({r.status_code}), waiting {wait:.0f} s")
            sleep(wait)
            wait *= 2
            continue
        r.raise_for_status()
        return r
    raise AssertionError("unreachable")


def best_image(urls: list[str], max_side: int | None = None) -> str | None:
    """The largest JPEG among the listed renditions, optionally no taller or wider than max_side.
    Sizes are in the '#h=..&w=..' suffix."""
    best, best_area = None, -1
    for u in urls or []:
        path, _, frag = u.partition("#")
        if not path.lower().endswith((".jpg", ".jpeg")):
            continue
        size = dict(parse_qsl(frag))
        h, w = int(size.get("h", 0)), int(size.get("w", 0))
        if max_side and max(h, w) > max_side:
            continue
        if h * w > best_area:
            best, best_area = path, h * w
    return fix_scheme(best)


def fix_scheme(url: str | None) -> str | None:
    return "https:" + url if url and url.startswith("//") else url


def as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def year_from(text: str | None) -> int | None:
    m = re.search(r"\b(19[01]\d|192\d)\b", text or "")
    return int(m.group(1)) if m else None


def loc_id(result: dict) -> str:
    """'http://www.loc.gov/item/2002722345/' -> '2002722345'."""
    url = result.get("id") or result.get("url") or ""
    parts = [p for p in urlparse(url).path.split("/") if p]
    return parts[-1] if parts else re.sub(r"\W+", "_", url)


def parse_record(result: dict) -> dict | None:
    """Keep the catalogue fields we use later, in plain form. None if there is no image."""
    image = best_image(as_list(result.get("image_url")))
    if not image:
        return None
    item = result.get("item") or {}
    created = " ".join(as_list(item.get("created_published")) + as_list(result.get("date")))
    return {
        "id": loc_id(result),
        "title": result.get("title", ""),
        "url": (result.get("url") or result.get("id") or "").replace("http://", "https://"),
        "image_url": image,
        "thumb_url": fix_scheme(best_image(as_list(result.get("image_url")), max_side=700) or image),
        "year": year_from(result.get("date")) or year_from(created),
        "date": result.get("date"),
        "contributors": as_list(result.get("contributor")) or as_list(item.get("contributor_names")),
        "locations": as_list(result.get("location")),
        "subjects": as_list(result.get("subject")) or as_list(item.get("subjects")),
        "languages": as_list(result.get("language")),
        "description": " ".join(as_list(result.get("description"))),
        "notes": " ".join(as_list(item.get("notes"))),
        "created_published": created.strip(),
    }


def fetch_metadata(
    url: str = config.LOC_SEARCH_URL,
    limit: int | None = None,
    per_page: int = 100,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    session = session or requests.Session()
    records, seen = [], set()
    page_url = with_params(url, fo="json", c=per_page, at="results,pagination")
    while page_url:
        data = get(session, page_url, sleep).json()
        results = data.get("results", [])
        for res in results:
            fmt = " ".join(as_list(res.get("original_format"))).lower()
            if "collection" in fmt or "web page" in fmt:
                continue
            rec = parse_record(res)
            if rec and rec["id"] not in seen:
                seen.add(rec["id"])
                records.append(rec)
        total = (data.get("pagination") or {}).get("of")
        print(f"  {len(records)} posters with images" + (f" (search has {total} results)" if total else ""))
        if limit and len(records) >= limit:
            return records[:limit]
        page_url = (data.get("pagination") or {}).get("next")
        if page_url:
            page_url = with_params(page_url, fo="json", at="results,pagination")
            sleep(SEARCH_PAUSE)
    return records


def records_from_json(paths: list[str]) -> list[dict]:
    """Search pages saved from a browser (add &fo=json&c=100&sp=1, 2, ... to the address and save each page)."""
    records, seen = [], set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for res in data.get("results", []):
            fmt = " ".join(as_list(res.get("original_format"))).lower()
            if "collection" in fmt or "web page" in fmt:
                continue
            rec = parse_record(res)
            if rec and rec["id"] not in seen:
                seen.add(rec["id"])
                records.append(rec)
    return records


def download_images(
    records: list[dict],
    max_side: int = 1600,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Save each poster as data/raw/images/<id>.jpg, shrunk so the long side is at most max_side."""
    session = session or requests.Session()
    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    new = 0
    for i, rec in enumerate(records, 1):
        path = config.IMAGE_DIR / f"{rec['id']}.jpg"
        if path.exists():
            continue
        r = get(session, rec["image_url"], sleep)
        img = Image.open(BytesIO(r.content)).convert("RGB")
        img.thumbnail((max_side, max_side))
        img.save(path, quality=90)
        new += 1
        if i % 25 == 0:
            print(f"  images: {i}/{len(records)}")
        sleep(IMAGE_PAUSE)
    return new


def probe(url: str, session: requests.Session | None = None) -> dict:
    """One small request, to check the search address still works."""
    session = session or requests.Session()
    data = get(session, with_params(url, fo="json", c=3, at="results,pagination"), time.sleep).json()
    results = data.get("results", [])
    print("pagination:", json.dumps(data.get("pagination"), indent=1)[:600])
    if results:
        print("first result keys:", sorted(results[0]))
        print("parsed:", json.dumps(parse_record(results[0]), indent=1, ensure_ascii=False)[:1500])
    else:
        print("No results. Check the address in a browser, or pass another one with --url.")
    return data


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=config.LOC_SEARCH_URL, help="loc.gov search address")
    p.add_argument("--limit", type=int, default=200, help="number of posters (0 for all)")
    p.add_argument("--probe", action="store_true", help="show the first results and stop")
    p.add_argument("--no-images", action="store_true", help="metadata only")
    p.add_argument("--from-json", nargs="+", metavar="FILE", help="use search pages saved from a browser")
    a = p.parse_args(argv)
    try:
        if a.probe:
            probe(a.url)
            return
        old = {r["id"]: r for r in read_jsonl(config.METADATA_FILE)}
        records = records_from_json(a.from_json) if a.from_json else fetch_metadata(a.url, a.limit or None)
        if a.limit:
            records = records[: a.limit]
    except Blocked as err:
        raise SystemExit(str(err)) from None
    if not records:
        raise SystemExit("No posters found. Run with --probe to see what the search returns.")
    for r in records:
        old[r["id"]] = r
    n = write_jsonl(config.METADATA_FILE, list(old.values()))
    print(f"saved {n} records to {config.METADATA_FILE}")
    if not a.no_images:
        try:
            new = download_images(records)
        except Blocked as err:
            raise SystemExit(str(err)) from None
        print(f"downloaded {new} new images to {config.IMAGE_DIR}")


if __name__ == "__main__":
    main()
