# WWI posters

[![CI](https://github.com/Nurlan-Shabayev/WWI-posters/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurlan-Shabayev/WWI-posters/actions/workflows/ci.yml)[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gemini](https://img.shields.io/badge/Gemini-API-8E75B2?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Ollama](https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Demo](https://img.shields.io/badge/demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/NurlanShabayev/WWI-posters)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A pipeline that turns World War I posters from the Library of Congress into data you can search and ask questions about. Gemini reads each poster image and returns checked, structured fields: transcription, English translation, what the poster asks people to do, year, country, artist and more. The results are scored against the Library's own catalogue. On top of that sit a search, questions answered with sources, and conversations between two AI characters from the time, checked by a third agent for claims that are not on the poster.

Try it: [live demo on Hugging Face](https://huggingface.co/spaces/NurlanShabayev/WWI-posters).

![Demo: poster grid](docs/app.png)

<p align="center">
  <img src="docs/poster.png" width="85%" alt="One poster with its fields and translation">
</p>
<p align="center">
  <img src="docs/conversation.png" width="60%" alt="A conversation about the poster between two people of the time">
</p>

## Results

200 posters, read with `gemini-3.5-flash-lite` on the free tier. 199 were read, and one was blocked by Gemini's recitation filter. The fields are scored against the Library of Congress catalogue, and only where the catalogue has a clear value.

| Field | Agreement with the catalogue | Posters scored |
|---|---|---|
| Language | 98% | 111 |
| Kind of poster | 88% | 85 |
| Country | 86% | 180 |
| Year, within one year | 98% | 46 |
| Year, exact | 76% | 46 |
| Artist | 47% | 78 |

- **Language and country** are close to the catalogue. The sample includes Canadian, French and Austrian posters, in English, French and German.
- **Year** is only filled in when it is printed on the poster or clearly implied, which is the case for 23% of them. Where it is given, it is within a year of the catalogue 98% of the time. A one-year gap is often the difference between a campaign year and a printing date.
- **Kind of poster** looks strong, but 67 of the 85 scored posters are recruitment posters, and those are almost always right. The small groups are weak: war work posters come out as food conservation (4 of 6), and relief posters as public notices (3 of 4).
- **Artist** is only filled in when a signature is visible. The catalogue often names artists whose signature is tiny, cut off or missing, so 47% is partly a limit of the photos.
- Reading one poster takes about 2,000 tokens. All 200, the questions and the conversations fit in one day of the free tier (500 requests).

**Conversations.** 10 role-plays of 6 turns each. The checker found 28 factual claims about the posters and flagged 1 as not on the poster. Opinions and feelings are not counted, since the characters are meant to disagree.

**Questions.** All five example answers cite only posters the model was shown, and none had a made-up citation to remove. One earlier question compared French and American posters. The model answered that its posters did not include American ones, which was true for this sample, instead of making a comparison up.

Full numbers: [`reports/eval.md`](reports/eval.md), [`reports/roleplay.md`](reports/roleplay.md).

![Evaluation](reports/figures/eval.png)

## How it works

```mermaid
flowchart LR
    A[loc.gov JSON API<br/>WWI Posters] --> B[Metadata and images<br/>rate limited, resumable]
    B --> C[Gemini vision<br/>schema-checked JSON]
    C --> D[Evaluate against<br/>catalogue + hand check]
    C --> E[Search<br/>BM25, optional embeddings]
    E --> F[Questions with<br/>checked citations]
    C --> G[Role-play<br/>two agents + fact checker]
    C --> H[Static demo<br/>Hugging Face Space]
    F --> H
    G --> H
```

1. **Download.** `posters.loc` pages through the loc.gov JSON API (no key needed), keeps the catalogue fields and saves the largest JPEG of each poster. It stays under the Library's limits (20 searches and 150 images a minute) and waits when it gets a 429.
2. **Read.** `posters.extract` sends each image to Gemini with a fixed schema (`posters.schema.PosterRecord`). The SDK forces JSON output, pydantic checks it, and a broken answer gets one repair attempt. Every call is cached on disk by a hash of the model, prompt and image, so a rerun costs nothing. Every call is logged with its tokens and time. Failed posters are saved with their error and retried next run.
3. **Evaluate.** `posters.evaluate` compares the extracted year, language, country, artist and kind of poster with what librarians catalogued, independently of the model. Subject headings like "Liberty loans" or "Recruiting & enlistment" give the kind of poster. Transcription and translation have no catalogue label, so `--make-hand-check` picks 30 random posters to check by hand. `posters.baseline` runs the same scoring on free tools (Tesseract OCR, a year regex, BART zero-shot) to show what the vision model adds.
4. **Search and ask.** `posters.search` is BM25 over the translations, summaries and topics, with optional sentence embeddings. `posters.ask` answers a question from the top posters only and removes any citation of a poster it was not shown.
5. **Role-play.** `posters.roleplay` creates two people of the time, for example someone the poster speaks to and someone with a different view, or characters you describe ("a German soldier", "a Belgian citizen"). They take turns, each as a separate call that sees only the poster, their own character and the conversation. A checker agent then lists every factual claim about the poster and marks it supported, not on the poster, or contradicting it.
6. **Demo.** `posters.site` writes small JSON files for `web/index.html`, a static page with search, filters, the answers and the conversations. Images load straight from the Library of Congress. GitHub Actions deploys `web/` to the Hugging Face Space.

## Design choices

| Problem | What the repo does |
|---|---|
| Model answers can be malformed or invent fields | Fixed schema with enums, JSON mode, pydantic validation, one repair attempt |
| Reruns and debugging cost money | Disk cache keyed by model, prompt and image hash |
| Free-tier and archive rate limits | Requests-per-minute setting, exponential back-off on 429 and 5xx, resumable runs |
| "Looks right" is not a measurement | Scored against an independent label set (the catalogue) plus a hand check |
| Is the expensive model worth it? | Same scoring on a free OCR and zero-shot baseline |
| Answers can cite sources that do not exist | Only retrieved posters can be cited, others are removed and counted |
| Role-play characters invent facts | A separate checker agent marks each claim against the printed text |
| Keys leak into notebooks | Keys only from environment variables, `.env` ignored by git |
| Free API tiers have daily limits | Same pipeline on a local model through Ollama, switched with `--provider` |
| A daily limit is not a passing error | Daily-quota answers stop the run at once and say when it resets, no wasted retries |

## Quick start

You need Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
pip install -e ".[dev]"
export GEMINI_API_KEY=...                       # PowerShell: $env:GEMINI_API_KEY="..."

python -m posters.loc --probe                   # check the search still works
python -m posters.loc --limit 200               # metadata and images, about 3 minutes
python -m posters.extract --limit 200 --rpm 10  # read the posters with Gemini
python -m posters.evaluate                      # reports/eval.md
python -m posters.evaluate --make-hand-check    # optional: 30 posters to check by hand
python -m posters.ask --examples                # answer the demo questions
python -m posters.roleplay --sample 10          # ten conversations with fact checks
python -m posters.site                          # data for the demo page
cd web && python -m http.server 8000            # http://127.0.0.1:8000
```

If loc.gov answers 403 to scripts from your network (it can, while your browser still works), run the download on GitHub instead: **Actions > Download posters > Run workflow**. When it finishes, download `posters-data` from the run page and unzip it into `data/raw/`. Then continue from `posters.extract`.

### Run it locally, free and without limits

The free Gemini tier allows only a small number of requests a day per model. Every step that calls a model also runs on a local vision model through [Ollama](https://ollama.com), with no key and no limits. `qwen3-vl:4b` (3.3 GB) and `gemma3:4b` both fit a 4 GB GPU. It is much slower on a small GPU and usually less accurate than Gemini. Running `posters.evaluate` on its results shows by how much.

```bash
ollama pull qwen3-vl:4b
python -m posters.extract --provider ollama --limit 200
python -m posters.ask --examples --provider ollama
python -m posters.roleplay --sample 10 --provider ollama
```

Or set `LLM_PROVIDER=ollama` once. Answers are cached per model, so you can run both providers and compare them.

One conversation on a poster you pick, with your own characters:

```bash
python -m posters.roleplay --id 2002712001 --first "a German soldier" --second "a Belgian citizen"
```

The free baseline needs the Tesseract program as well (`pip install -e ".[baseline]"`, then `python -m posters.baseline`). `make all` runs the main chain. Model names change often: set `GEMINI_MODEL` to any current Gemini model that accepts images.

Tests run offline with a fake loc.gov and a fake Gemini: `pytest -q`.

## Project layout

```
src/posters/
  config.py      paths and settings, all from one root folder
  loc.py         loc.gov API client: paging, rate limits, image download
  schema.py      what the model must return (pydantic)
  llm.py         Gemini and Ollama: JSON mode, retries, disk cache, usage log, fake for tests
  extract.py     read every poster, resumable
  evaluate.py    score against the catalogue, hand check, cost summary
  baseline.py    Tesseract + zero-shot baseline
  search.py      BM25 and optional embeddings
  ask.py         questions with checked citations
  roleplay.py    personas, turns, fact checker
  site.py        data files for the demo
web/             static demo, deployed as the Hugging Face Space
scripts/deploy_space.py  upload web/ to Hugging Face
tests/           unit tests and an end-to-end run with fakes
```

## Data

Posters from the Library of Congress [World War I Posters](https://www.loc.gov/pictures/collection/wwipos/) collection, 1,867 posters from 1914 to 1920, from the United States, Canada and Europe. The Library lists no known restrictions on publication for the collection. Images are not stored in this repo: `posters.loc` downloads them, and the demo shows them from loc.gov.

## Limitations

- The 200 posters are the first 200 in the Library's search order, not a random sample, so recruitment posters are over-represented. `--limit 0` downloads all 1,867.
- Translation quality has no catalogue label. The hand check (`python -m posters.evaluate --make-hand-check`) covers it, but it has not been filled in yet.
- One poster was blocked by Gemini's recitation filter, which stops answers that repeat text found word for word elsewhere.
- Most posters are in English, so translation is tested on a smaller French and German part.
- The catalogue is a good but imperfect label set: a year can be the printing date rather than the campaign year, and subject headings do not always match one kind of poster. Fields are only scored where the catalogue has a clear value.
- The role-play is a way to explore a poster, not a historical source. The checker catches claims about the poster itself, not wrong claims about history in general.
- Results depend on the Gemini model version, which changes over time. The usage log records which model made each answer.

## License

MIT for the code. Poster images belong to the Library of Congress collection.
