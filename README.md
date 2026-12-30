# WWI posters

[![CI](https://github.com/Nurlan-Shabayev/WWI-posters/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurlan-Shabayev/WWI-posters/actions/workflows/ci.yml)

A pipeline that turns World War I posters from the Library of Congress into data you can search and ask questions about. Gemini reads each poster image and returns checked, structured fields: transcription, English translation, what the poster asks people to do, year, country, artist and more. The results are scored against the Library's own catalogue. On top of that sit a search, questions answered with sources, and conversations between two AI characters from the time, checked by a third agent for claims that are not on the poster.

Try it: [live demo on Hugging Face](https://huggingface.co/spaces/NurlanShabayev/WWI-posters).

<!-- RESULTS: filled in from reports/eval.md and reports/roleplay.md after the first full run -->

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
3. **Evaluate.** `posters.evaluate` compares the extracted year, language, country, artist and kind of poster with what librarians catalogued, independently of the model. Subject headings like "Liberty loans" or "Recruiting & enlistment" give the kind of poster. A random sample of 30 is checked by hand for transcription and translation, which have no catalogue label. `posters.baseline` runs the same scoring on free tools (Tesseract OCR, a year regex, BART zero-shot) to show what the vision model adds.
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

The free Gemini tier allows only a small number of requests a day per model. Every step that calls a model also runs on a local vision model through [Ollama](https://ollama.com), with no key and no limits. `qwen3-vl:4b` (3.3 GB) and `gemma3:4b` both fit a 4 GB GPU. It is slower and less accurate than Gemini, and the evaluation shows by how much.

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

Posters from the Library of Congress [World War I Posters](https://www.loc.gov/pictures/collection/wwipos/) collection, about 1,900 posters from 1914 to 1920, most of them American, French and British. The Library lists no known restrictions on publication for the collection. Images are not stored in this repo: `posters.loc` downloads them, and the demo shows them from loc.gov.

## Limitations

- Most posters are in English, so translation is tested on a smaller French, German and Italian part.
- The catalogue is a good but imperfect label set: a year can be the printing date rather than the campaign year, and subject headings do not always match one kind of poster. Fields are only scored where the catalogue has a clear value.
- The role-play is a way to explore a poster, not a historical source. The checker catches claims about the poster itself, not wrong claims about history in general.
- Results depend on the Gemini model version, which changes over time. The usage log records which model made each answer.

## License

MIT for the code. Poster images belong to the Library of Congress collection.
