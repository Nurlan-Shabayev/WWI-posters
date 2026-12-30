"""Paths and settings. Everything lives under one root folder, so tests can point it elsewhere."""

from __future__ import annotations

import os
from pathlib import Path

# Library of Congress search for the World War I Posters collection.
# Override with --url or LOC_SEARCH_URL if the Library changes its addresses.
LOC_SEARCH_URL = os.environ.get(
    "LOC_SEARCH_URL",
    "https://www.loc.gov/collections/world-war-i-posters/",
)

# "gemini" (API, needs GEMINI_API_KEY) or "ollama" (local, free, no limits)
PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")

# Gemini model names change often. See https://ai.google.dev/gemini-api/docs/models
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

# Local models through Ollama (https://ollama.com). qwen3-vl:4b and gemma3:4b fit a 4 GB GPU.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3-vl:4b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# USD per million tokens, only used for the cost report. Fill in from the pricing page.
PRICE_IN = float(os.environ.get("GEMINI_PRICE_IN", "0"))
PRICE_OUT = float(os.environ.get("GEMINI_PRICE_OUT", "0"))

RANDOM_STATE = 42


def set_root(root: str | Path) -> None:
    global ROOT, RAW_DIR, IMAGE_DIR, METADATA_FILE, PROCESSED_DIR, EXTRACTED_FILE, BASELINE_FILE
    global ROLEPLAY_DIR, QA_FILE, CACHE_DIR, LOG_DIR, USAGE_FILE, EVAL_DIR, HAND_CHECK_FILE
    global REPORT_DIR, FIGURE_DIR, WEB_DIR, WEB_DATA_DIR
    ROOT = Path(root).resolve()
    RAW_DIR = ROOT / "data" / "raw"
    IMAGE_DIR = RAW_DIR / "images"
    METADATA_FILE = RAW_DIR / "metadata.jsonl"
    PROCESSED_DIR = ROOT / "data" / "processed"
    EXTRACTED_FILE = PROCESSED_DIR / "extracted.jsonl"
    BASELINE_FILE = PROCESSED_DIR / "baseline.jsonl"
    ROLEPLAY_DIR = PROCESSED_DIR / "roleplays"
    QA_FILE = PROCESSED_DIR / "qa.jsonl"
    CACHE_DIR = ROOT / "data" / "cache"
    LOG_DIR = ROOT / "data" / "logs"
    USAGE_FILE = LOG_DIR / "usage.jsonl"
    EVAL_DIR = ROOT / "data" / "eval"
    HAND_CHECK_FILE = EVAL_DIR / "hand_check.csv"
    REPORT_DIR = ROOT / "reports"
    FIGURE_DIR = REPORT_DIR / "figures"
    WEB_DIR = ROOT / "web"
    WEB_DATA_DIR = WEB_DIR / "data"


set_root(os.environ.get("POSTERS_ROOT", Path(__file__).resolve().parents[2]))
