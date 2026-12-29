.PHONY: install probe download extract baseline evaluate hand-check ask roleplay site web deploy test lint all

LIMIT ?= 200

install:
	pip install -e ".[dev]"

probe:
	python -m posters.loc --probe

download:
	python -m posters.loc --limit $(LIMIT)

extract:
	python -m posters.extract --limit $(LIMIT)

baseline:
	pip install -e ".[baseline]"
	python -m posters.baseline --limit $(LIMIT)

evaluate:
	python -m posters.evaluate

hand-check:
	python -m posters.evaluate --make-hand-check

ask:
	python -m posters.ask --examples

roleplay:
	python -m posters.roleplay --sample 10

site:
	python -m posters.site

all: download extract evaluate ask roleplay site

web:
	cd web && python -m http.server 8000

deploy:
	python scripts/deploy_space.py

test:
	pytest -q

lint:
	ruff check .
