"""Upload the web/ folder to the Hugging Face Space.

    HF_TOKEN=... python scripts/deploy_space.py

GitHub Actions runs this on every push that changes web/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
SPACE = os.environ.get("HF_SPACE", "NurlanShabayev/wwi-posters-ai")


def files_to_upload() -> list[str]:
    return sorted(
        str(p.relative_to(WEB)).replace("\\", "/")
        for p in WEB.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )


def check() -> None:
    data = WEB / "data" / "posters.json"
    if not data.exists():
        sys.exit("web/data/posters.json is missing. Run python -m posters.site first.")
    print(f"data: {len(json.loads(data.read_text(encoding='utf-8')))} posters")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="list the files without uploading")
    a = p.parse_args(argv)

    check()
    files = files_to_upload()
    print(f"{'would upload' if a.dry_run else 'uploading'} to spaces/{SPACE}:", *files, sep="\n  ")
    if a.dry_run:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN to a Hugging Face token with write access.")

    from huggingface_hub import HfApi

    sha = os.environ.get("GITHUB_SHA", "")[:7]
    HfApi(token=token).upload_folder(
        repo_id=SPACE,
        repo_type="space",
        folder_path=WEB,
        allow_patterns=files,
        commit_message=f"Deploy from GitHub {sha}".strip(),
    )
    print(f"done: https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
