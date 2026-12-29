import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy_space.py"


def load(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("deploy_space", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "WEB", tmp_path)
    return mod


def test_needs_data_then_lists_files(tmp_path, monkeypatch):
    mod = load(tmp_path, monkeypatch)
    (tmp_path / "index.html").write_text("x")
    with pytest.raises(SystemExit):
        mod.main(["--dry-run"])
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "posters.json").write_text(json.dumps([{"id": "1"}]))
    mod.main(["--dry-run"])
    assert mod.files_to_upload() == ["data/posters.json", "index.html"]
