from pathlib import Path

import pytest

from localswap import config
from localswap.config import FINETUNED_MODELS, ModelSpec, find_model
from localswap.runner import ensure_model


def test_a_local_gguf_is_used_as_is_and_never_downloaded(tmp_path):
    gguf = tmp_path / "ft.gguf"
    gguf.write_bytes(b"GGUF")
    spec = ModelSpec(name="ft", repo_id="", filename="ft.gguf", local_path=str(gguf))
    assert ensure_model(spec, models_dir=tmp_path / "unused") == gguf


def test_a_missing_local_gguf_says_where_to_put_it(tmp_path):
    spec = ModelSpec(name="ft", repo_id="", filename="ft.gguf", local_path=str(tmp_path / "missing.gguf"))
    with pytest.raises(FileNotFoundError, match="missing.gguf"):
        ensure_model(spec)


def test_the_fine_tune_is_findable_but_only_runs_by_default_once_its_file_exists(monkeypatch, tmp_path):
    ft = FINETUNED_MODELS[0]
    assert find_model(ft.name) == ft
    monkeypatch.setattr(config, "FINETUNED_MODELS", [ModelSpec(ft.name, "", ft.filename, local_path=str(tmp_path / "x.gguf"))])
    assert ft.name not in [m.name for m in config.all_models()]
    Path(tmp_path / "x.gguf").write_bytes(b"GGUF")
    assert ft.name in [m.name for m in config.all_models()]
