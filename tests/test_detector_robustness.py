"""Side-effect and robustness fixes for the detector (issue #11)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from test_detector import synthetic_record, write_synthetic_artifact
from wishrec.detector import encoder
from wishrec.detector.data import train_dataset
from wishrec.detector.head import fit_linear_head
from wishrec.detector.train import write_model


def test_fit_linear_head_restores_the_process_thread_count():
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        rng = np.random.default_rng(0)
        fit_linear_head(rng.normal(size=(20, 4)), rng.integers(0, 2, size=(20, 5)), epochs=2)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "setting", ["ENCODER_DTYPE", "ENCODER_NORMALIZE", "ENCODER_MAX_SEQ_LENGTH"]
)
def test_embedding_cache_key_covers_encoder_settings(monkeypatch, setting):
    texts = ["a wish", "another wish"]
    baseline = encoder._cache_key(texts)
    assert encoder._cache_key(texts) == baseline
    changed = {
        "ENCODER_DTYPE": "float16",
        "ENCODER_NORMALIZE": not encoder.ENCODER_NORMALIZE,
        "ENCODER_MAX_SEQ_LENGTH": 256,
    }[setting]
    monkeypatch.setattr(encoder, setting, changed)
    assert encoder._cache_key(texts) != baseline


def test_encoder_info_matches_the_encoder_settings():
    info = encoder.encoder_info()
    assert info["max_seq_length"] == encoder.ENCODER_MAX_SEQ_LENGTH
    assert info["normalize_embeddings"] is encoder.ENCODER_NORMALIZE


def test_write_model_is_atomic_and_keeps_the_established_format(tmp_path, monkeypatch):
    path = tmp_path / "model.json"
    model = {"b": 1, "a": ["é"]}
    write_model(path, model)
    expected = json.dumps(model, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert path.read_text(encoding="utf-8") == expected

    def fail(self: Path, target: Path) -> Path:
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        write_model(path, {"new": True})
    assert json.loads(path.read_text(encoding="utf-8")) == model
    assert sorted(item.name for item in tmp_path.iterdir()) == ["model.json"]


def test_write_model_staging_names_are_unique_per_call(tmp_path, monkeypatch):
    staged: list[str] = []

    def record(self: Path, target: Path) -> Path:
        staged.append(self.name)
        return target

    monkeypatch.setattr(Path, "replace", record)
    write_model(tmp_path / "model.json", {"a": 1})
    write_model(tmp_path / "model.json", {"a": 2})
    assert len(set(staged)) == 2


@pytest.mark.parametrize("split", ["heldout", "pilot", "evolution"])
def test_train_dataset_refuses_any_non_train_key(tmp_path, split):
    path = tmp_path / "tasks.jsonl"
    records = [synthetic_record(index, "train") for index in range(500)]
    leaked = synthetic_record(0, split)
    leaked["key"] = records[0]["key"]
    path.write_text("\n".join(json.dumps(record) for record in [*records, leaked]) + "\n")
    with pytest.raises(RuntimeError, match="non-train"):
        train_dataset(path)


def test_train_dataset_accepts_a_clean_split(tmp_path):
    path = tmp_path / "tasks.jsonl"
    write_synthetic_artifact(path)
    extra = [
        synthetic_record(index, split) for split in ("pilot", "evolution") for index in range(3)
    ]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(json.dumps(record) for record in extra) + "\n")
    assert len(train_dataset(path)["keys"]) == 500
