"""Run prepare_openwebtext on a few real rows streamed from the Hub."""

import numpy as np
import pytest

pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")


def test_prepare_openwebtext_from_a_streamed_sample(tmp_path, monkeypatch):
    from data import prepare_openwebtext

    real_load_dataset = datasets.load_dataset

    def sample(name, **kwargs):
        stream = real_load_dataset(name, split="train", streaming=True, **kwargs)
        return {"train": datasets.Dataset.from_list(list(stream.take(100)))}

    monkeypatch.setattr(datasets, "load_dataset", sample)

    train_path, val_path = prepare_openwebtext(str(tmp_path))

    for path in (train_path, val_path):
        tokens = np.fromfile(path, dtype=np.uint16)
        assert len(tokens) > 0
        assert tokens[-1] == 50256  # GPT-2 end-of-text
