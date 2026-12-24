import math
import sys
import types

import numpy as np
import pytest
from tokenizer import BPETokenizer


def test_bpe_roundtrip():
    text = "the quick brown fox jumps over the lazy dog. the quick brown fox."
    tok = BPETokenizer(vocab_size=280)
    tok.train(text)
    ids = tok.encode("the quick brown fox")
    assert tok.decode(ids) == "the quick brown fox"
    assert len(ids) < len("the quick brown fox")


def test_gpt_forward_is_causal():
    torch = pytest.importorskip("torch")
    from model import GPT, GPTConfig

    torch.manual_seed(0)
    model = GPT(GPTConfig.tiny()).eval()
    assert model.transformer["wte"].weight is model.lm_head.weight
    idx = torch.randint(0, 512, (1, 16))
    changed = idx.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 512
    with torch.no_grad():
        a, loss = model(idx, idx)
        b, _ = model(changed)
    assert a.shape == (1, 16, 512)
    assert torch.isfinite(loss)
    assert torch.allclose(a[:, :-1], b[:, :-1])


def test_dpo_loss_starts_at_log_two():
    torch = pytest.importorskip("torch")
    from dpo import dpo_loss

    logps = torch.tensor([-3.0, -5.0])
    loss, _ = dpo_loss(logps, logps - 1, logps, logps - 1, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2))


def test_tokenized_file_has_no_trailing_padding(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from data import prepare_tinystories

    # 300 tokens per story is more than the 120-token estimate, which forces a resize.
    stories = [{"text": "x"}] * 4
    encoder = types.SimpleNamespace(encode_ordinary=lambda _: [7] * 299, eot_token=9)
    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(get_encoding=lambda _: encoder))
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(load_dataset=lambda _: {"train": stories, "validation": stories}),
    )

    train_path, _ = prepare_tinystories(str(tmp_path))

    tokens = np.fromfile(train_path, dtype=np.uint16)
    assert len(tokens) == 4 * 300
    assert tokens[-1] == 9
