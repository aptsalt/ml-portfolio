import json
import math
import types

import pytest

torch = pytest.importorskip("torch")


def test_gpt_loss_falls_in_a_short_run():
    from model import GPTConfig
    from shakespeare import encode, fit

    chars, ids = encode("to be, or not to be, that is the question.\n" * 50)
    config = GPTConfig(vocab_size=len(chars), block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    settings = {"steps": 40, "tokens_per_step": 256, "max_lr": 1e-2, "min_lr": 1e-3, "warmup": 5,
                "weight_decay": 0.1, "grad_clip": 1.0, "eval_every": 40}
    _, history = fit(ids, ids[:200], config, settings, seed=0)

    assert history[-1]["train_bits_per_char"] < 0.6 * history[0]["train_bits_per_char"]


def test_ngram_baselines_on_an_alternating_string():
    from shakespeare import ngram_bits, ngram_log_probs

    data = torch.tensor([0, 1] * 500)

    assert ngram_bits(ngram_log_probs(data, 2, 1, 0.01), data) == pytest.approx(1.0, abs=0.01)
    assert ngram_bits(ngram_log_probs(data, 2, 2, 0.01), data) < 0.01


@pytest.mark.parametrize("length", [33, 40, 47, 101])
def test_gpt_bits_scores_every_character_once_with_context(length):
    from shakespeare import gpt_bits

    class Recorder(torch.nn.Module):
        """Uniform over 200 symbols except where it can see the previous 4 characters."""

        config = types.SimpleNamespace(block_size=8)

        def forward(self, idx):
            logits = torch.zeros(*idx.shape, 200)
            seen = idx[:, 4:]
            logits[:, 4:].scatter_(2, (seen + 1)[..., None], 100.0)
            return logits, None

    # The sequence counts up, so the next symbol is known wherever at least 4 earlier ones are visible.
    bits = gpt_bits(Recorder(), torch.arange(length))

    # Only the first half block (4 of length - 1 targets) lacks context.
    assert bits == pytest.approx(math.log2(200) * 4 / (length - 1), rel=1e-4)


def test_committed_results_beat_the_baselines():
    from shakespeare import RESULTS_PATH

    results = json.loads(RESULTS_PATH.read_text())
    bigram = results["baselines"]["bigram"]["test_bits_per_char"]
    assert bigram < results["baselines"]["unigram"]["test_bits_per_char"]
    for run in results["runs"]:
        assert run["test_bits_per_char"] < bigram
        assert run["test_perplexity"] == pytest.approx(math.pow(2, run["test_bits_per_char"]))


def test_readme_scores_match_the_results_file():
    pytest.importorskip("matplotlib")
    from report_shakespeare import END, README, START, summary
    from shakespeare import RESULTS_PATH

    block = README.read_text().split(START)[1].split(END)[0]
    assert block.strip() == summary(json.loads(RESULTS_PATH.read_text()))
