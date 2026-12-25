import pytest

torch = pytest.importorskip("torch")


def test_fit_dev_split_is_deterministic_and_disjoint():
    pytest.importorskip("faiss")
    from benchmark_scifact import split_fit_dev

    qrels = {str(i): {"d"} for i in range(20)}
    fit, dev = split_fit_dev(qrels, seed=1, dev_size=5)
    assert (fit, dev) == split_fit_dev(qrels, seed=1, dev_size=5)
    assert len(dev) == 5
    assert not set(fit) & set(dev)
    assert set(fit) | set(dev) == set(qrels)


def test_training_queries_repeated_in_test_are_dropped():
    pytest.importorskip("faiss")
    from benchmark_scifact import drop_test_duplicates

    text = {"1": "Same  claim", "2": "other claim", "3": "same claim"}
    assert drop_test_duplicates({"1": {"d"}, "2": {"e"}}, {"3": {"d"}}, text) == {"2": {"e"}}


def test_word_tokenizer_strips_punctuation():
    pytest.importorskip("faiss")
    from retriever import tokenize

    assert tokenize("Vitamin-D, (2016).") == ["vitamin", "d", "2016"]


def test_paired_bootstrap_reports_the_mean_difference():
    pytest.importorskip("faiss")
    from benchmark_scifact import paired_bootstrap

    a = {str(i): 0.2 for i in range(50)}
    b = {str(i): 0.5 for i in range(50)}
    assert paired_bootstrap(a, b, seed=0, n=100) == {"mean_diff": 0.3, "ci95": [0.3, 0.3]}


def test_ppo_training_is_reproducible(tmp_path):
    pytest.importorskip("minigrid")
    import argparse

    from train_ppo import train

    def run(name):
        return train(argparse.Namespace(
            env="MiniGrid-Empty-5x5-v0", total_timesteps=512, n_envs=4, n_steps=64, lr=2.5e-4,
            ent_coef=0.01, seed=3, log_interval=10, save_interval=100,
            checkpoint_dir=str(tmp_path / name),
        ))

    first, second = run("a"), run("b")
    for x, y in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(x, y)


def test_policy_evaluation_reports_bounded_metrics():
    pytest.importorskip("minigrid")
    from benchmark_ppo import evaluate_policy, random_policy

    metrics = evaluate_policy("MiniGrid-Empty-5x5-v0", random_policy(7, 0), episodes=3)
    assert 0.0 <= metrics["success_rate"] <= 1.0
    assert 0 < metrics["mean_length"] <= 100
