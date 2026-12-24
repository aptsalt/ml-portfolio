import pytest

torch = pytest.importorskip("torch")


def test_gae_matches_hand_computation():
    from ppo_agent import RolloutBuffer

    buf = RolloutBuffer(n_steps=2, n_envs=1, obs_shape=(7, 7, 3))
    zero = torch.zeros(1)
    for _ in range(2):
        buf.add(torch.zeros(1, 7, 7, 3), zero.long(), zero, torch.ones(1), zero, zero)
    buf.compute_gae(last_value=zero, gamma=0.5, gae_lambda=0.5)

    assert buf.advantages[:, 0].tolist() == [1.25, 1.0]
    assert buf.returns[:, 0].tolist() == [1.25, 1.0]


def test_actor_critic_shapes():
    from ppo_agent import ActorCritic

    model = ActorCritic((7, 7, 3), n_actions=7, use_language=True)
    dist, value = model(torch.randn(4, 7, 7, 3), torch.randint(0, 50, (4, 10)))
    assert dist.logits.shape == (4, 7)
    assert value.shape == (4,)
