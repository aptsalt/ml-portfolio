"""
PPO Agent for MiniGrid — Built from scratch.

Implements Proximal Policy Optimization (PPO) with:
- Actor-Critic architecture (shared CNN backbone)
- GAE (Generalized Advantage Estimation)
- Clipped surrogate objective
- Entropy bonus for exploration
- Language-conditioned policy (instruction following)

Reference: Schulman et al., 2017 — "Proximal Policy Optimization Algorithms"
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PPOConfig:
    """PPO hyperparameters."""

    # Environment
    n_envs: int = 8  # Parallel environments
    n_steps: int = 128  # Steps per rollout per env

    # PPO
    n_epochs: int = 4  # Optimization epochs per rollout
    batch_size: int = 256  # Minibatch size
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE lambda
    clip_eps: float = 0.2  # PPO clipping epsilon
    vf_coef: float = 0.5  # Value function loss coefficient
    ent_coef: float = 0.01  # Entropy bonus coefficient
    max_grad_norm: float = 0.5  # Gradient clipping

    # Training
    lr: float = 2.5e-4
    total_timesteps: int = 1_000_000
    anneal_lr: bool = True


class ObservationEncoder(nn.Module):
    """CNN encoder for MiniGrid observations.

    MiniGrid observations are (N, M, 3) grids where each cell
    has 3 values: (object_type, color, state).
    """

    def __init__(self, obs_shape: tuple, n_features: int = 128):
        super().__init__()
        n_channels = obs_shape[-1]  # 3 for MiniGrid

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
        )

        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, n_channels, obs_shape[0], obs_shape[1])
            flat_size = self.cnn(dummy).shape[1]

        self.fc = nn.Linear(flat_size, n_features)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # MiniGrid obs: (B, H, W, C) -> (B, C, H, W)
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)
        x = obs.permute(0, 3, 1, 2).float()
        x = self.cnn(x)
        x = F.relu(self.fc(x))
        return x


class InstructionEncoder(nn.Module):
    """Encode language instructions into fixed-size embeddings.

    Uses a simple GRU over word embeddings.
    For the BabyAI instruction format: "go to the red door"
    """

    def __init__(self, vocab_size: int = 200, embed_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.output_dim = hidden_dim

    def forward(self, instruction: torch.Tensor) -> torch.Tensor:
        """
        Args:
            instruction: Token IDs, shape (B, seq_len)
        Returns:
            instruction embedding, shape (B, hidden_dim)
        """
        x = self.embedding(instruction)
        _, h = self.gru(x)  # h: (1, B, hidden_dim)
        return h.squeeze(0)


class ActorCritic(nn.Module):
    """Actor-Critic network with optional language conditioning.

    Architecture:
        Observation -> CNN Encoder -> [concat with instruction embedding] -> Shared MLP
        -> Actor head (policy) + Critic head (value)
    """

    def __init__(
        self,
        obs_shape: tuple,
        n_actions: int,
        use_language: bool = False,
        vocab_size: int = 200,
    ):
        super().__init__()
        self.use_language = use_language

        # Observation encoder
        obs_features = 128
        self.obs_encoder = ObservationEncoder(obs_shape, obs_features)

        # Optional language encoder
        lang_features = 0
        if use_language:
            self.lang_encoder = InstructionEncoder(vocab_size=vocab_size, hidden_dim=128)
            lang_features = 128

        # Shared layers
        combined_features = obs_features + lang_features
        self.shared = nn.Sequential(
            nn.Linear(combined_features, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Actor head (policy)
        self.actor = nn.Linear(128, n_actions)

        # Critic head (value)
        self.critic = nn.Linear(128, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Actor and critic heads with smaller init
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(
        self, obs: torch.Tensor, instruction: torch.Tensor | None = None
    ) -> tuple[torch.distributions.Categorical, torch.Tensor]:
        """Forward pass returning action distribution and value estimate."""
        features = self.obs_encoder(obs)

        if self.use_language and instruction is not None:
            lang_features = self.lang_encoder(instruction)
            features = torch.cat([features, lang_features], dim=-1)

        shared = self.shared(features)

        # Policy (categorical distribution over actions)
        logits = self.actor(shared)
        dist = torch.distributions.Categorical(logits=logits)

        # Value
        value = self.critic(shared).squeeze(-1)

        return dist, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        instruction: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log prob, entropy, and value.

        If action is provided, computes log prob and entropy for that action.
        Otherwise, samples a new action.
        """
        dist, value = self(obs, instruction)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value


class RolloutBuffer:
    """Stores rollout data for PPO training."""

    def __init__(self, n_steps: int, n_envs: int, obs_shape: tuple, device: str = "cpu"):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device

        self.obs = torch.zeros((n_steps, n_envs, *obs_shape), device=device)
        self.actions = torch.zeros((n_steps, n_envs), dtype=torch.long, device=device)
        self.log_probs = torch.zeros((n_steps, n_envs), device=device)
        self.rewards = torch.zeros((n_steps, n_envs), device=device)
        self.dones = torch.zeros((n_steps, n_envs), device=device)
        self.values = torch.zeros((n_steps, n_envs), device=device)

        # Computed after rollout
        self.advantages = torch.zeros((n_steps, n_envs), device=device)
        self.returns = torch.zeros((n_steps, n_envs), device=device)

        self.ptr = 0

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        """Compute Generalized Advantage Estimation."""
        last_gae = 0
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]

            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            self.advantages[t] = last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        """Yield random minibatches from the buffer."""
        total = self.n_steps * self.n_envs
        indices = np.random.permutation(total)

        # Flatten all tensors
        obs_flat = self.obs.reshape(-1, *self.obs.shape[2:])
        actions_flat = self.actions.reshape(-1)
        log_probs_flat = self.log_probs.reshape(-1)
        advantages_flat = self.advantages.reshape(-1)
        returns_flat = self.returns.reshape(-1)

        for start in range(0, total, batch_size):
            end = start + batch_size
            idx = indices[start:end]

            yield {
                "obs": obs_flat[idx],
                "actions": actions_flat[idx],
                "old_log_probs": log_probs_flat[idx],
                "advantages": advantages_flat[idx],
                "returns": returns_flat[idx],
            }

    def reset(self):
        self.ptr = 0


if __name__ == "__main__":
    # Quick validation of all components
    print("Testing ObservationEncoder...")
    obs_shape = (7, 7, 3)  # MiniGrid default partial obs
    encoder = ObservationEncoder(obs_shape)
    dummy_obs = torch.randn(4, *obs_shape)
    features = encoder(dummy_obs)
    print(f"  Input: {dummy_obs.shape} -> Output: {features.shape}")

    print("\nTesting InstructionEncoder...")
    inst_encoder = InstructionEncoder()
    dummy_inst = torch.randint(0, 50, (4, 10))
    inst_features = inst_encoder(dummy_inst)
    print(f"  Input: {dummy_inst.shape} -> Output: {inst_features.shape}")

    print("\nTesting ActorCritic (without language)...")
    ac = ActorCritic(obs_shape, n_actions=7)
    dist, value = ac(dummy_obs)
    action = dist.sample()
    print(f"  Action: {action.shape}, Value: {value.shape}, Entropy: {dist.entropy().mean():.4f}")

    print("\nTesting ActorCritic (with language)...")
    ac_lang = ActorCritic(obs_shape, n_actions=7, use_language=True)
    dist, value = ac_lang(dummy_obs, dummy_inst)
    print(f"  Action dist shape: {dist.logits.shape}, Value: {value.shape}")

    print("\nTesting RolloutBuffer...")
    buf = RolloutBuffer(n_steps=32, n_envs=4, obs_shape=obs_shape)
    for _ in range(32):
        buf.add(
            obs=torch.randn(4, *obs_shape),
            action=torch.randint(0, 7, (4,)),
            log_prob=torch.randn(4),
            reward=torch.randn(4),
            done=torch.zeros(4),
            value=torch.randn(4),
        )
    buf.compute_gae(last_value=torch.zeros(4), gamma=0.99, gae_lambda=0.95)
    for batch in buf.get_batches(batch_size=16):
        print(f"  Batch: obs={batch['obs'].shape}, adv={batch['advantages'].shape}")
        break

    n_params = sum(p.numel() for p in ac_lang.parameters())
    print(f"\nTotal parameters (with language): {n_params:,}")
    print("All tests passed!")
