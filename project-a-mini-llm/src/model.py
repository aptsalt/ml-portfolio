"""
GPT Model — Built from scratch in PyTorch.

Implements the decoder-only transformer architecture:
- Multi-head causal self-attention
- Layer normalization (pre-norm, GPT-2 style)
- Positional embeddings (learned)
- Residual connections

Reference: Radford et al., 2019 — "Language Models are Unsupervised Multitask Learners" (GPT-2)
Reference: Vaswani et al., 2017 — "Attention Is All You Need"
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Model configuration."""

    vocab_size: int = 50257  # GPT-2 default
    block_size: int = 1024  # Max sequence length
    n_layer: int = 12  # Number of transformer blocks
    n_head: int = 12  # Number of attention heads
    n_embd: int = 768  # Embedding dimension
    dropout: float = 0.1
    bias: bool = False  # Use bias in Linear layers and LayerNorm

    @classmethod
    def gpt2_small(cls) -> "GPTConfig":
        """GPT-2 Small (124M params)."""
        return cls(
            vocab_size=50257,
            block_size=1024,
            n_layer=12,
            n_head=12,
            n_embd=768,
        )

    @classmethod
    def gpt2_medium(cls) -> "GPTConfig":
        """GPT-2 Medium (350M params)."""
        return cls(
            vocab_size=50257,
            block_size=1024,
            n_layer=24,
            n_head=16,
            n_embd=1024,
        )

    @classmethod
    def tiny(cls) -> "GPTConfig":
        """Tiny model for testing/debugging."""
        return cls(
            vocab_size=512,
            block_size=128,
            n_layer=4,
            n_head=4,
            n_embd=128,
            dropout=0.1,
        )

    @classmethod
    def small_16gb(cls) -> "GPTConfig":
        """Optimized for 16GB VRAM training (Mac MPS or RTX 4090 laptop)."""
        return cls(
            vocab_size=50257,
            block_size=512,  # Shorter context saves memory
            n_layer=12,
            n_head=12,
            n_embd=768,
            dropout=0.1,
        )


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention.

    Implements scaled dot-product attention with causal masking.
    All heads are computed in parallel via a single matrix multiply.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Key, Query, Value projections — combined into one for efficiency
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask — lower triangular matrix
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, embedding dim

        # Compute Q, K, V for all heads in one shot
        qkv = self.c_attn(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Reshape for multi-head: (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale  # (B, n_head, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Attend to values
        y = att @ v  # (B, n_head, T, head_dim)

        # Reassemble all heads: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
    """Position-wise feed-forward network.

    Two linear layers with GELU activation.
    Inner dimension is 4x the embedding dimension (standard GPT).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Single transformer block with pre-norm (GPT-2 style).

    Architecture:
        x -> LayerNorm -> Attention -> + residual
        x -> LayerNorm -> FFN -> + residual
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = MultiHeadAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm residual connections
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


class GPT(nn.Module):
    """GPT Language Model.

    Decoder-only transformer for autoregressive language modeling.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),  # Token embeddings
                "wpe": nn.Embedding(config.block_size, config.n_embd),  # Position embeddings
                "drop": nn.Dropout(config.dropout),
                "blocks": nn.ModuleList(
                    [TransformerBlock(config) for _ in range(config.n_layer)]
                ),
                "ln_f": nn.LayerNorm(config.n_embd, bias=config.bias),  # Final layer norm
            }
        )

        # Language model head — projects back to vocab size
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and output projection
        # This is a key trick from GPT-2 that reduces parameters and improves performance
        self.transformer["wte"].weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Scale residual projections (GPT-2 style)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        n_params = sum(p.numel() for p in self.parameters())
        # Subtract shared weight count (counted twice due to weight tying)
        n_params -= self.transformer["wpe"].weight.numel()
        print(f"Model initialized: {n_params / 1e6:.1f}M parameters")

    def _init_weights(self, module):
        """Initialize weights following GPT-2 conventions."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            idx: Token indices, shape (B, T)
            targets: Target token indices for loss computation, shape (B, T)

        Returns:
            logits: Shape (B, T, vocab_size)
            loss: Cross-entropy loss if targets provided, else None
        """
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block size {self.config.block_size}"
        )

        # Token + position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer["wte"](idx)  # (B, T, n_embd)
        pos_emb = self.transformer["wpe"](pos)  # (T, n_embd)
        x = self.transformer["drop"](tok_emb + pos_emb)

        # Transformer blocks
        for block in self.transformer["blocks"]:
            x = block(x)

        # Final layer norm + projection to vocab
        x = self.transformer["ln_f"](x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively.

        Args:
            idx: Starting token indices, shape (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (1.0 = normal, <1 = more deterministic)
            top_k: If set, only sample from top-k most likely tokens
        """
        for _ in range(max_new_tokens):
            # Crop to block_size if needed
            idx_cond = idx[:, -self.config.block_size :]

            # Forward pass
            logits, _ = self(idx_cond)

            # Get logits for the last position
            logits = logits[:, -1, :] / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    def count_parameters(self) -> dict:
        """Count parameters by component."""
        counts = {}
        for name, param in self.named_parameters():
            component = name.split(".")[1] if "." in name else name
            counts[component] = counts.get(component, 0) + param.numel()
        return {k: f"{v / 1e6:.1f}M" for k, v in counts.items()}


if __name__ == "__main__":
    # Validate model builds and runs on available device
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Test with tiny config
    config = GPTConfig.tiny()
    model = GPT(config).to(device)

    # Print parameter breakdown
    print(f"\nParameter breakdown:")
    for k, v in model.count_parameters().items():
        print(f"  {k}: {v}")

    # Test forward pass
    x = torch.randint(0, config.vocab_size, (2, 32), device=device)
    targets = torch.randint(0, config.vocab_size, (2, 32), device=device)
    logits, loss = model(x, targets)
    print(f"\nForward pass:")
    print(f"  Input shape:  {x.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")

    # Test generation
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(prompt, max_new_tokens=20, temperature=1.0, top_k=10)
    print(f"\nGeneration:")
    print(f"  Generated {generated.shape[1]} tokens")
    print(f"  Token IDs: {generated[0].tolist()}")

    # Test GPT-2 Small config (just build, don't train)
    print("\n--- GPT-2 Small (124M) ---")
    config_sm = GPTConfig.gpt2_small()
    model_sm = GPT(config_sm)
    print(f"  Config: {config_sm.n_layer}L, {config_sm.n_head}H, {config_sm.n_embd}E")

    # Memory estimate
    param_bytes = sum(p.numel() * p.element_size() for p in model_sm.parameters())
    print(f"  Model size (FP32): {param_bytes / 1e9:.2f} GB")
    print(f"  Model size (FP16): {param_bytes / 2e9:.2f} GB")
