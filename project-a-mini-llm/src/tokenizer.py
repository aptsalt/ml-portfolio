"""
BPE (Byte Pair Encoding) Tokenizer — Built from scratch.

Implements the same algorithm used by GPT-2/GPT-3/GPT-4:
1. Start with byte-level vocabulary (256 tokens)
2. Iteratively merge the most frequent adjacent pair
3. Build a merge table for encoding/decoding

Reference: Sennrich et al., 2015 — "Neural Machine Translation of Rare Words with Subword Units"
"""

import re
import json
from pathlib import Path
from collections import Counter


class BPETokenizer:
    """Byte Pair Encoding tokenizer built from scratch."""

    # GPT-2 style regex pattern for pre-tokenization
    # Splits on whitespace boundaries, punctuation, numbers
    PAT = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w\d]+|\s+(?!\S)|\s+""",
        re.UNICODE,
    )

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {}
        self._build_base_vocab()

    def _build_base_vocab(self):
        """Initialize with 256 byte-level tokens."""
        self.vocab = {i: bytes([i]) for i in range(256)}

    def _get_pair_counts(self, token_sequences: list[list[int]]) -> Counter:
        """Count frequency of adjacent token pairs across all sequences."""
        counts = Counter()
        for seq in token_sequences:
            for i in range(len(seq) - 1):
                counts[(seq[i], seq[i + 1])] += 1
        return counts

    def _merge_pair(
        self, token_sequences: list[list[int]], pair: tuple[int, int], new_id: int
    ) -> list[list[int]]:
        """Replace all occurrences of pair with new_id in all sequences."""
        result = []
        for seq in token_sequences:
            new_seq = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    new_seq.append(new_id)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            result.append(new_seq)
        return result

    def train(self, text: str, verbose: bool = False):
        """Train BPE on text corpus.

        Args:
            text: Training text corpus
            verbose: Print merge operations as they happen
        """
        # Pre-tokenize: split text into chunks using GPT-2 pattern
        chunks = re.findall(self.PAT, text)

        # Convert each chunk to byte-level token sequence
        token_sequences = [list(chunk.encode("utf-8")) for chunk in chunks]

        num_merges = self.vocab_size - 256
        for i in range(num_merges):
            # Count all adjacent pairs
            pair_counts = self._get_pair_counts(token_sequences)
            if not pair_counts:
                break

            # Find the most frequent pair
            best_pair = pair_counts.most_common(1)[0][0]
            best_count = pair_counts[best_pair]

            if best_count < 2:
                break

            # Create new token
            new_id = 256 + i
            self.merges.append(best_pair)
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Replace all occurrences
            token_sequences = self._merge_pair(token_sequences, best_pair, new_id)

            if verbose and (i + 1) % 50 == 0:
                decoded = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"Merge {i+1}/{num_merges}: "
                    f"({best_pair[0]}, {best_pair[1]}) -> {new_id} "
                    f"'{decoded}' (count={best_count})"
                )

        actual_vocab_size = 256 + len(self.merges)
        if verbose:
            print(f"\nTraining complete. Vocab size: {actual_vocab_size}")

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        chunks = re.findall(self.PAT, text)
        token_ids = []

        for chunk in chunks:
            # Start with byte-level tokens
            tokens = list(chunk.encode("utf-8"))

            # Apply merges in order
            for pair in self.merges:
                new_id = 256 + self.merges.index(pair)
                i = 0
                new_tokens = []
                while i < len(tokens):
                    if (
                        i < len(tokens) - 1
                        and tokens[i] == pair[0]
                        and tokens[i + 1] == pair[1]
                    ):
                        new_tokens.append(new_id)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens

            token_ids.extend(tokens)

        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back to text."""
        byte_sequence = b"".join(self.vocab[t] for t in token_ids)
        return byte_sequence.decode("utf-8", errors="replace")

    def save(self, path: str):
        """Save tokenizer to disk."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)

        data = {
            "vocab_size": self.vocab_size,
            "merges": self.merges,
        }
        with open(p / "tokenizer.json", "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """Load tokenizer from disk."""
        with open(Path(path) / "tokenizer.json") as f:
            data = json.load(f)

        tok = cls(vocab_size=data["vocab_size"])
        tok.merges = [tuple(m) for m in data["merges"]]

        # Rebuild vocab from merges
        for i, (a, b) in enumerate(tok.merges):
            tok.vocab[256 + i] = tok.vocab[a] + tok.vocab[b]

        return tok


if __name__ == "__main__":
    # Quick validation
    sample = (
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the lazy dog again. "
        "Machine learning is transforming the world of artificial intelligence. "
        "Neural networks learn patterns from data through backpropagation."
    )

    tok = BPETokenizer(vocab_size=300)
    tok.train(sample, verbose=True)

    test = "The quick brown fox"
    encoded = tok.encode(test)
    decoded = tok.decode(encoded)

    print(f"\nOriginal:  '{test}'")
    print(f"Encoded:   {encoded}")
    print(f"Decoded:   '{decoded}'")
    print(f"Roundtrip: {'PASS' if test == decoded else 'FAIL'}")
    print(f"Compression: {len(test.encode('utf-8'))} bytes -> {len(encoded)} tokens")
