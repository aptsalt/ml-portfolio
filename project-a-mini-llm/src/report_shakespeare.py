"""Draw the loss curve and refresh the README figures from results/shakespeare.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from shakespeare import PROJECT, RESULTS_PATH  # noqa: E402

README = PROJECT.parent / "README.md"
START, END = "<!-- shakespeare:start -->", "<!-- shakespeare:end -->"
COLORS = ("#2a78d6", "#eb6834")
INK, MUTED = "#1f2937", "#6b7280"


def score(row: dict) -> str:
    return f"{row['test_bits_per_char']:.3f} bits per character (perplexity {row['test_perplexity']:.2f})"


def summary(results: dict) -> str:
    """The README list of test scores: baselines, then every GPT run."""
    lines = [f"- {name.capitalize()} baseline: {score(row)}" for name, row in results["baselines"].items()]
    for run in results["runs"]:
        note = ", committed checkpoint" if run is results["runs"][0] else ""
        lines.append(f"- GPT, context {run['block_size']}, seed {run['seed']}{note}: {score(run)}")
    return "\n".join(lines)


def update_readme(results: dict) -> None:
    text = README.read_text()
    before, rest = text.split(START)
    _, after = rest.split(END)
    README.write_text(f"{before}{START}\n{summary(results)}\n{END}{after}")
    print(f"Updated {README}")


def draw(results: dict) -> None:
    runs = results["runs"]
    blocks = list(dict.fromkeys(run["block_size"] for run in runs))
    colors = dict(zip(blocks, COLORS, strict=True))
    first_seed = runs[0]["seed"]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)

    for run in runs:
        # The first point is step 1, before any learning.
        steps = [h["step"] for h in run["history"]]
        values = [h["val_subset_bits_per_char"] for h in run["history"]]
        first = run["seed"] == first_seed
        ax.plot(steps, values, color=colors[run["block_size"]], linewidth=2, linestyle="-" if first else "--",
                label=f"context {run['block_size']}, seed {run['seed']}")

    last_step = runs[0]["history"][-1]["step"]
    for name in ("unigram", "bigram"):
        bits = results["baselines"][name]["val_bits_per_char"]
        ax.axhline(bits, color=MUTED, linewidth=1)
        ax.text(last_step, bits + 0.05, f"{name} baseline {bits:.2f}", ha="right", va="bottom", color=INK, fontsize=9)

    ax.set_xlim(0, last_step)
    ax.set_xlabel("training step", color=INK)
    ax.set_ylabel("validation bits per character (lower is better)", color=INK)
    ax.set_title("Tiny Shakespeare: GPT trained from scratch on CPU", loc="left", color=INK)
    ax.legend(fontsize=9, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.97))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = PROJECT / "results" / "shakespeare_loss.png"
    fig.savefig(out)
    print(f"Wrote {out}")


def main() -> None:
    results = json.loads(RESULTS_PATH.read_text())
    draw(results)
    update_readme(results)


if __name__ == "__main__":
    main()
