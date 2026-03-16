"""Visualization utilities for benchmark results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import seaborn as sns


# Try to use Korean font
def _setup_korean_font():
    korean_fonts = [f.name for f in fm.fontManager.ttflist
                    if any(k in f.name.lower() for k in ["nanum", "malgun", "gothic", "gulim"])]
    if korean_fonts:
        plt.rcParams["font.family"] = korean_fonts[0]
    plt.rcParams["axes.unicode_minus"] = False


_setup_korean_font()
sns.set_theme(style="whitegrid", palette="muted")

COLORS = {
    "Titan Embedding v2": "#FF9900",   # AWS Orange
    "Cohere Embed v4": "#39594D",       # Cohere Green
}


def plot_sts_comparison(results: dict, output_path: str = "assets/sts_comparison.png"):
    """Bar chart comparing STS Spearman correlation across datasets."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    datasets_names = list(results.keys())
    models = list(results[datasets_names[0]].keys())

    x = np.arange(len(datasets_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, model in enumerate(models):
        scores = [results[ds][model]["spearman_correlation"] for ds in datasets_names]
        bars = ax.bar(x + i * width, scores, width, label=model,
                      color=COLORS.get(model, f"C{i}"), edgecolor="white", linewidth=0.5)
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{score:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Spearman Correlation", fontsize=12)
    ax.set_title("STS (Semantic Text Similarity) Benchmark", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(datasets_names, fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_retrieval_comparison(results: dict, output_path: str = "assets/retrieval_comparison.png"):
    """Grouped bar chart for retrieval metrics across datasets."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    metrics = ["ndcg@10", "mrr@10", "recall@10"]
    datasets_names = list(results.keys())
    models = list(results[datasets_names[0]].keys())

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6), sharey=True)

    for ax, metric in zip(axes, metrics):
        x = np.arange(len(datasets_names))
        width = 0.35

        for i, model in enumerate(models):
            scores = [results[ds][model].get(metric, 0) for ds in datasets_names]
            bars = ax.bar(x + i * width, scores, width, label=model,
                          color=COLORS.get(model, f"C{i}"), edgecolor="white", linewidth=0.5)
            for bar, score in zip(bars, scores):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{score:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_title(metric.upper(), fontsize=12, fontweight="bold")
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(datasets_names, fontsize=9, rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Score", fontsize=12)
    axes[-1].legend(fontsize=10, loc="lower right")

    fig.suptitle("Retrieval Benchmark", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_dimension_ablation(results: dict, output_path: str = "assets/dimension_ablation.png"):
    """Line chart showing performance vs embedding dimension."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for model, data in results.items():
        dims = sorted(data.keys())
        sts_scores = [data[d]["sts_spearman"] for d in dims]
        ret_scores = [data[d]["retrieval_ndcg"] for d in dims]
        color = COLORS.get(model, "gray")

        ax1.plot(dims, sts_scores, "o-", label=model, color=color, linewidth=2, markersize=8)
        ax2.plot(dims, ret_scores, "s-", label=model, color=color, linewidth=2, markersize=8)

        for d, s in zip(dims, sts_scores):
            ax1.annotate(f"{s:.4f}", (d, s), textcoords="offset points",
                         xytext=(0, 10), ha="center", fontsize=8)
        for d, s in zip(dims, ret_scores):
            ax2.annotate(f"{s:.4f}", (d, s), textcoords="offset points",
                         xytext=(0, 10), ha="center", fontsize=8)

    ax1.set_xlabel("Embedding Dimension", fontsize=12)
    ax1.set_ylabel("Spearman Correlation", fontsize=12)
    ax1.set_title("STS vs Dimension", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Embedding Dimension", fontsize=12)
    ax2.set_ylabel("nDCG@10", fontsize=12)
    ax2.set_title("Retrieval vs Dimension", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    fig.suptitle("Dimension Ablation Study", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_input_type_effect(results: dict, output_path: str = "assets/input_type_effect.png"):
    """Bar chart showing Cohere input_type hint effect on retrieval."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    configs = list(results.keys())
    metrics = ["ndcg@10", "mrr@10", "recall@10"]

    x = np.arange(len(configs))
    width = 0.25

    for i, metric in enumerate(metrics):
        scores = [results[c].get(metric, 0) for c in configs]
        bars = ax.bar(x + i * width, scores, width, label=metric.upper(), edgecolor="white")
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{score:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Cohere Embed v4: input_type Hint Effect on Retrieval", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(configs, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_latency_comparison(results: dict, output_path: str = "assets/latency_comparison.png"):
    """Bar chart comparing embedding latency."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    models = list(results.keys())
    latencies = [results[m]["avg_latency_ms"] for m in models]
    throughputs = [results[m]["texts_per_sec"] for m in models]
    colors_list = [COLORS.get(m, "gray") for m in models]

    bars = ax.bar(models, latencies, color=colors_list, edgecolor="white", linewidth=0.5)
    for bar, lat, thr in zip(bars, latencies, throughputs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{lat:.0f}ms\n({thr:.1f} texts/s)", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Avg Latency per text (ms)", fontsize=12)
    ax.set_title("Embedding Latency Comparison", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_results_json(results: dict, output_path: str = "results/benchmark_results.json"):
    """Save all results to JSON."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types to Python native types
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=convert)
    return output_path
