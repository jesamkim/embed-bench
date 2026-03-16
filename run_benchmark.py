#!/usr/bin/env python3
"""Embedding Model Benchmark: Titan Embedding v2 vs Cohere Embed v4."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from src.embedders import TitanV2Embedder, CohereV4Embedder, EmbeddingCache
from src.metrics import score_sts, score_retrieval
from src.visualize import (
    plot_sts_comparison, plot_retrieval_comparison,
    plot_dimension_ablation, plot_input_type_effect,
    plot_latency_comparison, save_results_json,
)


def load_hf_sts(dataset_path: str, split: str = "test", max_samples: int = 1000):
    """Load STS dataset from HuggingFace."""
    from datasets import load_dataset
    ds = load_dataset(dataset_path, split=split)
    samples = []
    for item in ds:
        if len(samples) >= max_samples:
            break
        samples.append({
            "sentence1": item["sentence1"],
            "sentence2": item["sentence2"],
            "score": float(item["score"]),
        })
    return samples


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_sts_benchmark(embedders: dict, datasets: dict):
    """Run STS benchmark across all models and datasets."""
    results = {}
    for ds_name, ds_data in datasets.items():
        results[ds_name] = {}
        sentences1 = [d["sentence1"] for d in ds_data]
        sentences2 = [d["sentence2"] for d in ds_data]
        gold_scores = [d["score"] for d in ds_data]

        for model_name, embedder in embedders.items():
            print(f"\n  [{model_name}] {ds_name}: embedding {len(sentences1)} pairs...")
            if hasattr(embedder, "embed_batch"):
                if "cohere" in model_name.lower():
                    emb1 = embedder.embed_batch(sentences1, input_type="search_document", show_progress=True)
                    emb2 = embedder.embed_batch(sentences2, input_type="search_document", show_progress=True)
                else:
                    emb1 = embedder.embed_batch(sentences1, show_progress=True)
                    emb2 = embedder.embed_batch(sentences2, show_progress=True)

            metrics = score_sts(emb1.embeddings, emb2.embeddings, gold_scores)
            metrics["latency_ms"] = emb1.latency_ms + emb2.latency_ms
            metrics["dimension"] = emb1.dimension
            results[ds_name][model_name] = metrics
            print(f"    Spearman: {metrics['spearman_correlation']:.4f} | Pearson: {metrics['pearson_correlation']:.4f}")

    return results


def run_retrieval_benchmark(embedders: dict, datasets: dict):
    """Run retrieval benchmark across all models and datasets."""
    results = {}
    for ds_name, ds_data in datasets.items():
        results[ds_name] = {}
        queries = ds_data["queries"]
        documents = ds_data["documents"]
        rel_map = ds_data["relevance_map"]

        for model_name, embedder in embedders.items():
            print(f"\n  [{model_name}] {ds_name}: embedding {len(queries)} queries + {len(documents)} docs...")
            if "cohere" in model_name.lower():
                q_emb = embedder.embed_batch(queries, input_type="search_query", show_progress=True)
                d_emb = embedder.embed_batch(documents, input_type="search_document", show_progress=True)
            else:
                q_emb = embedder.embed_batch(queries, show_progress=True)
                d_emb = embedder.embed_batch(documents, show_progress=True)

            metrics = score_retrieval(q_emb.embeddings, d_emb.embeddings, rel_map, k=10)
            metrics["latency_ms"] = q_emb.latency_ms + d_emb.latency_ms
            metrics["dimension"] = q_emb.dimension
            results[ds_name][model_name] = metrics
            print(f"    nDCG@10: {metrics['ndcg@10']:.4f} | MRR@10: {metrics['mrr@10']:.4f} | Recall@10: {metrics['recall@10']:.4f}")

    return results


def run_dimension_ablation(cache: EmbeddingCache, sts_data: list, ret_data: dict):
    """Compare performance across different embedding dimensions."""
    print("\n" + "="*60)
    print("DIMENSION ABLATION STUDY")
    print("="*60)

    titan_dims = [256, 512, 1024]
    cohere_dims = [256, 512, 1024, 1536]

    results = {}

    # Titan dimension ablation
    results["Titan Embedding v2"] = {}
    for dim in titan_dims:
        print(f"\n  Titan v2 dim={dim}...")
        embedder = TitanV2Embedder(dimension=dim, cache=cache)
        s1 = [d["sentence1"] for d in sts_data]
        s2 = [d["sentence2"] for d in sts_data]
        gold = [d["score"] for d in sts_data]

        emb1 = embedder.embed_batch(s1)
        emb2 = embedder.embed_batch(s2)
        sts_metrics = score_sts(emb1.embeddings, emb2.embeddings, gold)

        q_emb = embedder.embed_batch(ret_data["queries"])
        d_emb = embedder.embed_batch(ret_data["documents"])
        ret_metrics = score_retrieval(q_emb.embeddings, d_emb.embeddings, ret_data["relevance_map"], k=10)

        results["Titan Embedding v2"][dim] = {
            "sts_spearman": sts_metrics["spearman_correlation"],
            "retrieval_ndcg": ret_metrics["ndcg@10"],
        }
        print(f"    STS: {sts_metrics['spearman_correlation']:.4f} | nDCG: {ret_metrics['ndcg@10']:.4f}")

    # Cohere dimension ablation
    results["Cohere Embed v4"] = {}
    for dim in cohere_dims:
        print(f"\n  Cohere v4 dim={dim}...")
        embedder = CohereV4Embedder(dimension=dim, cache=cache)
        s1 = [d["sentence1"] for d in sts_data]
        s2 = [d["sentence2"] for d in sts_data]
        gold = [d["score"] for d in sts_data]

        emb1 = embedder.embed_batch(s1, input_type="search_document")
        emb2 = embedder.embed_batch(s2, input_type="search_document")
        sts_metrics = score_sts(emb1.embeddings, emb2.embeddings, gold)

        q_emb = embedder.embed_batch(ret_data["queries"], input_type="search_query")
        d_emb = embedder.embed_batch(ret_data["documents"], input_type="search_document")
        ret_metrics = score_retrieval(q_emb.embeddings, d_emb.embeddings, ret_data["relevance_map"], k=10)

        results["Cohere Embed v4"][dim] = {
            "sts_spearman": sts_metrics["spearman_correlation"],
            "retrieval_ndcg": ret_metrics["ndcg@10"],
        }
        print(f"    STS: {sts_metrics['spearman_correlation']:.4f} | nDCG: {ret_metrics['ndcg@10']:.4f}")

    return results


def run_input_type_ablation(cache: EmbeddingCache, ret_data: dict):
    """Test effect of Cohere input_type hint on retrieval."""
    print("\n" + "="*60)
    print("COHERE input_type HINT ABLATION")
    print("="*60)

    results = {}
    configs = {
        "With Hints\n(query/document)": ("search_query", "search_document"),
        "No Hints\n(both as document)": ("search_document", "search_document"),
        "Reversed Hints\n(wrong types)": ("search_document", "search_query"),
    }

    embedder = CohereV4Embedder(cache=cache)

    for config_name, (q_type, d_type) in configs.items():
        print(f"\n  Config: {config_name.replace(chr(10), ' ')} -> query={q_type}, doc={d_type}")
        q_emb = embedder.embed_batch(ret_data["queries"], input_type=q_type)
        d_emb = embedder.embed_batch(ret_data["documents"], input_type=d_type)
        metrics = score_retrieval(q_emb.embeddings, d_emb.embeddings, ret_data["relevance_map"], k=10)
        results[config_name] = metrics
        print(f"    nDCG@10: {metrics['ndcg@10']:.4f} | MRR@10: {metrics['mrr@10']:.4f}")

    return results


def main():
    print("="*60)
    print("EMBEDDING BENCHMARK: Titan v2 vs Cohere Embed v4")
    print("="*60)

    cache = EmbeddingCache("results/cache")

    # Load datasets
    print("\n[1/6] Loading datasets...")
    sts_datasets = {}
    ret_datasets = {}

    # Public STS datasets
    try:
        stsb = load_hf_sts("mteb/stsbenchmark-sts", max_samples=500)
        if stsb:
            sts_datasets["STS-B (EN)"] = stsb
            print(f"  STS-B (EN): {len(stsb)} pairs")
    except Exception as e:
        print(f"  Warning: Could not load STS-B: {e}")

    try:
        korsts = load_hf_sts("jhgan/ko-stsb", max_samples=500)
        if korsts:
            sts_datasets["KorSTS (KR)"] = korsts
            print(f"  KorSTS (KR): {len(korsts)} pairs")
    except Exception as e:
        print(f"  Warning: Could not load KorSTS: {e}")

    # Custom STS datasets
    sts_datasets["AWS Docs (EN)"] = load_json("data/custom/aws_sts_en.json")
    sts_datasets["AWS Docs (KR)"] = load_json("data/custom/aws_sts_kr.json")
    print(f"  AWS Docs STS (EN): {len(sts_datasets['AWS Docs (EN)'])} pairs")
    print(f"  AWS Docs STS (KR): {len(sts_datasets['AWS Docs (KR)'])} pairs")

    # Custom retrieval datasets
    ret_datasets["AWS Docs (EN)"] = load_json("data/custom/aws_ret_en.json")
    ret_datasets["AWS Docs (KR)"] = load_json("data/custom/aws_ret_kr.json")
    print(f"  AWS Docs Retrieval (EN): {len(ret_datasets['AWS Docs (EN)']['queries'])} queries")
    print(f"  AWS Docs Retrieval (KR): {len(ret_datasets['AWS Docs (KR)']['queries'])} queries")

    # Create embedders with default dimensions
    titan = TitanV2Embedder(dimension=1024, cache=cache)
    cohere = CohereV4Embedder(dimension=1536, cache=cache)
    embedders = {
        "Titan Embedding v2": titan,
        "Cohere Embed v4": cohere,
    }

    # Run benchmarks
    print("\n[2/6] Running STS Benchmark...")
    sts_results = run_sts_benchmark(embedders, sts_datasets)

    print("\n[3/6] Running Retrieval Benchmark...")
    ret_results = run_retrieval_benchmark(embedders, ret_datasets)

    print("\n[4/6] Running Dimension Ablation...")
    # Use AWS EN data for ablation (smaller, faster)
    dim_results = run_dimension_ablation(
        cache,
        sts_datasets.get("AWS Docs (EN)", sts_datasets[list(sts_datasets.keys())[0]]),
        ret_datasets.get("AWS Docs (EN)", ret_datasets[list(ret_datasets.keys())[0]]),
    )

    print("\n[5/6] Running Cohere input_type Ablation...")
    input_type_results = run_input_type_ablation(
        cache,
        ret_datasets.get("AWS Docs (EN)", ret_datasets[list(ret_datasets.keys())[0]]),
    )

    # Compute latency comparison
    latency_results = {}
    for model_name in embedders:
        total_ms = 0
        total_texts = 0
        for ds in sts_results.values():
            if model_name in ds:
                total_ms += ds[model_name].get("latency_ms", 0)
                total_texts += ds[model_name].get("num_pairs", 0) * 2
        for ds in ret_results.values():
            if model_name in ds:
                total_ms += ds[model_name].get("latency_ms", 0)
                total_texts += ds[model_name].get("num_queries", 0) + ds[model_name].get("num_docs", 0)
        avg_ms = total_ms / max(total_texts, 1)
        latency_results[model_name] = {
            "avg_latency_ms": round(avg_ms, 1),
            "total_texts": total_texts,
            "total_ms": round(total_ms, 1),
            "texts_per_sec": round(1000 / max(avg_ms, 0.1), 1),
        }

    # Generate visualizations
    print("\n[6/6] Generating visualizations...")
    plot_sts_comparison(sts_results)
    print("  Saved assets/sts_comparison.png")

    plot_retrieval_comparison(ret_results)
    print("  Saved assets/retrieval_comparison.png")

    plot_dimension_ablation(dim_results)
    print("  Saved assets/dimension_ablation.png")

    plot_input_type_effect(input_type_results)
    print("  Saved assets/input_type_effect.png")

    plot_latency_comparison(latency_results)
    print("  Saved assets/latency_comparison.png")

    # Save all results
    all_results = {
        "sts": sts_results,
        "retrieval": ret_results,
        "dimension_ablation": dim_results,
        "input_type_ablation": input_type_results,
        "latency": latency_results,
        "metadata": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "models": {
                "titan_v2": {"model_id": "amazon.titan-embed-text-v2:0", "default_dim": 1024},
                "cohere_v4": {"model_id": "us.cohere.embed-v4:0", "default_dim": 1536},
            },
        },
    }
    save_results_json(all_results)
    print("  Saved results/benchmark_results.json")

    print("\n" + "="*60)
    print("BENCHMARK COMPLETE!")
    print("="*60)

    return all_results


if __name__ == "__main__":
    results = main()
