"""Bedrock embedding model clients with caching support."""

import json
import hashlib
import time
from pathlib import Path
from dataclasses import dataclass

import boto3
import numpy as np


@dataclass(frozen=True)
class EmbeddingResult:
    model_name: str
    texts: tuple
    embeddings: np.ndarray
    dimension: int
    latency_ms: float
    embedding_type: str = "float"


def _cache_key(model_id: str, text: str, dimension: int, emb_type: str = "float") -> str:
    raw = f"{model_id}:{text}:{dimension}:{emb_type}"
    return hashlib.sha256(raw.encode()).hexdigest()


class EmbeddingCache:
    def __init__(self, cache_dir: str = "results/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> np.ndarray | None:
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            return np.load(path)
        return None

    def put(self, key: str, embedding: np.ndarray) -> None:
        path = self.cache_dir / f"{key}.npy"
        np.save(path, embedding)


class TitanV2Embedder:
    def __init__(self, region: str = "us-east-1", dimension: int = 1024,
                 normalize: bool = True, cache: EmbeddingCache | None = None):
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = "amazon.titan-embed-text-v2:0"
        self.dimension = dimension
        self.normalize = normalize
        self.cache = cache
        self.display_name = "Titan Embedding v2"

    def embed_single(self, text: str) -> np.ndarray:
        if self.cache:
            key = _cache_key(self.model_id, text, self.dimension)
            cached = self.cache.get(key)
            if cached is not None:
                return cached

        body = json.dumps({
            "inputText": text,
            "dimensions": self.dimension,
            "normalize": self.normalize,
        })
        resp = self.client.invoke_model(
            modelId=self.model_id, body=body, contentType="application/json"
        )
        data = json.loads(resp["body"].read())
        emb = np.array(data["embedding"], dtype=np.float32)

        if self.cache:
            self.cache.put(key, emb)
        return emb

    def embed_batch(self, texts: list[str], show_progress: bool = False) -> EmbeddingResult:
        from tqdm import tqdm
        iterator = tqdm(texts, desc=f"{self.display_name} (dim={self.dimension})") if show_progress else texts

        start = time.perf_counter()
        embeddings = [self.embed_single(t) for t in iterator]
        elapsed_ms = (time.perf_counter() - start) * 1000

        return EmbeddingResult(
            model_name=self.display_name,
            texts=tuple(texts),
            embeddings=np.stack(embeddings),
            dimension=self.dimension,
            latency_ms=elapsed_ms,
        )


class CohereV4Embedder:
    def __init__(self, region: str = "us-east-1", dimension: int = 1536,
                 embedding_type: str = "float", cache: EmbeddingCache | None = None):
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = "us.cohere.embed-v4:0"
        self.dimension = dimension
        self.embedding_type = embedding_type
        self.cache = cache
        self.display_name = "Cohere Embed v4"

    def _build_body(self, texts: list[str], input_type: str) -> str:
        body = {
            "texts": texts,
            "input_type": input_type,
            "embedding_types": [self.embedding_type],
        }
        if self.dimension < 1536:
            body["truncate"] = "END"
        return json.dumps(body)

    def embed_single(self, text: str, input_type: str = "search_document") -> np.ndarray:
        if self.cache:
            key = _cache_key(self.model_id, text, self.dimension, self.embedding_type)
            cached = self.cache.get(key)
            if cached is not None:
                return cached

        body = self._build_body([text], input_type)
        resp = self.client.invoke_model(
            modelId=self.model_id, body=body, contentType="application/json"
        )
        data = json.loads(resp["body"].read())
        emb_data = data["embeddings"][self.embedding_type][0]
        emb = np.array(emb_data, dtype=np.float32)

        # Truncate to requested dimension if needed
        if len(emb) > self.dimension:
            emb = emb[:self.dimension]
            emb = emb / np.linalg.norm(emb)

        if self.cache:
            self.cache.put(key, emb)
        return emb

    def embed_batch(self, texts: list[str], input_type: str = "search_document",
                    show_progress: bool = False) -> EmbeddingResult:
        from tqdm import tqdm

        # Cohere API supports batch up to 96 texts
        batch_size = 96
        all_embeddings = []
        start = time.perf_counter()

        chunks = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        iterator = tqdm(chunks, desc=f"{self.display_name} (dim={self.dimension}, {self.embedding_type})") if show_progress else chunks

        for chunk in iterator:
            # Check cache first for each text
            uncached_texts = []
            uncached_indices = []
            chunk_embeddings = [None] * len(chunk)

            if self.cache:
                for i, text in enumerate(chunk):
                    key = _cache_key(self.model_id, text, self.dimension, self.embedding_type)
                    cached = self.cache.get(key)
                    if cached is not None:
                        chunk_embeddings[i] = cached
                    else:
                        uncached_texts.append(text)
                        uncached_indices.append(i)
            else:
                uncached_texts = chunk
                uncached_indices = list(range(len(chunk)))

            if uncached_texts:
                body = self._build_body(uncached_texts, input_type)
                resp = self.client.invoke_model(
                    modelId=self.model_id, body=body, contentType="application/json"
                )
                data = json.loads(resp["body"].read())
                emb_list = data["embeddings"][self.embedding_type]

                for idx, emb_data in zip(uncached_indices, emb_list):
                    emb = np.array(emb_data, dtype=np.float32)
                    if len(emb) > self.dimension:
                        emb = emb[:self.dimension]
                        emb = emb / np.linalg.norm(emb)
                    chunk_embeddings[idx] = emb

                    if self.cache:
                        key = _cache_key(self.model_id, chunk[idx], self.dimension, self.embedding_type)
                        self.cache.put(key, emb)

            all_embeddings.extend(chunk_embeddings)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return EmbeddingResult(
            model_name=self.display_name,
            texts=tuple(texts),
            embeddings=np.stack(all_embeddings),
            dimension=self.dimension,
            latency_ms=elapsed_ms,
            embedding_type=self.embedding_type,
        )
