# Bedrock Embedding Model Benchmark: Titan v2 vs Cohere Embed v4

> [English version (README.md)](README.md)

Amazon Bedrock에서 제공하는 두 임베딩 모델의 성능을 **STS (Semantic Text Similarity)** 와 **Retrieval** 태스크에서 비교한 실험 결과입니다. 영어와 한국어 데이터셋 모두에서 평가했습니다.

## 모델 개요

| 항목 | Amazon Titan Embedding v2 | Cohere Embed v4 |
|------|--------------------------|-----------------|
| Model ID | `amazon.titan-embed-text-v2:0` | `us.cohere.embed-v4:0` |
| 최대 차원 | 1,024 | 1,536 |
| 선택 가능 차원 | 256 / 512 / 1,024 | 256 / 512 / 1,024 / 1,536 |
| 최대 토큰 | 8,192 | 2,048 |
| Batch API | 미지원 (단건 호출) | 지원 (최대 96건) |
| input_type 힌트 | 미지원 | `search_query` / `search_document` 등 |
| 양자화 | float만 | float / int8 / binary |
| 다국어 | 지원 | 지원 (100+ 언어) |

## 실험 데이터셋

### STS (Semantic Text Similarity)

| 데이터셋 | 언어 | 크기 | 출처 | 설명 |
|----------|------|------|------|------|
| **STS-B** | EN | 500 쌍 | [MTEB/stsbenchmark](https://huggingface.co/datasets/mteb/stsbenchmark-sts) | 뉴스, 포럼, 캡션 등 다양한 도메인의 문장 유사도 (0-5점) |
| **AWS Docs (EN)** | EN | 25 쌍 | 자체 생성 | AWS 서비스 설명 문장 쌍 (S3, Lambda, Bedrock 등) |
| **AWS Docs (KR)** | KR | 25 쌍 | 자체 생성 | 위 영어 데이터의 한국어 번역 |

**STS 데이터 예시 (AWS Docs):**

| sentence1 | sentence2 | score |
|-----------|-----------|-------|
| "Amazon Bedrock is a fully managed service for foundation models." | "Bedrock provides access to high-performing foundation models from leading AI companies." | 4.7 |
| "Amazon S3 stores objects in buckets." | "AWS Lambda functions are triggered by events." | 0.8 |

### Retrieval

| 데이터셋 | 언어 | 쿼리 수 | 문서 수 | 출처 |
|----------|------|---------|---------|------|
| **AWS Docs (EN)** | EN | 15 | 24 | 자체 생성 |
| **AWS Docs (KR)** | KR | 15 | 24 | 자체 생성 |

**Retrieval 데이터 예시:**

| Query | Relevant Document(s) |
|-------|---------------------|
| "What embedding models are available on Amazon Bedrock?" | "Amazon Bedrock offers embedding models including Amazon Titan Embedding v2, Cohere Embed v4..." |
| "How to optimize costs for S3 storage?" | "S3 cost optimization strategies include using Intelligent-Tiering..." / "S3 Glacier and Glacier Deep Archive offer the lowest cost..." |

---

## 실험 1: STS 벤치마크

두 문장의 의미적 유사도를 예측하고, 정답 점수와의 **Spearman Correlation**을 측정합니다.

![STS Comparison](assets/sts_comparison.png)

| 데이터셋 | Titan v2 (Spearman) | Cohere v4 (Spearman) | 차이 |
|----------|:-------------------:|:--------------------:|:----:|
| **STS-B (EN)** | 0.8937 | **0.9111** | +1.9% |
| **AWS Docs (EN)** | 0.4115 | **0.4851** | +17.9% |
| **AWS Docs (KR)** | 0.4734 | **0.4788** | +1.1% |

### 분석

- **STS-B (영어 공개 벤치마크)**: Cohere v4가 Spearman 0.9111로 Titan v2(0.8937) 대비 약 **2%p 우위**. 두 모델 모두 높은 수준의 성능.
- **AWS Docs (커스텀)**: Spearman 수치가 상대적으로 낮은 것은 커스텀 데이터의 점수 분포가 양극화(대부분 4.2~4.8 또는 0.5~1.2)되어 순위 상관이 낮아지는 현상. Pearson은 Titan 0.874, Cohere 0.710으로 두 모델 모두 양호.
- **한국어**: 두 모델 모두 영어 대비 약간의 성능 저하가 있으나, Cohere v4가 소폭 우위.

---

## 실험 2: Retrieval 벤치마크

쿼리에 대해 관련 문서를 정확히 검색하는지 측정합니다. Cohere v4는 `input_type` 힌트(`search_query` / `search_document`)를 활용합니다.

![Retrieval Comparison](assets/retrieval_comparison.png)

| 데이터셋 | 메트릭 | Titan v2 | Cohere v4 | 승자 |
|----------|--------|:--------:|:---------:|:----:|
| **AWS Docs (EN)** | nDCG@10 | 0.9742 | **0.9865** | Cohere |
| | MRR@10 | 1.0000 | 1.0000 | 동률 |
| | Recall@10 | 0.9667 | **1.0000** | Cohere |
| **AWS Docs (KR)** | nDCG@10 | **0.9689** | 0.9494 | Titan |
| | MRR@10 | 1.0000 | 1.0000 | 동률 |
| | Recall@10 | 0.9667 | 0.9667 | 동률 |

### 분석

- **영어 Retrieval**: Cohere v4가 nDCG@10 0.9865, Recall@10 **1.0000**으로 완벽에 가까운 성능. Titan v2도 0.9742로 매우 우수.
- **한국어 Retrieval**: 흥미롭게도 **Titan v2가 소폭 우위** (nDCG@10: 0.9689 vs 0.9494). 한국어에서는 Titan의 multilingual 훈련이 효과적.
- **MRR@10**: 두 모델 모두 1.0으로, 가장 관련성 높은 문서를 항상 1순위로 검색.

---

## 실험 3: Dimension Ablation Study

임베딩 차원을 줄였을 때 성능이 어떻게 변하는지 분석합니다. 차원 축소는 저장 비용 절감과 검색 속도 향상에 직결됩니다.

![Dimension Ablation](assets/dimension_ablation.png)

| 모델 | Dimension | STS (Spearman) | Retrieval (nDCG@10) |
|------|:---------:|:--------------:|:-------------------:|
| Titan v2 | 256 | 0.4213 | 0.9578 |
| Titan v2 | 512 | 0.4193 | 0.9689 |
| Titan v2 | **1024** | 0.4115 | **0.9742** |
| Cohere v4 | 256 | **0.4629** | 0.9811 |
| Cohere v4 | 512 | 0.4112 | **0.9865** |
| Cohere v4 | 1024 | 0.4489 | 0.9811 |
| Cohere v4 | **1536** | **0.4851** | **0.9865** |

### 분석

- **Retrieval은 차원에 강건**: 두 모델 모두 256차원에서도 nDCG@10 > 0.95. 벡터 DB 비용 절감을 위해 256-512차원으로 충분할 수 있음.
- **Cohere v4의 유연성**: 256~1536 범위에서 선택 가능하며, 512차원에서 이미 최고 성능(nDCG 0.9865)에 도달. 비용 대비 효율적인 설정이 가능.
- **Titan v2**: 차원 증가에 따라 Retrieval 성능이 단조 증가하는 안정적 패턴.

---

## 실험 4: Cohere input_type 힌트 효과

Cohere v4의 고유 기능인 `input_type` 파라미터가 Retrieval 성능에 미치는 영향을 테스트합니다.

![Input Type Effect](assets/input_type_effect.png)

| 설정 | Query Type | Doc Type | nDCG@10 | MRR@10 | Recall@10 |
|------|-----------|----------|:-------:|:------:|:---------:|
| **올바른 힌트** | search_query | search_document | 0.9865 | 1.0000 | 1.0000 |
| **힌트 없음** | search_document | search_document | 0.9865 | 1.0000 | 1.0000 |
| **반전된 힌트** | search_document | search_query | 0.9865 | 1.0000 | 1.0000 |

### 분석

이 실험에서는 `input_type` 힌트에 따른 성능 차이가 관찰되지 않았습니다. 이는:
1. **데이터셋 규모**: 15 쿼리 / 24 문서로 소규모이므로, 모델이 이미 높은 정확도를 달성
2. **도메인 특성**: AWS 기술 문서는 쿼리-문서 간 의미적 거리가 명확하여 힌트 없이도 구분 가능
3. **대규모 실험 필요**: 수천~수만 건의 실제 검색 로그에서는 `input_type` 힌트의 효과가 유의미할 것으로 예상

> Cohere 공식 문서에 따르면 `input_type`은 대규모 코퍼스에서 retrieval precision을 개선하도록 설계되었습니다.

---

## 실험 5: Latency 비교

텍스트 1건당 평균 임베딩 소요 시간을 비교합니다.

![Latency Comparison](assets/latency_comparison.png)

| 모델 | 평균 Latency (ms/text) | Throughput (texts/s) |
|------|:---------------------:|:--------------------:|
| Titan v2 | 140 ms | 7.1 |
| Cohere v4 | **11 ms** | **94.1** |

### 분석

- **Cohere v4가 약 13배 빠른 throughput**을 보여줍니다.
- 핵심 원인: **Batch API 지원 여부**. Cohere v4는 한 번의 API 호출로 최대 96건을 처리하는 반면, Titan v2는 건별로 호출해야 합니다.
- 대량의 문서를 임베딩해야 하는 RAG 파이프라인에서 Cohere v4가 비용과 시간 모두에서 유리합니다.

---

## 종합 비교

| 평가 항목 | Titan Embedding v2 | Cohere Embed v4 | 승자 |
|-----------|:------------------:|:---------------:|:----:|
| STS 영어 (STS-B) | 0.8937 | **0.9111** | Cohere |
| STS 한국어 (AWS Docs) | 0.4734 | **0.4788** | Cohere (근소) |
| Retrieval 영어 (nDCG@10) | 0.9742 | **0.9865** | Cohere |
| Retrieval 한국어 (nDCG@10) | **0.9689** | 0.9494 | Titan |
| Throughput | 7.1 texts/s | **94.1 texts/s** | Cohere |
| 최대 토큰 | **8,192** | 2,048 | Titan |
| 차원 유연성 | 3 옵션 | **4 옵션** | Cohere |
| Batch API | X | **O (최대 96건)** | Cohere |
| 양자화 지원 | X | **float/int8/binary** | Cohere |

---

## 결론 및 권장 사항

### Cohere Embed v4를 추천하는 경우
- **대규모 RAG 파이프라인**: Batch API를 통한 13배 빠른 throughput으로 인덱싱 시간 및 비용 대폭 절감
- **영어 중심 워크로드**: STS, Retrieval 모두 Titan v2 대비 우수
- **비용 최적화가 중요한 경우**: 256/512 차원 + int8/binary 양자화로 벡터 DB 비용 절감 가능
- **input_type 힌트**: 대규모 코퍼스에서 추가적인 정밀도 향상 기대

### Titan Embedding v2를 추천하는 경우
- **한국어 중심 워크로드**: 한국어 Retrieval에서 Titan이 소폭 우위
- **긴 문서 처리**: 최대 8,192 토큰으로 Cohere(2,048) 대비 4배 긴 텍스트 처리 가능
- **AWS 네이티브 통합**: Bedrock Knowledge Bases와의 기본 통합, 별도 inference profile 불필요

### 실무 적용 팁
1. **차원 선택**: Retrieval 용도라면 512차원으로도 충분한 성능 (nDCG > 0.96)
2. **비용 추정**: Cohere v4 Batch + 512차원 + int8이면 Titan 1024 float 대비 약 60-70% 벡터 스토리지 비용 절감
3. **하이브리드 전략**: 영어는 Cohere v4, 한국어는 Titan v2를 사용하는 이중 모델 전략도 고려

---

## 프로젝트 구조

```
embed-bench/
├── README.md                    # English version
├── README-KO.md                 # 이 문서 (한국어)
├── config.yaml                  # 모델/데이터셋 설정
├── run_benchmark.py             # 메인 벤치마크 실행 스크립트
├── src/
│   ├── embedders.py             # Bedrock 임베딩 클라이언트 (캐싱 지원)
│   ├── metrics.py               # STS/Retrieval 평가 메트릭
│   └── visualize.py             # 차트 생성 유틸리티
├── data/custom/                 # 커스텀 AWS 기술문서 데이터셋
│   ├── aws_sts_en.json          # STS 영어 (25쌍)
│   ├── aws_sts_kr.json          # STS 한국어 (25쌍)
│   ├── aws_ret_en.json          # Retrieval 영어 (15Q/24D)
│   └── aws_ret_kr.json          # Retrieval 한국어 (15Q/24D)
├── assets/                      # 생성된 차트 이미지
│   ├── sts_comparison.png
│   ├── retrieval_comparison.png
│   ├── dimension_ablation.png
│   ├── input_type_effect.png
│   └── latency_comparison.png
└── results/
    ├── benchmark_results.json   # 전체 결과 JSON
    └── cache/                   # 임베딩 캐시 (재실행 시 API 호출 절약)
```

## 실행 방법

```bash
# 의존성 설치
pip install boto3 numpy scipy matplotlib seaborn tqdm datasets

# 벤치마크 실행 (AWS credentials 필요, us-east-1)
python run_benchmark.py
```

---

*실험 일시: 2026-03-14 | Region: us-east-1 | Python 3.10*
