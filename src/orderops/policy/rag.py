"""SOP 政策混合检索引擎：BM25 + 离线 Subword TF-IDF（可插拔向量后端）+ RRF 倒数排名融合。"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from orderops.config import Settings, get_settings
from orderops.policy.loader import PolicyClause, load_sop_clauses

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_ZH_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_CLAUSE_ID_RE = re.compile(r"POL-[A-Z]+-\d{3}", re.IGNORECASE)


def tokenize_zh_en(text: str) -> list[str]:
    """零外部词典依赖的中英混合分词器：英文词元 + 中文单字与邻接二元组。"""
    lowered = text.lower()
    tokens: list[str] = []
    tokens.extend(_ASCII_TOKEN_RE.findall(lowered))

    for seq in _ZH_SEQ_RE.findall(lowered):
        chars = list(seq)
        tokens.extend(chars)
        for idx in range(len(chars) - 1):
            tokens.append(chars[idx] + chars[idx + 1])

    return tokens


class BaseEmbedder(Protocol):
    """可插拔文本向量化协议（支持离线 TF-IDF / FastEmbed / OpenAI）。"""

    def fit(self, texts: list[str]) -> np.ndarray:
        """对语料建立索引并返回归一化文档矩阵 (N, D)。"""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """将查询文本编码为 L2 归一化向量 (D,)。"""
        ...


class SubwordTfidfEmbedder:
    """零付费、零 GPU 依赖的离线子词（字 2-3gram + 词元）TF-IDF 向量器。"""

    def __init__(self, max_features: int = 4096) -> None:
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)

    @staticmethod
    def _extract_subwords(text: str) -> list[str]:
        tokens = tokenize_zh_en(text)
        compact = re.sub(r"\s+", "", text.lower())
        char_grams: list[str] = []
        for n in (2, 3):
            if len(compact) >= n:
                char_grams.extend(compact[i : i + n] for i in range(len(compact) - n + 1))
        return tokens + char_grams

    def fit(self, texts: list[str]) -> np.ndarray:
        doc_tokens = [self._extract_subwords(t) for t in texts]
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            df.update(set(toks))

        most_common = df.most_common(self.max_features)
        self.vocab = {term: idx for idx, (term, _) in enumerate(most_common)}
        num_docs = len(texts)
        dim = len(self.vocab)
        if dim == 0:
            self.idf = np.zeros((0,), dtype=np.float32)
            return np.zeros((num_docs, 0), dtype=np.float32)

        idf_arr = np.zeros((dim,), dtype=np.float32)
        for term, idx in self.vocab.items():
            idf_arr[idx] = math.log((1.0 + num_docs) / (1.0 + df[term])) + 1.0
        self.idf = idf_arr

        matrix = np.zeros((num_docs, dim), dtype=np.float32)
        for row_idx, toks in enumerate(doc_tokens):
            matrix[row_idx] = self._vectorize_tokens(toks)
        return matrix

    def embed_query(self, text: str) -> np.ndarray:
        return self._vectorize_tokens(self._extract_subwords(text))

    def _vectorize_tokens(self, tokens: list[str]) -> np.ndarray:
        dim = len(self.vocab)
        if dim == 0:
            return np.zeros((0,), dtype=np.float32)
        vec = np.zeros((dim,), dtype=np.float32)
        counts = Counter(t for t in tokens if t in self.vocab)
        for term, freq in counts.items():
            idx = self.vocab[term]
            vec[idx] = (1.0 + math.log(freq)) * float(self.idf[idx])
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec


class OpenAIEmbedder:
    """可选的 OpenAI 兼容远程 Embedding 后端（仅在显式配置时启用）。"""

    def __init__(self, settings: Settings) -> None:
        from langchain_openai import OpenAIEmbeddings

        from orderops.llm import build_httpx_client

        self._client = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            http_client=build_httpx_client(settings),
        )

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 0 else arr
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def fit(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(self._client.embed_documents(texts), dtype=np.float32)
        return self._normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(self._client.embed_query(text), dtype=np.float32)
        return self._normalize(vec)


class FastEmbedEmbedder:
    """可选的本地 FastEmbed 向量后端（未安装 fastembed 时自动提示或回退）。"""

    def __init__(self) -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        self._model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")

    def fit(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1.0, norms)

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(next(iter(self._model.embed([text]))), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


def create_embedder(
    backend: str | None = None,
    settings: Settings | None = None,
) -> BaseEmbedder:
    """按配置创建可插拔向量后端，默认使用零外部依赖 SubwordTfidfEmbedder。"""
    cfg = settings or get_settings()
    chosen = (backend or cfg.embedding_backend).lower()
    if chosen == "openai":
        return OpenAIEmbedder(cfg)
    if chosen == "fastembed":
        try:
            return FastEmbedEmbedder()
        except ImportError:
            return SubwordTfidfEmbedder()
    return SubwordTfidfEmbedder()


class RetrievedPolicyClause(BaseModel):
    """混合检索命中的单条政策条款及双路打分明细。"""

    clause: PolicyClause
    rrf_score: float = Field(..., description="RRF 融合总分")
    bm25_rank: int = Field(..., description="BM25 稀疏检索排名（从 1 开始）")
    vector_rank: int = Field(..., description="向量稠密检索排名（从 1 开始）")
    vector_score: float = Field(..., description="余弦相似度")


class PolicyHybridRAG:
    """企业售后 SOP 混合检索器（BM25 + 向量 + RRF + 精确条款号加权）。"""

    def __init__(
        self,
        sop_dir: Path | str | None = None,
        *,
        embedder: BaseEmbedder | None = None,
        rrf_k: int = 60,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.sop_dir = Path(sop_dir) if sop_dir else cfg.resolved_sop_dir
        self.rrf_k = rrf_k
        self.clauses = load_sop_clauses(self.sop_dir)
        self.corpus_texts = [c.to_search_text() for c in self.clauses]
        self.tokenized_corpus = [tokenize_zh_en(text) for text in self.corpus_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        self.embedder: BaseEmbedder = embedder or create_embedder(settings=cfg)
        self.doc_matrix = self.embedder.fit(self.corpus_texts)

    def search(self, query: str, top_k: int = 4) -> list[RetrievedPolicyClause]:
        """执行 BM25 + 向量双路检索并用 RRF 融合排序，返回 Top-K 条款。"""
        if not self.clauses or top_k <= 0:
            return []

        q_tokens = tokenize_zh_en(query)
        bm25_scores = np.array(self.bm25.get_scores(q_tokens), dtype=np.float32)

        if self.doc_matrix.shape[1] > 0:
            q_vec = self.embedder.embed_query(query)
            vec_scores = self.doc_matrix @ q_vec
        else:
            vec_scores = np.zeros((len(self.clauses),), dtype=np.float32)

        bm25_order = np.argsort(-bm25_scores, kind="mergesort")
        vec_order = np.argsort(-vec_scores, kind="mergesort")

        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_ranks = {int(idx): rank + 1 for rank, idx in enumerate(vec_order)}

        explicit_ids = {m.upper() for m in _CLAUSE_ID_RE.findall(query)}
        results: list[RetrievedPolicyClause] = []

        for idx, clause in enumerate(self.clauses):
            b_rank = bm25_ranks[idx]
            v_rank = vec_ranks[idx]
            rrf = (1.0 / (self.rrf_k + b_rank)) + (1.0 / (self.rrf_k + v_rank))
            if clause.clause_id.upper() in explicit_ids:
                rrf += 0.5
            results.append(
                RetrievedPolicyClause(
                    clause=clause,
                    rrf_score=round(float(rrf), 6),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                    vector_score=round(float(vec_scores[idx]), 4),
                )
            )

        results.sort(key=lambda item: (-item.rrf_score, item.bm25_rank, item.vector_rank))
        return results[:top_k]

    @staticmethod
    def format_context(results: list[RetrievedPolicyClause]) -> str:
        """将召回条款格式化为带精确条款编号的 Prompt 上下文。"""
        if not results:
            return "（未检索到匹配政策条款）"
        blocks: list[str] = []
        for item in results:
            c = item.clause
            blocks.append(f"### [{c.clause_id}] {c.title}\n{c.content}")
        return "\n\n".join(blocks)
