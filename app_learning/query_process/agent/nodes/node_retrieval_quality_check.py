from __future__ import annotations

import math
from typing import Any

from app_learning.core.logger import logger
from app_learning.query_process.agent.state import QueryGraphState


# ``node_rerank`` currently requests normalized scores in the range [0, 1].
# This is a conservative starting point, not a universal relevance constant.
# It should later be calibrated against labelled legal-query evaluation data.
MIN_RERANK_SCORE = 0.35


def _usable_documents(state: QueryGraphState) -> list[dict[str, Any]]:
    """Return reranked records that contain non-empty evidence text."""
    documents = state.get("reranked_docs", [])
    if not isinstance(documents, list):
        return []
    return [
        document
        for document in documents
        if (
            isinstance(document, dict)
            and isinstance(document.get("text"), str)
            and document["text"].strip()
        )
    ]


def node_retrieval_quality_check(
    state: QueryGraphState,
) -> dict[str, Any]:
    """
    Decide whether retrieved evidence is strong enough for answer generation.

    Elasticsearch BM25 scores and Milvus cosine scores are not directly
    comparable, so this gate runs after cross-encoder reranking. The gate uses
    the normalized top reranker score and also requires non-empty evidence.

    If evidence is insufficient, the graph performs at most one network
    fallback. ``network_fallback_used`` prevents an infinite
    rerank -> quality check -> network search loop.
    """
    documents = _usable_documents(state)
    if not documents:
        reason = "No reranked document contains usable evidence text."
        logger.warning(
            f"Retrieval quality check failed: "
            f"session_id={state.get('session_id', 'unknown')}, "
            f"reason={reason}"
        )
        return {
            "retrieval_is_sufficient": False,
            "retrieval_failure_reason": reason,
        }

    top_score = documents[0].get("score")
    if (
        not isinstance(top_score, (int, float))
        or isinstance(top_score, bool)
        or not math.isfinite(float(top_score))
    ):
        reason = "The top reranked document has no valid relevance score."
        logger.warning(
            f"Retrieval quality check failed: "
            f"session_id={state.get('session_id', 'unknown')}, "
            f"reason={reason}"
        )
        return {
            "retrieval_is_sufficient": False,
            "retrieval_failure_reason": reason,
        }

    normalized_score = float(top_score)
    is_sufficient = normalized_score >= MIN_RERANK_SCORE
    reason = (
        ""
        if is_sufficient
        else (
            f"Top reranker score {normalized_score:.4f} is below "
            f"the current threshold {MIN_RERANK_SCORE:.4f}."
        )
    )
    logger.info(
        f"Retrieval quality evaluated: "
        f"session_id={state.get('session_id', 'unknown')}, "
        f"top_score={normalized_score:.4f}, "
        f"sufficient={is_sufficient}, "
        f"network_fallback_used="
        f"{state.get('network_fallback_used', False)}"
    )
    return {
        "retrieval_is_sufficient": is_sufficient,
        "retrieval_failure_reason": reason,
    }

