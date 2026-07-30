from __future__ import annotations

from app_learning.query_process.agent.state import QueryGraphState


def node_es_keywords_search(
    state: QueryGraphState,
) -> dict[str, list]:
    """
    Placeholder for Elasticsearch BM25 legal-text retrieval.

    The implementation must return only its branch-specific field because it
    can run in parallel with semantic retrieval during hybrid search.
    """
    return {"keywords_searched_chunks": []}
