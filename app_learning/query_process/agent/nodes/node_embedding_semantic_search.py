from __future__ import annotations

from app_learning.query_process.agent.state import QueryGraphState


def node_embedding_semantic_search(
    state: QueryGraphState,
) -> dict[str, list]:
    """
    Placeholder for BGE query embedding and Milvus dense-vector search.

    The implementation must return only its branch-specific field because it
    can run in parallel with Elasticsearch during hybrid search.
    """
    return {"semantic_searched_chunks": []}
