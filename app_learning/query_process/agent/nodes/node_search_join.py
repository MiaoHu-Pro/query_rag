from __future__ import annotations

from typing import Any

from app_learning.core.logger import logger
from app_learning.query_process.agent.state import QueryGraphState


def node_search_join(state: QueryGraphState) -> dict[str, Any]:
    """
    Synchronize the selected local-retrieval branches.

    This node intentionally does not merge or rank records. Its graph position
    is the synchronization barrier:

    - semantic-only search reaches it after the Milvus node;
    - keyword-only search reaches it after the Elasticsearch node;
    - hybrid search reaches it only after both parallel branches finish.

    The following conditional route sends hybrid results through RRF and sends
    a single result list directly to reranking.
    """
    logger.info(
        f"Local search branches joined: "
        f"session_id={state.get('session_id', 'unknown')}, "
        f"search_type={state.get('search_type')}, "
        f"semantic_count="
        f"{len(state.get('semantic_searched_chunks', []))}, "
        f"keyword_count="
        f"{len(state.get('keywords_searched_chunks', []))}"
    )
    # Returning an empty update avoids rewriting state keys produced by the
    # parallel branches. LangGraph already carries their values forward.
    return {}

