import copy
from typing import List, Literal

from typing_extensions import TypedDict

class QueryGraphState(TypedDict):
    """
    Shared state passed through the legal-document query workflow.

    Parallel retrieval nodes must return partial dictionaries and update only
    their own result field. For example, the semantic node writes
    ``semantic_searched_chunks`` while the Elasticsearch node writes
    ``keywords_searched_chunks``. This prevents concurrent LangGraph branches
    from attempting to update the same state key.
    """
    session_id: str
    original_query: str
    law_clause_from_query: str


    # Search planning and retrieval results.
    search_type: Literal[
        "semantic_search",
        "es_keywords_search",
        "hybrid_search",
    ]
    semantic_searched_chunks: list
    keywords_searched_chunks: list
    hybrid_searched_chunks: list
    # Deprecated misspelling retained temporarily for older callers.
    hybird_searched_chunks: list
    network_searched_docs: list
    retrieval_candidates: list

    # Fusion, reranking, and fallback decisions.
    rrf_chunks: list
    reranked_docs: list
    retrieval_is_sufficient: bool
    retrieval_failure_reason: str
    network_fallback_used: bool

    # Answer generation.
    prompt: str
    answer: str

    # Supporting query information.
    query_key_terms: List[str]

    rewritten_query: str

    history: list
    is_stream: bool


# ========================
# 默认状态（全部为空）
# ========================
query_graph_default_state: QueryGraphState = {
    "session_id": "",
    "original_query": "",
    "semantic_searched_chunks": [],
    "keywords_searched_chunks": [],
    "network_searched_docs": [],
    "hybrid_searched_chunks": [],
    "hybird_searched_chunks": [],
    "retrieval_candidates": [],
    "search_type": "hybrid_search",
    "rrf_chunks": [],
    "reranked_docs": [],
    "retrieval_is_sufficient": False,
    "retrieval_failure_reason": "",
    "network_fallback_used": False,
    "prompt": "",
    "answer": "",
    "query_keywords": [],
    "rewritten_query": "",
    "history": [],
    "is_stream": False
}


# ========================
# 创建默认状态（可覆盖）
# ========================
def create_query_default_state(**overrides) -> QueryGraphState:
    """
    创建查询流程的默认状态，支持覆盖字段
    """
    state = copy.deepcopy(query_graph_default_state)
    state.update(overrides)
    return state


# ========================
# 获取干净状态
# ========================
def get_query_default_state() -> QueryGraphState:
    return copy.deepcopy(query_graph_default_state)


# ========================
# ✅ 状态复制函数（你要的）
# ========================
def copy_query_state(state: QueryGraphState, **overrides) -> QueryGraphState:
    """
    复制现有状态并可覆盖字段，深拷贝，不污染原数据
    """
    new_state = copy.deepcopy(state)
    new_state.update(overrides)
    return new_state


if __name__ == "__main__":
    # 测试
    state = create_query_default_state(
        session_id="test_001",
        original_query="华为P60怎么样?",
        is_stream=False
    )
    print("初始化状态：", state)

    # 复制状态
    new_state = copy_query_state(
        state,
        original_query="修改后的问题"
    )
    print("复制后的状态：", new_state)
