from __future__ import annotations

from typing import Any

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from app_learning.config.es_config import es_config
from app_learning.config.meta_config import meta_config
from app_learning.clients.es_utils import es_client_manager
from app_learning.core.logger import logger
from app_learning.import_process.agent.state import ImportGraphState





def _ensure_index(
    client: Elasticsearch,
    index_name: str,
) -> None:
    if client.indices.exists(index=index_name):
        return

    mapping = meta_config.build_es_mapping()

    client.indices.create(
        index=index_name,
        mappings=mapping,
    )

    logger.info(
        "Created Elasticsearch index: %s",
        index_name,
    )


def _build_bulk_actions(
    chunks: list[dict[str, Any]],
    index_name: str,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []

    for chunk in chunks:
        validated = meta_config.validate_es_record(
            chunk,
            reject_unknown=False,
        )

        chunk_id = validated["chunk_id"]

        actions.append(
            {
                "_op_type": "index",
                "_index": index_name,
                "_id": chunk_id,
                "_source": validated,
            }
        )

    return actions


def node_import_es(
    state: ImportGraphState,
) -> dict[str, Any]:
    """
    Store parent and child chunks in Elasticsearch.

    Elasticsearch is the authoritative chunk-text store and
    provides BM25 retrieval.
    """
    task_id = state.get("task_id", "unknown")
    chunks = state.get("chunks", [])

    if not chunks:
        raise ValueError(
            f"No chunks found for Elasticsearch import. "
            f"task_id={task_id}"
        )

    index_name = es_config.index_name

    # 初始化 Elasticsearch 客户端。
    es_client_manager.init()

    # 获取已经初始化的客户端。
    client = es_client_manager.get_client()


    try:
        _ensure_index(client, index_name)

        actions = _build_bulk_actions(
            chunks=chunks,
            index_name=index_name,
        )

        success_count, errors = bulk(
            client,
            actions,
            raise_on_error=False,
            raise_on_exception=False,
            refresh="wait_for",
        )

        if errors:
            logger.error(
                "Some Elasticsearch records failed. "
                "task_id=%s, error_count=%s",
                task_id,
                len(errors),
            )

            raise RuntimeError(
                f"Elasticsearch import partially failed: "
                f"{len(errors)} records"
            )

        logger.info(
            "Elasticsearch import completed. "
            "task_id=%s, index=%s, count=%s",
            task_id,
            index_name,
            success_count,
        )

        return {
            "es_import_success": True,
            "es_imported_count": success_count,
            "es_index_name": index_name,
        }

    except Exception:
        logger.exception(
            "Elasticsearch import failed. task_id=%s",
            task_id,
        )
        raise

    finally:
        client.close()