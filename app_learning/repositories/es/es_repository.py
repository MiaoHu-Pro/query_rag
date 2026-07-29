from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from elasticsearch import AsyncElasticsearch, BadRequestError
from pydantic import BaseModel

from app_learning.config.es_config import es_config
from app_learning.config.meta_config import meta_config
from app_learning.entities.es_record import (
    ESRecordInfo,
    ESSearchResult,
)


class ESBulkIndexError(RuntimeError):
    """Raised when one or more items in an Elasticsearch bulk request fail."""

    def __init__(self, failures: list[dict[str, Any]]):
        self.failures = failures
        preview = ", ".join(
            str(item.get("chunk_id", "unknown"))
            for item in failures[:10]
        )
        super().__init__(
            f"Elasticsearch bulk indexing failed for "
            f"{len(failures)} records: {preview}"
        )


class ESRepository:
    """Persistence boundary for legal chunk records in Elasticsearch."""

    def __init__(
        self,
        client: AsyncElasticsearch,
        index_name: str | None = None,
    ):
        resolved_index_name = index_name or es_config.index_name
        if not resolved_index_name:
            raise ValueError(
                "Elasticsearch index name is empty. "
                "Set ES_INDEX_NAME."
            )

        self.client = client
        self.index_name = resolved_index_name

    async def ensure_index(self) -> None:
        """Create the configured index and YAML-derived mapping if absent."""
        if await self.client.indices.exists(index=self.index_name):
            return

        mappings = {
            "dynamic": False,
            **meta_config.build_es_mapping(),
        }

        try:
            await self.client.indices.create(
                index=self.index_name,
                mappings=mappings,
            )
        except BadRequestError as exc:
            error = (
                exc.body.get("error", {})
                if isinstance(exc.body, dict)
                else {}
            )
            if error.get("type") != "resource_already_exists_exception":
                raise

    @staticmethod
    def _to_record_info(value: Any) -> BaseModel:
        """Convert a chunk dictionary or existing model into ESRecordInfo."""
        if isinstance(value, ESRecordInfo):
            return value
        if isinstance(value, BaseModel):
            value = value.model_dump(exclude_none=True)
        if not isinstance(value, Mapping):
            raise TypeError(
                "Elasticsearch records must be mappings or Pydantic models."
            )
        return ESRecordInfo.from_chunk(dict(value))

    async def bulk_upsert(
        self,
        values: Sequence[Any],
        *,
        batch_size: int = 200,
        refresh: bool = True,
    ) -> int:
        """
        Validate and idempotently index records in bounded bulk requests.

        ``chunk_id`` is used as Elasticsearch ``_id``. Re-importing the same
        law therefore replaces the existing document instead of creating a
        duplicate.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if not values:
            return 0

        success_count = 0
        failures: list[dict[str, Any]] = []

        for start in range(0, len(values), batch_size):
            batch = values[start:start + batch_size]
            operations: list[dict[str, Any]] = []

            for value in batch:
                record_info = self._to_record_info(value)
                document = record_info.to_document()
                operations.append(
                    {
                        "index": {
                            "_index": self.index_name,
                            "_id": document["chunk_id"],
                        }
                    }
                )
                operations.append(document)

            response = await self.client.bulk(
                operations=operations,
                refresh=False,
            )
            response_body = getattr(response, "body", response)
            items = response_body.get("items", [])

            if len(items) != len(batch):
                raise RuntimeError(
                    "Elasticsearch bulk response item count does not "
                    "match the request batch."
                )

            for item in items:
                result = item.get("index", {})
                status = result.get("status", 500)
                if 200 <= status < 300 and "error" not in result:
                    success_count += 1
                    continue

                failures.append(
                    {
                        "chunk_id": result.get("_id"),
                        "status": status,
                        "error": result.get("error"),
                    }
                )

        if refresh and success_count:
            await self.client.indices.refresh(index=self.index_name)

        if failures:
            raise ESBulkIndexError(failures)

        return success_count

    async def search(
        self,
        keyword: str,
        *,
        score_threshold: float | None = None,
        limit: int = 20,
    ) -> list[ESSearchResult]:
        """Run BM25 search over YAML-configured searchable fields."""
        if not keyword.strip():
            return []
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        request: dict[str, Any] = {
            "index": self.index_name,
            "query": {
                "multi_match": {
                    "query": keyword,
                    "fields": meta_config.es_search_fields(),
                }
            },
            "size": limit,
        }
        if score_threshold is not None:
            request["min_score"] = score_threshold

        response = await self.client.search(**request)
        response_body = getattr(response, "body", response)

        return [
            ESSearchResult(
                record=ESRecordInfo.model_validate(hit["_source"]),
                score=hit.get("_score"),
            )
            for hit in response_body.get("hits", {}).get("hits", [])
        ]
