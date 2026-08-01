import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app_learning.config.meta_config import meta_config
from app_learning.entities.es_record import ESRecordInfo
from app_learning.entities.milvus_record import MilvusRecordInfo
from app_learning.import_process.agent.nodes.node_import_es import (
    node_import_es,
)
from app_learning.repositories.es.es_repository import (
    ESBulkIndexError,
    ESRepository,
)


def _chunk(chunk_id: str = "chunk-1") -> dict:
    return {
        "chunk_id": chunk_id,
        "parent_id": "parent-1",
        "law_id": "gdpr",
        "law_title": "General Data Protection Regulation",
        "document_hash": "a" * 64,
        "chunk_hash": "b" * 64,
        "text": "Processing shall be lawful only if one condition applies.",
        "extra_field": "ignored",
    }


class FakeIndices:
    def __init__(self, *, exists: bool = False):
        self.index_exists = exists
        self.created = []
        self.refreshed = []
        self.mapping_updates = []

    async def exists(self, *, index):
        return self.index_exists

    async def create(self, *, index, mappings):
        self.created.append(
            {
                "index": index,
                "mappings": mappings,
            }
        )
        self.index_exists = True

    async def refresh(self, *, index):
        self.refreshed.append(index)

    async def put_mapping(self, *, index, properties):
        self.mapping_updates.append(
            {
                "index": index,
                "properties": properties,
            }
        )


class FakeAsyncElasticsearch:
    def __init__(self, *, failing_ids=None, deleted_count=0):
        self.indices = FakeIndices()
        self.failing_ids = set(failing_ids or [])
        self.deleted_count = deleted_count
        self.bulk_requests = []
        self.delete_by_query_requests = []
        self.search_requests = []

    async def bulk(self, *, operations, refresh):
        self.bulk_requests.append(
            {
                "operations": operations,
                "refresh": refresh,
            }
        )
        items = []
        for offset in range(0, len(operations), 2):
            chunk_id = operations[offset]["index"]["_id"]
            if chunk_id in self.failing_ids:
                items.append(
                    {
                        "index": {
                            "_id": chunk_id,
                            "status": 400,
                            "error": {
                                "type": "mapper_parsing_exception",
                            },
                        }
                    }
                )
            else:
                items.append(
                    {
                        "index": {
                            "_id": chunk_id,
                            "status": 201,
                        }
                    }
                )
        return {
            "errors": bool(self.failing_ids),
            "items": items,
        }

    async def delete_by_query(self, **request):
        self.delete_by_query_requests.append(request)
        return {"deleted": self.deleted_count}

    async def search(self, **request):
        self.search_requests.append(request)
        return {
            "hits": {
                "hits": [
                    {
                        "_score": 2.5,
                        "_source": ESRecordInfo.from_chunk(
                            _chunk()
                        ).to_document(),
                    }
                ]
            }
        }


class TestGeneratedRecordEntities(unittest.TestCase):
    def test_es_record_fields_are_generated_from_yaml(self):
        self.assertEqual(
            set(ESRecordInfo.model_fields),
            set(meta_config.es_field_map()),
        )

        record = ESRecordInfo.from_chunk(_chunk())
        self.assertEqual(record.chunk_id, "chunk-1")
        self.assertEqual(record.record_type, "child")
        self.assertEqual(record.content_type, "article")
        self.assertEqual(record.status, "in_force")
        self.assertEqual(record.document_hash, "a" * 64)
        self.assertEqual(record.chunk_hash, "b" * 64)
        self.assertNotIn("extra_field", record.to_document())

    def test_milvus_record_fields_are_generated_from_yaml(self):
        self.assertEqual(
            set(MilvusRecordInfo.model_fields),
            set(meta_config.milvus_field_map()),
        )

        vector_dimension = meta_config.get_milvus_field(
            "dense_vector"
        ).dimension
        record = MilvusRecordInfo.from_embedding_record(
            {
                "chunk_id": "chunk-1",
                "parent_id": "parent-1",
                "law_id": "gdpr",
                "dense_vector": [0.0] * vector_dimension,
                "extra_field": "ignored",
            }
        )
        self.assertEqual(record.record_type, "child")
        self.assertEqual(record.content_type, "article")
        self.assertEqual(
            len(record.dense_vector),
            vector_dimension,
        )
        self.assertNotIn("extra_field", record.to_entity())

    def test_hash_fields_are_generated_for_both_storage_models(self):
        self.assertIn("document_hash", ESRecordInfo.model_fields)
        self.assertIn("chunk_hash", ESRecordInfo.model_fields)
        self.assertIn("document_hash", MilvusRecordInfo.model_fields)
        self.assertIn("chunk_hash", MilvusRecordInfo.model_fields)


class TestESRepository(unittest.IsolatedAsyncioTestCase):
    async def test_ensure_index_and_bulk_upsert_use_yaml_schema(self):
        client = FakeAsyncElasticsearch()
        repository = ESRepository(
            client=client,
            index_name="legal_chunks",
        )

        await repository.ensure_index()
        imported_count = await repository.bulk_upsert(
            [_chunk("chunk-1"), _chunk("chunk-2")],
            batch_size=1,
        )

        self.assertEqual(imported_count, 2)
        self.assertEqual(len(client.indices.created), 1)
        mappings = client.indices.created[0]["mappings"]
        self.assertFalse(mappings["dynamic"])
        self.assertEqual(
            mappings["properties"]["chunk_id"]["type"],
            "keyword",
        )
        self.assertEqual(len(client.bulk_requests), 2)
        self.assertEqual(client.indices.refreshed, ["legal_chunks"])

        document = client.bulk_requests[0]["operations"][1]
        self.assertEqual(document["chunk_id"], "chunk-1")
        self.assertEqual(document["document_hash"], "a" * 64)
        self.assertEqual(document["chunk_hash"], "b" * 64)
        self.assertNotIn("extra_field", document)

    async def test_existing_index_receives_additive_hash_mapping(self):
        client = FakeAsyncElasticsearch()
        client.indices.index_exists = True
        repository = ESRepository(
            client=client,
            index_name="legal_chunks",
        )

        await repository.ensure_index()

        self.assertEqual(len(client.indices.mapping_updates), 1)
        properties = client.indices.mapping_updates[0]["properties"]
        self.assertEqual(properties["document_hash"]["type"], "keyword")
        self.assertEqual(properties["chunk_hash"]["type"], "keyword")

    async def test_bulk_upsert_reports_partial_failures(self):
        client = FakeAsyncElasticsearch(
            failing_ids={"chunk-2"},
        )
        repository = ESRepository(
            client=client,
            index_name="legal_chunks",
        )

        with self.assertRaises(ESBulkIndexError) as context:
            await repository.bulk_upsert(
                [_chunk("chunk-1"), _chunk("chunk-2")],
            )

        self.assertEqual(
            context.exception.failures[0]["chunk_id"],
            "chunk-2",
        )

    async def test_search_uses_configured_search_fields(self):
        client = FakeAsyncElasticsearch()
        repository = ESRepository(
            client=client,
            index_name="legal_chunks",
        )

        results = await repository.search(
            "lawful processing",
            score_threshold=0.5,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].record.chunk_id, "chunk-1")
        self.assertEqual(results[0].score, 2.5)
        request = client.search_requests[0]
        self.assertEqual(
            request["query"]["multi_match"]["fields"],
            meta_config.es_search_fields(),
        )
        self.assertEqual(request["min_score"], 0.5)

    async def test_delete_stale_records_keeps_current_chunk_ids(self):
        client = FakeAsyncElasticsearch(deleted_count=2)
        repository = ESRepository(
            client=client,
            index_name="legal_chunks",
        )

        deleted = await repository.delete_stale_records(
            "gdpr",
            ["gdpr:article_1", "gdpr:article_1:paragraph_1"],
        )

        self.assertEqual(deleted, 2)
        request = client.delete_by_query_requests[0]
        self.assertEqual(
            request["query"]["bool"]["filter"],
            [{"term": {"law_id": "gdpr"}}],
        )
        self.assertEqual(
            request["query"]["bool"]["must_not"][0]["ids"]["values"],
            ["gdpr:article_1", "gdpr:article_1:paragraph_1"],
        )


class TestNodeImportES(unittest.IsolatedAsyncioTestCase):
    async def test_node_import_es_writes_chunks_through_repository(self):
        client = FakeAsyncElasticsearch()
        client_manager = Mock()
        client_manager.get_client.return_value = client

        state = {
            "task_id": "test-es-import",
            "chunks": [_chunk()],
        }

        with (
            patch(
                "app_learning.import_process.agent.nodes."
                "node_import_es.es_client_manager",
                client_manager,
            ),
            patch(
                "app_learning.import_process.agent.nodes."
                "node_import_es.es_config",
                SimpleNamespace(index_name="legal_chunks"),
            ),
        ):
            result = await node_import_es(state)

        client_manager.init.assert_called_once_with()
        self.assertEqual(result["es_import_success"], True)
        self.assertEqual(result["es_imported_count"], 1)
        self.assertEqual(result["es_deleted_stale_count"], 0)
        self.assertEqual(result["es_index_name"], "legal_chunks")
        self.assertEqual(len(client.bulk_requests), 1)
        self.assertEqual(len(client.delete_by_query_requests), 1)


if __name__ == "__main__":
    unittest.main()
