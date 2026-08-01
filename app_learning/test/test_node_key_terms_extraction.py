import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app_learning.import_process.agent.nodes.node_document_split import (
    node_document_split,
)
from app_learning.import_process.agent.nodes.node_key_terms_extraction import (
    SYSTEM_PROMPT,
    _normalise_key_terms,
    node_key_terms_extraction,
    step_3_update_chunks_with_key_terms,
)


SAMPLE_LAW_MARKDOWN = """
# REGULATION TEST

## Whereas:

(1) The protection of natural persons is a fundamental right.

## CHAPTER I

## GENERAL PROVISIONS

## Article 1

## Subject matter

1. This Regulation protects the fundamental rights of data subjects.

2. Controllers shall comply with data protection obligations.

## Article 2

## Definitions

(1) ‘data subject’ means an identified or identifiable natural person;

(2) ‘controller’ means the person which determines the purposes and means of processing;
"""


class TestNodeKeyTermsExtraction(unittest.TestCase):
    @staticmethod
    def _make_child(chunk_number):
        return {
            "chunk_id": f"test:article_1:chunk_{chunk_number}",
            "parent_id": "test:article_1",
            "law_id": "test",
            "record_type": "child",
            "content_type": "article",
            "text": "A controller shall comply with its legal obligations.",
            "key_terms": [],
        }

    def test_numeric_legal_references_are_removed_from_key_terms(self):
        key_terms = _normalise_key_terms(
            [
                "Directive (EU) 2016/680",
                "Directive 2000/31/EC",
                "Articles 12 to 15",
                "Directive 2011/24/EU of the European Parliament and of the Council",
                "26 April 2016",
                "30 days",
                "Article twelve",
                "data subject access rights",
                "controller obligations",
            ]
        )

        self.assertEqual(
            key_terms,
            [
                "data subject access rights",
                "controller obligations",
            ],
        )
        self.assertIn("A key term must not contain digits", SYSTEM_PROMPT)
        self.assertIn("Do not return legal citations", SYSTEM_PROMPT)

    def test_split_chunks_are_enriched_and_backed_up(self):
        fake_llm = Mock()

        def invoke(messages):
            user_prompt = messages[-1].content
            payload = json.loads(user_prompt.split("\n\n", 1)[1])
            response_chunks = [
                {
                    "chunk_id": chunk["chunk_id"],
                    "key_terms": [
                        "data subject rights",
                        "controller obligations",
                        "Data Subject Rights",
                    ],
                }
                for chunk in payload["chunks"]
            ]
            return SimpleNamespace(
                content=json.dumps({"chunks": response_chunks})
            )

        fake_llm.invoke.side_effect = invoke

        with tempfile.TemporaryDirectory() as temp_dir:
            split_state = node_document_split(
                {
                    "task_id": "test_key_terms",
                    "md_content": SAMPLE_LAW_MARKDOWN,
                    "file_title": "Test_Regulation",
                    "local_dir": temp_dir,
                    "md_path": "",
                }
            )

            with patch(
                "app_learning.import_process.agent.nodes."
                "node_key_terms_extraction.get_llm_client",
                return_value=fake_llm,
            ) as get_client:
                result = node_key_terms_extraction(split_state)

            backup_path = os.path.join(
                temp_dir,
                "chunks_with_keywords.json",
            )
            self.assertTrue(os.path.exists(backup_path))
            with open(backup_path, encoding="utf-8") as file:
                backed_up_chunks = json.load(file)

        get_client.assert_called_once_with(json_mode=True)
        child_chunks = [
            chunk
            for chunk in result["chunks"]
            if chunk["record_type"] == "child"
        ]
        parent_chunks = [
            chunk
            for chunk in result["chunks"]
            if chunk["record_type"] == "parent"
        ]

        self.assertTrue(child_chunks)
        self.assertTrue(
            all(
                chunk["key_terms"]
                == ["data subject rights", "controller obligations"]
                for chunk in child_chunks
            )
        )
        self.assertTrue(all(chunk["key_terms"] == [] for chunk in parent_chunks))
        self.assertEqual(backed_up_chunks, result["chunks"])

    def test_existing_key_terms_do_not_trigger_an_llm_call(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = {
                "task_id": "test_existing_key_terms",
                "local_dir": temp_dir,
                "md_path": "",
                "chunks": [
                    {
                        "chunk_id": "test:article_1:paragraph_1",
                        "parent_id": "test:article_1",
                        "law_id": "test",
                        "record_type": "child",
                        "content_type": "article",
                        "text": "A controller shall comply with its obligations.",
                        "key_terms": [
                            "controller obligations",
                            "Directive 2000/31/EC",
                            "Articles 12 to 15",
                        ],
                    }
                ],
            }

            with patch(
                "app_learning.import_process.agent.nodes."
                "node_key_terms_extraction.get_llm_client",
            ) as get_client:
                result = node_key_terms_extraction(state)

            self.assertTrue(
                os.path.exists(
                    os.path.join(temp_dir, "chunks_with_keywords.json")
                )
            )

        get_client.assert_not_called()
        self.assertEqual(
            result["chunks"][0]["key_terms"],
            ["controller obligations"],
        )

    def test_missing_chunk_ids_are_retried_without_discarding_results(self):
        chunks = [
            self._make_child(chunk_number)
            for chunk_number in range(1, 5)
        ]
        requested_ids = []
        fake_llm = Mock()

        def invoke(messages):
            payload = json.loads(
                messages[-1].content.split("\n\n", 1)[1]
            )
            chunk_ids = [
                chunk["chunk_id"]
                for chunk in payload["chunks"]
            ]
            requested_ids.append(chunk_ids)

            # Simulate a truncated first response that omits the final two IDs.
            returned_ids = chunk_ids[:2] if len(requested_ids) == 1 else chunk_ids
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "chunks": [
                            {
                                "chunk_id": chunk_id,
                                "key_terms": ["controller obligations"],
                            }
                            for chunk_id in returned_ids
                        ]
                    }
                ),
                response_metadata={"finish_reason": "length"},
            )

        fake_llm.invoke.side_effect = invoke

        extracted_count, failed_batches = (
            step_3_update_chunks_with_key_terms(chunks, fake_llm)
        )

        self.assertEqual(fake_llm.invoke.call_count, 2)
        self.assertEqual(requested_ids[0], [
            chunk["chunk_id"]
            for chunk in chunks
        ])
        self.assertEqual(requested_ids[1], [
            chunks[2]["chunk_id"],
            chunks[3]["chunk_id"],
        ])
        self.assertEqual(extracted_count, 4)
        self.assertEqual(failed_batches, [])
        self.assertTrue(
            all(
                chunk["key_terms"] == ["controller obligations"]
                for chunk in chunks
            )
        )

    def test_valid_partial_results_survive_exhausted_retries(self):
        chunks = [
            self._make_child(chunk_number)
            for chunk_number in range(1, 4)
        ]
        first_chunk_id = chunks[0]["chunk_id"]
        fake_llm = Mock()

        def invoke(messages):
            payload = json.loads(
                messages[-1].content.split("\n\n", 1)[1]
            )
            requested_ids = {
                chunk["chunk_id"]
                for chunk in payload["chunks"]
            }
            response_chunks = []
            if first_chunk_id in requested_ids:
                response_chunks.append(
                    {
                        "chunk_id": first_chunk_id,
                        "key_terms": ["controller obligations"],
                    }
                )
            return SimpleNamespace(
                content=json.dumps({"chunks": response_chunks})
            )

        fake_llm.invoke.side_effect = invoke

        extracted_count, failed_batches = (
            step_3_update_chunks_with_key_terms(chunks, fake_llm)
        )

        # Full batch, one two-chunk retry, then two individual retries.
        self.assertEqual(fake_llm.invoke.call_count, 4)
        self.assertEqual(extracted_count, 1)
        self.assertEqual(len(failed_batches), 1)
        self.assertIn(chunks[1]["chunk_id"], failed_batches[0])
        self.assertIn(chunks[2]["chunk_id"], failed_batches[0])
        self.assertEqual(
            chunks[0]["key_terms"],
            ["controller obligations"],
        )
        self.assertEqual(chunks[1]["key_terms"], [])
        self.assertEqual(chunks[2]["key_terms"], [])


if __name__ == "__main__":
    unittest.main()
