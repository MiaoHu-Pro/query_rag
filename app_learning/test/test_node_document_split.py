import re
import tempfile
import unittest

from app_learning.import_process.agent.nodes.node_document_split import (
    node_document_split,
    step_3_refine_chunks,
)
from app_learning.utils.content_hash import (
    calculate_chunk_hash,
    calculate_document_hash,
)


class TestNodeDocumentSplit(unittest.TestCase):
    def test_document_hash_ignores_line_endings_and_trailing_spaces(self):
        first = calculate_document_hash(
            "# Law\r\n\r\nArticle text.   \r\n"
        )
        second = calculate_document_hash(
            "# Law\n\nArticle text.\n"
        )

        self.assertEqual(first, second)
        self.assertNotEqual(
            first,
            calculate_document_hash("# Law\n\nChanged article text."),
        )

    def test_chunk_hash_includes_legal_identity(self):
        chunk = {
            "chunk_id": "test:article_1",
            "parent_id": "test:article_1",
            "law_id": "test",
            "record_type": "parent",
            "content_type": "article",
            "text": "The same legal wording.",
        }
        same_hash = calculate_chunk_hash(dict(chunk))
        changed_identity = {
            **chunk,
            "chunk_id": "test:article_2",
            "parent_id": "test:article_2",
        }

        self.assertEqual(same_hash, calculate_chunk_hash(dict(chunk)))
        self.assertNotEqual(
            same_hash,
            calculate_chunk_hash(changed_identity),
        )

    def test_law_split_creates_parent_child_records(self):
        sample_md = """
# REGULATION TEST

## Whereas:

(1) First recital text.

(2) Second recital text.

## CHAPTER I

## GENERAL PROVISIONS

## Article 1

## Subject matter

1. This Regulation lays down rules.

2. It applies to data.

## Article 2

## Definitions

(1) ‘data’ means information;

(2) ‘metadata’ means descriptive information;
"""

        with tempfile.TemporaryDirectory() as temp_dir:
            result = node_document_split(
                {
                    "task_id": "test_law_split",
                    "md_content": sample_md,
                    "file_title": "Test_Regulation",
                    "local_dir": temp_dir,
                    "md_path": "",
                }
            )

        chunks = result["chunks"]
        self.assertTrue(any(chunk["record_type"] == "parent" for chunk in chunks))
        self.assertTrue(any(chunk["record_type"] == "child" for chunk in chunks))
        self.assertTrue(any(chunk["content_type"] == "recital" for chunk in chunks))
        self.assertTrue(any(chunk["content_type"] == "definition" for chunk in chunks))

        article_parent = next(chunk for chunk in chunks if chunk["chunk_id"] == "test_regulation:article_1")
        article_child = next(
            chunk
            for chunk in chunks
            if chunk["chunk_id"].startswith("test_regulation:article_1:")
        )

        self.assertEqual(article_parent["parent_id"], article_parent["chunk_id"])
        self.assertEqual(article_child["parent_id"], article_parent["chunk_id"])
        self.assertEqual(article_child["chapter_number"], "I")
        self.assertEqual(article_child["chapter_title"], "GENERAL PROVISIONS")
        self.assertRegex(result["document_hash"], r"^[0-9a-f]{64}$")
        self.assertTrue(
            all(
                chunk["document_hash"] == result["document_hash"]
                for chunk in chunks
            )
        )
        self.assertTrue(
            all(
                re.fullmatch(r"[0-9a-f]{64}", chunk["chunk_hash"])
                for chunk in chunks
            )
        )
        self.assertEqual(
            len({chunk["chunk_hash"] for chunk in chunks}),
            len(chunks),
        )

    def test_refine_chunks_rejects_duplicate_chunk_ids(self):
        chunks = [
            {
                "chunk_id": "test:article_1",
                "parent_id": "test:article_1",
                "law_id": "test",
                "record_type": "parent",
                "content_type": "article",
                "text": "Article text.",
            },
            {
                "chunk_id": "test:article_1",
                "parent_id": "test:article_1",
                "law_id": "test",
                "record_type": "parent",
                "content_type": "article",
                "text": "Duplicate article text.",
            },
        ]

        with self.assertRaisesRegex(ValueError, "Duplicate chunk_id"):
            step_3_refine_chunks(chunks)


if __name__ == "__main__":
    unittest.main()
