import unittest

from app_learning.import_process.agent.nodes.node_import_es import _build_bulk_actions


class TestNodeImportEs(unittest.TestCase):
    def test_build_bulk_actions_validates_records_for_elasticsearch(self):
        chunks = [
            {
                "chunk_id": "chunk-1",
                "parent_id": "parent-1",
                "law_id": "gdpr",
                "law_title": "General Data Protection Regulation",
                "text": "Processing shall be lawful only if one condition applies.",
                "extra_field": "ignored",
            }
        ]

        actions = _build_bulk_actions(
            chunks=chunks,
            index_name="legal_chunks",
        )

        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["_op_type"], "index")
        self.assertEqual(actions[0]["_index"], "legal_chunks")
        self.assertEqual(actions[0]["_id"], "chunk-1")
        self.assertEqual(actions[0]["_source"]["chunk_id"], "chunk-1")
        self.assertEqual(actions[0]["_source"]["record_type"], "child")
        self.assertEqual(actions[0]["_source"]["status"], "in_force")
        self.assertNotIn("extra_field", actions[0]["_source"])


if __name__ == "__main__":
    unittest.main()
