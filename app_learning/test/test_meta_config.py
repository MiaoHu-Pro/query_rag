import unittest

from app_learning.config.meta_config import MetaConfigError, meta_config


class TestMetaConfig(unittest.TestCase):
    def test_validate_es_record_adds_defaults_and_removes_unknown_fields(self):
        record = {
            "chunk_id": "chunk-1",
            "parent_id": "parent-1",
            "law_id": "gdpr",
            "law_title": "General Data Protection Regulation",
            "text": "Processing shall be lawful only if one condition applies.",
            "extra_field": "ignored",
        }

        validated = meta_config.validate_es_record(
            record,
            reject_unknown=False,
        )

        self.assertEqual(validated["chunk_id"], "chunk-1")
        self.assertEqual(validated["record_type"], "child")
        self.assertEqual(validated["content_type"], "article")
        self.assertEqual(validated["key_terms"], [])
        self.assertEqual(validated["language"], "en")
        self.assertEqual(validated["status"], "in_force")
        self.assertNotIn("extra_field", validated)

    def test_validate_es_record_rejects_missing_required_fields(self):
        record = {
            "chunk_id": "chunk-1",
            "parent_id": "parent-1",
            "law_id": "gdpr",
            "law_title": "General Data Protection Regulation",
        }

        with self.assertRaisesRegex(
            MetaConfigError,
            "Missing required Elasticsearch field: 'text'",
        ):
            meta_config.validate_es_record(record)

    def test_validate_es_record_rejects_invalid_allowed_values(self):
        record = {
            "chunk_id": "chunk-1",
            "parent_id": "parent-1",
            "law_id": "gdpr",
            "law_title": "General Data Protection Regulation",
            "record_type": "invalid",
            "text": "Processing shall be lawful only if one condition applies.",
        }

        with self.assertRaisesRegex(MetaConfigError, "Invalid value"):
            meta_config.validate_es_record(record)

    def test_build_es_mapping_uses_configured_fields(self):
        mapping = meta_config.build_es_mapping()

        self.assertEqual(mapping["properties"]["chunk_id"]["type"], "keyword")
        self.assertEqual(mapping["properties"]["law_title"]["type"], "text")
        self.assertEqual(
            mapping["properties"]["law_title"]["fields"]["keyword"]["type"],
            "keyword",
        )
        self.assertEqual(mapping["properties"]["key_terms"]["type"], "text")


if __name__ == "__main__":
    unittest.main()
