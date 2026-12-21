"""
Tests for generate_local_server_openapi.py.

Run from the scripts directory:
    uv run python3 -m unittest test_generate_local_server_openapi
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path

from ruamel.yaml import YAML

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import generate_local_server_openapi as generator  # noqa: E402

MULTIPART_REQUEST_SCHEMAS = ("CreateTranscriptionRequest", "CreateTranslationRequest")


def multipart_operation(request_schema, response_schema):
    return {
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {"$ref": f"#/components/schemas/{request_schema}"}
                }
            },
        },
        "responses": {
            "200": {
                "content": {
                    "application/json": {
                        "schema": {"$ref": f"#/components/schemas/{response_schema}"}
                    }
                }
            }
        },
    }


class CleanSpecTests(unittest.TestCase):
    def clean(self, spec):
        with contextlib.redirect_stdout(io.StringIO()):
            generator.clean_spec(spec)
        return spec

    def test_multipart_request_schemas_allow_unknown_fields(self):
        spec = {
            "paths": {
                "/audio/transcriptions": {
                    "post": multipart_operation(
                        "CreateTranscriptionRequest", "CreateTranscriptionResponseJson"
                    )
                },
                "/audio/translations": {
                    "post": multipart_operation(
                        "CreateTranslationRequest", "CreateTranslationResponseJson"
                    )
                },
            },
            "components": {
                "schemas": {
                    "CreateTranscriptionRequest": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"file": {"type": "string"}},
                    },
                    "CreateTranslationRequest": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"file": {"type": "string"}},
                    },
                    "CreateTranscriptionResponseJson": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"text": {"type": "string"}},
                    },
                    "CreateTranslationResponseJson": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"text": {"type": "string"}},
                    },
                }
            },
        }

        schemas = self.clean(spec)["components"]["schemas"]

        for name in MULTIPART_REQUEST_SCHEMAS:
            self.assertNotIn("additionalProperties", schemas[name], name)
        # Schemas not used as a multipart request body are left as they were
        for name in ("CreateTranscriptionResponseJson", "CreateTranslationResponseJson"):
            self.assertIs(schemas[name]["additionalProperties"], False, name)


class CheckedInSpecTests(unittest.TestCase):
    def test_multipart_request_schemas_allow_unknown_fields(self):
        spec_path = SCRIPTS_DIR / "specs" / "localserver_openapi.yaml"
        spec = YAML(typ="safe").load(spec_path.read_text())
        schemas = spec["components"]["schemas"]

        for name in MULTIPART_REQUEST_SCHEMAS:
            self.assertIn(name, schemas)
            self.assertNotEqual(
                schemas[name].get("additionalProperties", True), False, name
            )


if __name__ == "__main__":
    unittest.main()
