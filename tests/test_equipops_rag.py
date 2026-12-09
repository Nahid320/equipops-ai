"""Offline tests for Step 5 against real Step 3 ingestion and Step 4 index."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from equipops_documents import ingest_file
from equipops_search import sync_index
from equipops_rag import RAGError, _check_claims, _prepare, answer_question, main

MANUAL = ("The hydraulic hose must be inspected daily for cracks and leaks before operation. "
          "Stop the machine if a hydraulic leak is observed and contact qualified service.\n")


class FakeResponses:
    def __init__(self, obj):
        self.obj = obj
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_text=json.dumps(self.obj), status="completed",
                               usage=SimpleNamespace(input_tokens=160, output_tokens=50))


class FakeClient:
    def __init__(self, obj):
        self.responses = FakeResponses(obj)


class GroundedRAGTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = self.root / "documents"
        self.pdf = self.root / "manufacturer_notes.txt"
        self.pdf.write_text(MANUAL * 3, encoding="utf-8")
        ingest_file(self.pdf, store=self.store)
        sync_index(store=self.store, embedder=None)

    def ask(self, client, question="hydraulic hose inspected daily cracks leaks"):
        return answer_question(question, store=self.store, mode="lexical", client=client)

    @staticmethod
    def supported():
        return {"abstain": False, "claims": [{"statement": "Inspect hydraulic hoses daily for damage.",
                "source_id": "S1", "evidence_quote": "hydraulic hose must be inspected daily for cracks and leaks"}]}

    def test_real_ingest_retrieval_and_citations(self):
        client = FakeClient(self.supported())
        result = self.ask(client)
        self.assertFalse(result["abstained"])
        self.assertTrue(result["model_called"])
        self.assertIn("[S1]", result["answer"])
        self.assertIn("#lines:", result["claims"][0]["reference"])
        self.assertEqual(result["usage"]["input_tokens"], 160)
        self.assertEqual(result["mode"], "lexical")
        self.assertEqual(client.responses.calls[0]["text"]["format"]["type"], "json_schema")
        self.assertFalse(client.responses.calls[0]["store"])
        self.assertNotIn("tools", client.responses.calls[0])

    def test_auto_selects_lexical_for_non_embedded_index(self):
        result = answer_question("hydraulic hose leaks", store=self.store,
                                 client=FakeClient(self.supported()))
        self.assertEqual(result["mode"], "lexical")

    def test_no_result_abstains_without_api_call(self):
        fake = FakeClient(self.supported())
        result = self.ask(fake, "intergalactic teleportation quantum warranty")
        self.assertTrue(result["abstained"])
        self.assertFalse(result["model_called"])
        self.assertEqual(fake.responses.calls, [])

    def test_model_abstention(self):
        result = self.ask(FakeClient({"abstain": True, "claims": []}))
        self.assertTrue(result["abstained"])
        self.assertEqual(result["claims"], [])

    def test_fabricated_quote_rejected(self):
        bad = self.supported()
        bad["claims"][0]["evidence_quote"] = "This manual says that a dragon should operate the excavator."
        with self.assertRaisesRegex(RAGError, "not found"):
            self.ask(FakeClient(bad))

    def test_fabricated_source_rejected(self):
        bad = self.supported()
        bad["claims"][0]["source_id"] = "S99"
        with self.assertRaisesRegex(RAGError, "invalid"):
            self.ask(FakeClient(bad))

    def test_inconsistent_abstain_rejected(self):
        bad = self.supported()
        bad["abstain"] = True
        with self.assertRaisesRegex(RAGError, "inconsistent"):
            self.ask(FakeClient(bad))

    def test_model_malformed_json_rejected(self):
        client = FakeClient(self.supported())
        client.responses.create = lambda **kwargs: SimpleNamespace(output_text="not-json", status="completed")
        with self.assertRaisesRegex(RAGError, "structured JSON"):
            self.ask(client)

    def test_model_incomplete_rejected(self):
        client = FakeClient(self.supported())
        client.responses.create = lambda **kwargs: SimpleNamespace(output_text="{}", status="incomplete")
        with self.assertRaisesRegex(RAGError, "incomplete"):
            self.ask(client)

    def test_provider_failure_clean_error(self):
        client = FakeClient(self.supported())
        def fail(**kwargs):
            raise ConnectionError("fake-private-token")
        client.responses.create = fail
        with self.assertRaisesRegex(RAGError, "Model call failed") as exc:
            self.ask(client)
        self.assertNotIn("fake-private-token", str(exc.exception))

    def test_stale_index_fails_before_call(self):
        other = self.root / "another.txt"
        other.write_text("This extra text is a separate manual page for extraction.", encoding="utf-8")
        ingest_file(other, store=self.store)
        fake = FakeClient(self.supported())
        with self.assertRaisesRegex(RAGError, "stale"):
            self.ask(fake)
        self.assertFalse(fake.responses.calls)

    def test_missing_index_fails(self):
        with self.assertRaisesRegex(RAGError, "No search index"):
            answer_question("hello", store=self.root / "none", client=FakeClient(self.supported()))

    def test_semantic_requires_embeddings(self):
        with self.assertRaisesRegex(RAGError, "incomplete"):
            answer_question("hydraulic leak", store=self.store, mode="hybrid", client=FakeClient(self.supported()))

    def test_asset_filter_without_link_abstains(self):
        fake = FakeClient(self.supported())
        result = answer_question("hydraulic hose", store=self.store, mode="lexical",
                                 asset_id="EX-101", client=fake)
        self.assertTrue(result["abstained"])
        self.assertEqual(fake.responses.calls, [])

    def test_invalid_inputs(self):
        for bad in ("", "  ", "x" * 2001, None):
            with self.subTest(bad=str(bad)[:20]), self.assertRaises(RAGError):
                answer_question(bad, store=self.store)
        for mode in ("bm25", "", None):
            with self.subTest(mode=mode), self.assertRaises(RAGError):
                answer_question("hydraulic hose", store=self.store, mode=mode)
        for limit in (0, 9, True, "2"):
            with self.subTest(limit=limit), self.assertRaises(RAGError):
                answer_question("hydraulic hose", store=self.store, limit=limit)

    def test_case_and_whitespace_quote_normalization(self):
        result = _check_claims({"abstain": False, "claims": [{"statement": "Passage statement",
                 "source_id": "S1", "evidence_quote": "INSPECT HOSES DAILY"}]},
                 [{"id": "S1", "text": "Inspect  hoses\ndaily.", "reference": "DOC-1#lines:1-1"}])
        self.assertEqual(result[0]["source_id"], "S1")

    def test_prepare_limits_context_and_discards_duplicate(self):
        hit = {"chunk_id": "CHK-1", "text": "A" * 20000, "document_id": "DOC-1",
               "title": "test", "reference": "DOC-1#page:1", "locator": "page:1",
               "asset_ids": [], "start_offset": 0}
        sources, context = _prepare([hit])
        self.assertEqual(len(sources[0]["text"]), 11000)
        self.assertLess(len(context), 11300)
        short_hit = dict(hit, text="A" * 100)
        with self.assertRaises(RAGError):
            _prepare([short_hit, short_hit])

    def test_cli_uses_injected_client(self):
        import io
        from contextlib import redirect_stdout
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--store", str(self.store), "hydraulic hose inspected daily", "--mode", "lexical"],
                        client=FakeClient(self.supported()))
        self.assertEqual(code, 0)
        self.assertIn("S1", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
