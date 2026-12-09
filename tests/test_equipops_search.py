"""Offline integration/regression tests for EquipOps Step 4 retrieval."""

from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from equipops_core import initialize
from equipops_documents import get_document, ingest_file, iter_blocks, remove_document
import equipops_search as search
from equipops_search import (
    SearchError, OpenAIEmbedder, chunk_block, index_status,
    main, search_documents, sync_index,
)


class FakeEmbedder:
    """Distinct vectors + minimal synonym mapping; no network or API charges."""

    def __init__(self, model="offline-test-embeddings", failure=False):
        self.model = model
        self.calls: list[list[str]] = []
        self.failure = failure

    def embed_many(self, texts):
        self.calls.append(list(texts))
        if self.failure:
            raise SearchError("Simulated provider error")
        results = []
        for value in texts:
            text = value.casefold()
            signals = (
                sum(text.count(w) for w in ("hydraulic", "fluid", "leak", "pressure", "hose")),
                sum(text.count(w) for w in ("electrical", "battery", "cable", "voltage")),
                sum(text.count(w) for w in ("tire", "tyre", "wheel", "traction")),
            )
            results.append([float(v) + 0.02 for v in signals])
        return results


class SearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "documents"
        self.fleet = self.root / "fleet.json"
        initialize(self.fleet, demo=True)
        self.hydraulic = self.root / "hydraulics.txt"
        self.hydraulic.write_text(
            "HYDRAULIC INSPECTION: inspect each hydraulic hose for visible leaks "
            "and examine the fluid pressure gauge before equipment operation. "
            "A qualified technician must confirm any unsafe reading.\n",
            encoding="utf-8",
        )
        self.battery = self.root / "battery.txt"
        self.battery.write_text(
            "ELECTRICAL SYSTEM: inspect the starter battery and cables, "
            "check voltage, and record electrical maintenance observations.\n",
            encoding="utf-8",
        )
        self.a = ingest_file(self.hydraulic, store=self.store, asset_id="EX-101", data_path=self.fleet)["document"]
        self.b = ingest_file(self.battery, store=self.store, asset_id="WL-201", data_path=self.fleet)["document"]
        self.embedding = FakeEmbedder()

    def sync(self, **kwargs):
        return sync_index(store=self.store, embedder=self.embedding, **kwargs)

    def query(self, q, **kwargs):
        return search_documents(q, store=self.store, embedder=kwargs.pop("embedder", self.embedding), **kwargs)

    def test_initial_semantic_index_and_status(self):
        output = self.sync()
        self.assertEqual(output["documents"], 2)
        self.assertEqual(output["added_chunks"], 2)
        self.assertEqual(output["embedded_chunks"], 2)
        self.assertTrue(output["semantic_ready"])
        state = index_status(store=self.store)
        self.assertEqual(state["missing_embeddings"], 0)
        self.assertFalse(state["stale"])
        self.assertEqual(state["embedding_model"], self.embedding.model)

    def test_lexical_bm25_retrieves_real_text_and_source(self):
        self.sync()
        results = self.query("hydraulic leaks", mode="lexical")
        self.assertTrue(results)
        self.assertEqual(results[0]["document_id"], self.a["id"])
        self.assertEqual(results[0]["reference"], f"{self.a['id']}#lines:1-1")
        self.assertIn("HYDRAULIC", results[0]["text"])
        self.assertEqual(results[0]["text"], list(iter_blocks(self.store))[0]["text"])
        self.assertIsNone(results[0]["semantic_rank"])

    def test_semantic_synonym_and_hybrid_fusion(self):
        self.sync()
        semantic = self.query("fluid hose", mode="semantic")
        self.assertEqual(semantic[0]["document_id"], self.a["id"])
        self.assertIsNotNone(semantic[0]["similarity"])
        hybrid = self.query("hydraulic", mode="hybrid")
        self.assertEqual(hybrid[0]["document_id"], self.a["id"])
        self.assertEqual(hybrid[0]["lexical_rank"], 1)
        self.assertIsNotNone(hybrid[0]["semantic_rank"])

    def test_asset_filters_apply_to_both_searches(self):
        self.sync()
        self.assertEqual(self.query("battery", mode="lexical", asset_id="WL-201")[0]["document_id"], self.b["id"])
        self.assertEqual(self.query("hydraulic", mode="lexical", asset_id="WL-201"), [])
        self.assertTrue(all("EX-101" in hit["asset_ids"] for hit in
                            self.query("electrical", mode="hybrid", asset_id="ex-101")))
        self.assertEqual(self.query("hydraulic", mode="semantic", asset_id="NO-999"), [])

    def test_no_change_reuses_embeddings_without_provider_calls(self):
        self.sync()
        self.embedding.calls.clear()
        result = self.sync()
        self.assertEqual(result["added_chunks"], 0)
        self.assertEqual(result["embedded_chunks"], 0)
        self.assertEqual(result["reused_embeddings"], 2)
        self.assertEqual(result["metadata_updated"], 0)
        self.assertEqual(self.embedding.calls, [])

    def test_lexical_only_then_semantic_backfill(self):
        first = sync_index(store=self.store, embedder=None)
        self.assertEqual(first["missing_embeddings"], 2)
        self.assertEqual(self.query("hydraulic", mode="lexical")[0]["document_id"], self.a["id"])
        with self.assertRaisesRegex(SearchError, "incomplete"):
            self.query("hydraulic", mode="hybrid")
        second = self.sync()
        self.assertEqual(second["added_chunks"], 0)
        self.assertEqual(second["embedded_chunks"], 2)
        self.assertEqual(self.query("fluid", mode="semantic")[0]["document_id"], self.a["id"])

    def test_document_revision_is_detected_and_replaced(self):
        self.sync()
        self.hydraulic.write_text("TIRE and wheel traction inspection information for new revision.\n", encoding="utf-8")
        new = ingest_file(self.hydraulic, store=self.store, data_path=self.fleet)["document"]
        self.assertNotEqual(new["id"], self.a["id"])
        self.assertTrue(index_status(store=self.store)["stale"])
        with self.assertRaisesRegex(SearchError, "changed"):
            self.query("hydraulic", mode="hybrid")
        update = self.sync()
        self.assertEqual(update["added_chunks"], 1)
        self.assertEqual(update["removed_chunks"], 1)
        self.assertEqual(update["embedded_chunks"], 1)
        self.assertEqual(self.query("hydraulic", mode="lexical"), [])
        self.assertEqual(self.query("traction", mode="lexical")[0]["document_id"], new["id"])
        self.assertEqual(get_document(self.store, new["id"])["asset_ids"], ["EX-101"])

    def test_removing_document_removes_fts_and_vectors(self):
        self.sync()
        remove_document(self.store, self.a["id"])
        self.assertTrue(index_status(store=self.store)["stale"])
        report = self.sync()
        self.assertEqual(report["removed_chunks"], 1)
        self.assertEqual(self.query("hydraulic", mode="lexical"), [])
        self.assertEqual(index_status(store=self.store)["chunks"], 1)

    def test_metadata_relink_changes_filter_without_embedding(self):
        self.sync()
        ingest_file(self.hydraulic, store=self.store, asset_id="WL-201", data_path=self.fleet)
        with self.assertRaisesRegex(SearchError, "changed"):
            self.query("hydraulic", mode="lexical")
        self.embedding.calls.clear()
        result = self.sync()
        self.assertEqual(result["embedded_chunks"], 0)
        self.assertEqual(result["metadata_updated"], 1)
        self.assertEqual(self.embedding.calls, [])
        self.assertEqual(self.query("hydraulic", mode="lexical", asset_id="EX-101"), [])
        self.assertEqual(self.query("hydraulic", mode="lexical", asset_id="WL-201")[0]["document_id"], self.a["id"])

    def test_identical_multiple_source_equipment_links(self):
        second_path = self.root / "same-hydraulics.txt"
        second_path.write_bytes(self.hydraulic.read_bytes())
        ingest_file(second_path, store=self.store, asset_id="WL-201", data_path=self.fleet)
        self.sync()
        hits = self.query("hydraulic", mode="lexical", asset_id="WL-201")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["asset_ids"], ["EX-101", "WL-201"])

    def test_embedded_data_survives_restart(self):
        self.sync()
        second = FakeEmbedder(self.embedding.model)
        hits = search_documents("voltage", store=self.store, embedder=second)
        self.assertEqual(hits[0]["document_id"], self.b["id"])
        self.assertTrue((self.store / "search.sqlite3").exists())

    def test_new_document_only_embeds_new_chunks(self):
        self.sync()
        self.embedding.calls.clear()
        manual = self.root / "tires.txt"
        manual.write_text("TIRE PSI and tire wheel traction guidance for heavy equipment operators.\n", encoding="utf-8")
        ingest_file(manual, store=self.store, data_path=self.fleet)
        result = self.sync()
        self.assertEqual(result["added_chunks"], 1)
        self.assertEqual(result["reused_embeddings"], 2)
        self.assertEqual(len(self.embedding.calls), 1)
        self.assertEqual(len(self.embedding.calls[0]), 1)

    def test_failed_api_call_does_not_corrupt_existing_index(self):
        self.sync()
        before = (self.store / "search.sqlite3").read_bytes()
        manual = self.root / "new.txt"
        manual.write_text("New hydraulic and fluid maintenance note with additional instructions.\n", encoding="utf-8")
        ingest_file(manual, store=self.store, data_path=self.fleet)
        with self.assertRaisesRegex(SearchError, "Simulated"):
            sync_index(store=self.store, embedder=FakeEmbedder(failure=True))
        self.assertTrue(index_status(store=self.store)["stale"])
        self.assertEqual(before, (self.store / "search.sqlite3").read_bytes())
        self.sync()
        self.assertFalse(index_status(store=self.store)["stale"])

    def test_model_change_needs_explicit_rebuild(self):
        self.sync()
        with self.assertRaisesRegex(SearchError, "model changed"):
            sync_index(store=self.store, embedder=FakeEmbedder("model-b"))
        with self.assertRaisesRegex(SearchError, "model differs"):
            self.query("hydraulic", mode="hybrid", embedder=FakeEmbedder("model-b"))
        rebuilt = sync_index(store=self.store, embedder=FakeEmbedder("model-b"), rebuild=True)
        self.assertEqual(rebuilt["embedded_chunks"], 2)
        self.assertEqual(index_status(store=self.store)["embedding_model"], "model-b")

    def test_config_change_needs_rebuild(self):
        self.sync()
        with self.assertRaisesRegex(SearchError, "configuration changed"):
            self.sync(chunk_chars=400, overlap_chars=50)
        stats = self.sync(chunk_chars=400, overlap_chars=50, rebuild=True)
        self.assertFalse(index_status(store=self.store)["stale"])
        self.assertGreaterEqual(stats["chunks"], 2)

    def test_missing_index_and_empty_index(self):
        status = index_status(store=self.store)
        self.assertFalse(status["exists"])
        with self.assertRaisesRegex(SearchError, "No search index"):
            self.query("hydraulic", mode="lexical")
        remove_document(self.store, self.a["id"])
        remove_document(self.store, self.b["id"])
        result = sync_index(store=self.store, embedder=None)
        self.assertEqual(result["chunks"], 0)
        self.assertEqual(search_documents("hydraulic", store=self.store, mode="lexical"), [])

    def test_nonexistent_asset_and_malformed_query(self):
        self.sync()
        for invalid in ("", " ", "a" * 2001):
            with self.subTest(query=invalid[:20]), self.assertRaises(SearchError):
                self.query(invalid, mode="lexical")
        for invalid in ("../../secret", "bad id", ""):
            with self.subTest(asset=invalid), self.assertRaisesRegex(SearchError, "equipment ID"):
                self.query("hydraulic", mode="lexical", asset_id=invalid)
        for invalid in (0, -1, 21, True):
            with self.subTest(limit=invalid), self.assertRaises(SearchError):
                self.query("hydraulic", mode="lexical", limit=invalid)
        with self.assertRaises(SearchError):
            self.query("hydraulic", mode="unknown")

    def test_fts_operator_injection_becomes_literal_terms(self):
        self.sync()
        self.assertEqual(self.query('"OR" ("NOT")', mode="lexical"), [])
        with self.assertRaisesRegex(SearchError, "letter or digit"):
            self.query("%%%", mode="lexical")

    def test_cosine_similarity_threshold(self):
        self.sync()
        results = self.query("fluid", mode="semantic", min_similarity=0.9)
        self.assertTrue(results)
        self.assertEqual(results[0]["document_id"], self.a["id"])
        self.assertTrue(all(hit["similarity"] >= 0.9 for hit in results))
        self.assertEqual(self.query("fluid", mode="semantic", asset_id="WL-201", min_similarity=0.9), [])

    def test_invalid_embedding_count_does_not_change_index(self):
        class BadEmbedder(FakeEmbedder):
            def embed_many(self, texts):
                return []
        with self.assertRaisesRegex(SearchError, "incorrect vector count"):
            sync_index(store=self.store, embedder=BadEmbedder())
        self.assertEqual(index_status(store=self.store)["chunks"], 0)

    def test_wrong_dimension_nan_and_zero_vectors(self):
        class BadEmbedder(FakeEmbedder):
            def __init__(self, value):
                super().__init__()
                self.value = value
            def embed_many(self, texts):
                return [self.value for _ in texts]
        for value in ([0.0, 0.0], [math.nan, 1.0], ["not", "numbers"]):
            with self.subTest(value=value), self.assertRaises(SearchError):
                sync_index(store=self.store, embedder=BadEmbedder(value))

    def test_file_type_source_page_reference_survives(self):
        # Step 3 verifies PDF/DOCX extraction; this exercises a source-like page
        # block and confirms the retriever preserves the exact locator.
        block = {"document_id": "DOC-" + "A" * 24, "reference": "DOC-" + "A" * 24 + "#page:2",
                 "locator": "page:2", "title": "service", "format": "pdf",
                 "asset_ids": ["EX-101"], "text": "Hydraulic leak service diagram and procedures."}
        chunks = chunk_block(block)
        self.assertEqual(chunks[0]["reference"], block["reference"])
        self.assertEqual(chunks[0]["locator"], "page:2")

    def test_real_pdf_page_references_are_searchable(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        output = self.root / "safety.pdf"
        writer = PdfWriter()
        font = writer._add_object(DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }))
        for message in ("Regular inspection instructions for operations.",
                        "SPECIAL HYDRAULIC PAGE guidance on safely checking valves."):
            page = writer.add_blank_page(width=612, height=792)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 45 700 Td ({message}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
        with output.open("wb") as handle:
            writer.write(handle)
        pdf = ingest_file(output, store=self.store, data_path=self.fleet)["document"]
        sync_index(store=self.store, embedder=None)
        result = search_documents("valves", store=self.store, mode="lexical")
        self.assertEqual(result[0]["document_id"], pdf["id"])
        self.assertEqual(result[0]["reference"], f"{pdf['id']}#page:2")
        self.assertEqual(result[0]["format"], "pdf")

    def test_real_docx_table_references_are_searchable(self):
        from docx import Document
        output = self.root / "inspection.docx"
        document = Document()
        document.add_paragraph("Daily service maintenance procedures for operators.")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "coolant"
        table.cell(0, 1).text = "Review coolant level before operating equipment"
        document.save(output)
        word = ingest_file(output, store=self.store, data_path=self.fleet)["document"]
        sync_index(store=self.store, embedder=None)
        result = search_documents("coolant", store=self.store, mode="lexical")
        self.assertEqual(result[0]["document_id"], word["id"])
        self.assertEqual(result[0]["reference"], f"{word['id']}#table:1:row:1")
        self.assertEqual(result[0]["format"], "docx")

    def test_custom_index_path_and_project_store_isolation(self):
        dest = self.root / "nested" / "custom.db"
        sync_index(store=self.store, index_path=dest, embedder=None)
        self.assertTrue(dest.exists())
        self.assertFalse(index_status(store=self.store)["exists"])
        self.assertEqual(search_documents("hydraulic", store=self.store, index_path=dest,
                                          mode="lexical")[0]["document_id"], self.a["id"])

    def test_cli_status_lexical_index_search(self):
        with redirect_stdout(io.StringIO()) as stream:
            code = main(["--store", str(self.store), "index", "--lexical-only"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stream.getvalue())["missing_embeddings"], 2)
        with redirect_stdout(io.StringIO()) as stream:
            code = main(["--store", str(self.store), "search", "hydraulic", "--mode", "lexical"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stream.getvalue())["results"][0]["document_id"], self.a["id"])
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(["--store", str(self.store), "status"]), 0)
        self.assertFalse(json.loads(stream.getvalue())["stale"])

    def test_cli_errors_are_nonzero(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--store", str(self.store), "search", "one"]), 2)
            self.assertEqual(main(["--store", str(self.store), "index", "--lexical-only",
                                   "--chunk-chars", "0"]), 2)


class ChunkerTests(unittest.TestCase):
    def block(self, value):
        return {"text": value, "reference": "DOC-" + "A" * 24 + "#lines:1-1",
                "document_id": "DOC-" + "A" * 24, "locator": "lines:1-1",
                "title": "sample", "format": "txt", "asset_ids": []}

    def test_short_block_is_one_chunk(self):
        chunks = chunk_block(self.block("Inspect hoses and pressure."))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["start_offset"], 0)
        self.assertEqual(chunks[0]["end_offset"], len("Inspect hoses and pressure."))

    def test_long_unicode_block_preserves_offsets_and_overlap(self):
        content = " ".join(f"hydraulic-inspection-٪{i}" for i in range(240))
        chunks = chunk_block(self.block(content), chunk_chars=240, overlap_chars=48)
        self.assertGreater(len(chunks), 10)
        for chunk in chunks:
            self.assertEqual(content[chunk["start_offset"]:chunk["end_offset"]], chunk["text"])
            self.assertTrue(chunk["text"].strip())
            self.assertLessEqual(len(chunk["text"]), 240)
        self.assertEqual(chunks[-1]["end_offset"], len(content))
        self.assertEqual([c["chunk_id"] for c in chunks],
                         [c["chunk_id"] for c in chunk_block(self.block(content), chunk_chars=240, overlap_chars=48)])
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))

    def test_blank_block_and_invalid_config(self):
        self.assertEqual(chunk_block(self.block(" \n  ")), [])
        for chars, overlap in ((100, 0), (200, -1), (200, 100), (4001, 0)):
            with self.subTest(config=(chars, overlap)), self.assertRaises(SearchError):
                chunk_block(self.block("content"), chunk_chars=chars, overlap_chars=overlap)

    def test_single_extremely_long_word_makes_progress(self):
        content = "x" * 2500
        chunks = chunk_block(self.block(content), chunk_chars=400, overlap_chars=100)
        self.assertGreaterEqual(len(chunks), 6)
        self.assertEqual(chunks[-1]["end_offset"], len(content))


class EmbeddingAdapterTests(unittest.TestCase):
    def test_dotenv_loaded_from_project_root_with_mock_client(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, ".env").write_text("OPENAI_API_KEY=fixture_key\nOPENAI_EMBEDDING_MODEL=test-env-model\n", encoding="utf-8")
            mocked = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **kw: SimpleNamespace(data=[
                SimpleNamespace(index=1, embedding=[0.0, 1.0]),
                SimpleNamespace(index=0, embedding=[1.0, 0.0]),
            ])))
            with patch.object(search, "PROJECT_ROOT", Path(directory)), patch.dict(os.environ, {}, clear=True):
                adapter = OpenAIEmbedder(client=mocked)
                self.assertEqual(adapter.model, "test-env-model")
                self.assertEqual(os.getenv("OPENAI_API_KEY"), "fixture_key")
                self.assertEqual(adapter.embed_many(["a", "b"]), [[1.0, 0.0], [0.0, 1.0]])

    def test_embedding_service_invalid_indexes_rejected(self):
        mocked = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **kw: SimpleNamespace(data=[
            SimpleNamespace(index=0, embedding=[1.0]),
            SimpleNamespace(index=0, embedding=[2.0]),
        ])))
        with patch.dict(os.environ, {"OPENAI_EMBEDDING_MODEL": "mock-model"}):
            adapter = OpenAIEmbedder(client=mocked)
            with self.assertRaisesRegex(SearchError, "duplicate"):
                adapter.embed_many(["a", "b"])


if __name__ == "__main__":
    unittest.main()
