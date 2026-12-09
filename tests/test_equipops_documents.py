"""Integration and edge-case tests for EquipOps document ingestion (Step 3)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from equipops_core import add_asset, initialize
from equipops_documents import (
    DocumentError, _extract, _text_blocks, _candidate_files,
    _resolve_asset, document_stats, get_document, ingest_file,
    iter_blocks, list_documents, load_blocks, load_catalog, main,
    remove_document,
)


class DocumentIngestionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = self.root / "docs"
        self.fleet = self.root / "fleet.json"
        initialize(self.fleet, demo=True)
        self.manual = self.root / "manual.txt"
        self.manual.write_text(
            "Routine inspection guidance for the EX-101 mini excavator.\n"
            "Check for visible leaks before operation.\n\n"
            "Refer all safety-critical work to qualified technicians.\n", encoding="utf-8")

    def import_manual(self, **kwargs):
        return ingest_file(self.manual, store=self.store, data_path=self.fleet, **kwargs)

    def test_import_txt_with_equip_id(self):
        result = self.import_manual(asset_id="ex-101")
        self.assertEqual(result["status"], "added")
        entry = result["document"]
        self.assertEqual(entry["asset_ids"], ["EX-101"])
        self.assertEqual(entry["format"], "txt")
        self.assertEqual(entry["source_count"], 1)
        self.assertGreaterEqual(entry["characters"], 100)
        self.assertTrue((self.store / "catalog.json").exists())
        self.assertTrue((self.store / "blocks" / f"{entry['id']}.json").exists())

    def test_txt_source_line_locators(self):
        entry = self.import_manual()["document"]
        blocks = load_blocks(self.store, entry["id"])
        self.assertEqual([b["locator"] for b in blocks], ["lines:1-2", "lines:4-4"])
        self.assertEqual([b["line_start"] for b in blocks], [1, 4])
        self.assertTrue(blocks[0]["text"].startswith("Routine inspection"))

    def test_content_ids_stable_across_unchanged_ingest(self):
        first = self.import_manual()["document"]
        second = self.import_manual()
        self.assertEqual(second["status"], "unchanged")
        self.assertEqual(second["document"]["id"], first["id"])
        self.assertEqual(len(list_documents(self.store)), 1)

    def test_asset_link_change_without_duplicate(self):
        initial = self.import_manual()
        linked = self.import_manual(asset_id="WL-201")
        self.assertEqual(linked["status"], "linked")
        self.assertEqual(initial["document"]["id"], linked["document"]["id"])
        self.assertEqual(linked["document"]["asset_ids"], ["WL-201"])
        again = self.import_manual()
        self.assertEqual(again["status"], "unchanged")
        self.assertEqual(again["document"]["asset_ids"], ["WL-201"])

    def test_equipment_link_must_exist(self):
        with self.assertRaisesRegex(DocumentError, "Unknown equipment ID"):
            self.import_manual(asset_id="NO-999")
        self.assertEqual(list_documents(self.store), [])

    def test_linking_requires_initialised_fleet(self):
        with self.assertRaisesRegex(DocumentError, "Cannot verify asset"):
            ingest_file(self.manual, store=self.store, asset_id="EX-101", data_path=self.root / "gone.json")

    def test_link_metadata_never_changes_equipment(self):
        before = self.fleet.read_bytes()
        self.import_manual(asset_id="EX-101")
        self.assertEqual(self.fleet.read_bytes(), before)

    def test_dedupe_same_bytes_different_sources(self):
        first = self.import_manual(asset_id="EX-101")["document"]
        duplicate = self.root / "same-text.txt"
        duplicate.write_bytes(self.manual.read_bytes())
        result = ingest_file(duplicate, store=self.store, data_path=self.fleet, asset_id="WL-201")
        self.assertEqual(result["status"], "linked")
        self.assertEqual(result["document"]["id"], first["id"])
        self.assertEqual(result["document"]["source_count"], 2)
        self.assertEqual(result["document"]["asset_ids"], ["EX-101", "WL-201"])
        self.assertEqual(len(list_documents(self.store)), 1)
        self.assertEqual(len(list_documents(self.store, asset_id="EX-101")), 1)
        self.assertEqual(len(list_documents(self.store, asset_id="WL-201")), 1)

    def test_updated_file_replaces_old_content(self):
        old = self.import_manual(asset_id="EX-101")["document"]
        self.manual.write_text("Replacement information with updated safety bulletin and maintenance limits.\n", encoding="utf-8")
        new = self.import_manual()
        self.assertEqual(new["status"], "revised")
        self.assertEqual(new["replaced_document_id"], old["id"])
        self.assertNotEqual(new["document"]["id"], old["id"])
        self.assertEqual(new["document"]["asset_ids"], ["EX-101"])
        self.assertEqual(len(list_documents(self.store)), 1)
        self.assertFalse((self.store / "blocks" / (old["id"] + ".json")).exists())
        with self.assertRaisesRegex(DocumentError, "Unknown document"):
            get_document(self.store, old["id"])

    def test_revision_preserves_other_identical_sources(self):
        first = self.import_manual()["document"]
        other = self.root / "original-copy.txt"
        other.write_bytes(self.manual.read_bytes())
        ingest_file(other, store=self.store, data_path=self.fleet)
        self.manual.write_text("This is new content for an updated source manual and service schedule.\n", encoding="utf-8")
        self.import_manual()
        self.assertEqual(len(list_documents(self.store)), 2)
        self.assertEqual(get_document(self.store, first["id"])["source_count"], 1)

    def test_insufficient_text_rejected_without_catalog(self):
        self.manual.write_text("Short", encoding="utf-8")
        with self.assertRaisesRegex(DocumentError, "insufficient"):
            self.import_manual()
        self.assertFalse((self.store / "catalog.json").exists())

    def test_invalid_revision_does_not_delete_previous(self):
        old = self.import_manual()["document"]
        self.manual.write_text("bad", encoding="utf-8")
        with self.assertRaises(DocumentError):
            self.import_manual()
        self.assertEqual(get_document(self.store, old["id"])["id"], old["id"])
        self.assertEqual(len(load_blocks(self.store, old["id"])), 2)

    def test_remove_document_and_data(self):
        entry = self.import_manual()["document"]
        result = remove_document(self.store, entry["id"])
        self.assertEqual(result["removed"], entry["id"])
        self.assertFalse((self.store / "blocks" / f"{entry['id']}.json").exists())
        self.assertEqual(document_stats(self.store)["documents"], 0)

    def test_missing_document_and_id_traversal_rejected(self):
        with self.assertRaises(DocumentError):
            remove_document(self.store, "../../secrets.txt")
        with self.assertRaises(DocumentError):
            get_document(self.store, "DOC-" + "A" * 24)
        with self.assertRaises(DocumentError):
            load_blocks(self.store, "../escape")

    def test_blob_corruption_rejected(self):
        entry = self.import_manual()["document"]
        blob = self.store / "blocks" / f"{entry['id']}.json"
        payload = json.loads(blob.read_text(encoding="utf-8"))
        payload["blocks"][0]["text"] = "CORRUPTED"
        blob.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(DocumentError, "corrupted"):
            load_blocks(self.store, entry["id"])
        with self.assertRaisesRegex(DocumentError, "corrupted"):
            self.import_manual()

    def test_corrupt_catalog_rejected(self):
        self.store.mkdir()
        (self.store / "catalog.json").write_text('{"schema_version":2}', encoding="utf-8")
        with self.assertRaisesRegex(DocumentError, "schema"):
            load_catalog(self.store)

    def test_txt_utf8_bom_and_utf16_bom(self):
        text = "This UTF encoding includes technical inspection instructions.\n"
        for codec in ("utf-8-sig", "utf-16"):
            with self.subTest(codec=codec):
                self.manual.write_bytes(text.encode(codec))
                result = self.import_manual()
                self.assertEqual(result["document"]["format"], "txt")

    def test_txt_invalid_bytes_and_binary_rejected(self):
        for raw in (b"\xff", b"this is a test \x00 and should not pass"):
            with self.subTest(raw=raw):
                self.manual.write_bytes(raw)
                with self.assertRaises(DocumentError):
                    self.import_manual()

    def test_extension_and_directory_handling(self):
        pdf = self.root / "fake.exe"
        pdf.write_bytes(b"not a supported extension")
        with self.assertRaisesRegex(DocumentError, "Unsupported"):
            ingest_file(pdf, store=self.store)
        with self.assertRaisesRegex(DocumentError, "does not exist"):
            ingest_file(self.root / "nothing.pdf", store=self.store)
        with self.assertRaisesRegex(DocumentError, "does not exist"):
            ingest_file(self.root, store=self.store)

    def test_large_file_rejected_early(self):
        with patch("equipops_documents.MAX_SOURCE_BYTES", 16):
            with self.assertRaisesRegex(DocumentError, "between 1 byte"):
                self.import_manual()

    def test_extract_limit_does_not_write_catalog(self):
        with patch("equipops_documents.MAX_TEXT_CHARS", 10):
            with self.assertRaisesRegex(DocumentError, "exceeds"):
                self.import_manual()
        self.assertFalse((self.store / "catalog.json").exists())

    def test_stats_and_iter_blocks_api(self):
        entry = self.import_manual(asset_id="SK-301")["document"]
        blocks = list(iter_blocks(self.store, asset_id="SK-301"))
        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[0]["reference"].startswith(entry["id"] + "#lines:"))
        self.assertEqual(blocks[0]["asset_ids"], ["SK-301"])
        self.assertEqual(list(iter_blocks(self.store, asset_id="WL-201")), [])
        stats = document_stats(self.store)
        self.assertEqual(stats["source_files"], 1)
        self.assertEqual(stats["linked_assets"], 1)
        self.assertEqual(stats["extracted_blocks"], 2)

    def test_cli_end_to_end(self):
        self.assertEqual(main(["--store", str(self.store), "--data", str(self.fleet),
                               "ingest", str(self.manual), "--asset", "EX-101"]), 0)
        self.assertEqual(main(["--store", str(self.store), "list"]), 0)
        doc_id = list_documents(self.store)[0]["id"]
        self.assertEqual(main(["--store", str(self.store), "inspect", doc_id]), 0)
        self.assertEqual(main(["--store", str(self.store), "stats"]), 0)
        self.assertEqual(main(["--store", str(self.store), "remove", doc_id]), 0)

    def test_cli_partial_folder_import(self):
        bad = self.root / "bad.txt"
        bad.write_text("no", encoding="utf-8")
        (self.root / "ignore.csv").write_text("nonsupported", encoding="utf-8")
        code = main(["--store", str(self.store), "ingest", str(self.root)])
        self.assertEqual(code, 1)
        self.assertEqual(len(list_documents(self.store)), 1)

    def test_recursive_folder_and_supported_files(self):
        nested = self.root / "nested"
        nested.mkdir()
        second = nested / "another.txt"
        second.write_text("This is an independent service bulletin with a unique new service interval.\n", encoding="utf-8")
        files, skipped = _candidate_files(self.root, recursive=False)
        self.assertEqual(files, [self.manual])
        self.assertEqual(skipped, 1)  # The Step 1 JSON store is unsupported and ignored.
        files, _ = _candidate_files(self.root, recursive=True)
        self.assertIn(second, files)
        self.assertEqual(main(["--store", str(self.store), "ingest", str(self.root), "--recursive"]), 0)
        self.assertEqual(len(list_documents(self.store)), 2)

    def _make_pdf(self, path: Path, paragraphs: list[str], *, password: str | None = None):
        """Create a tiny real text PDF using only the declared pypdf dependency."""
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        font = writer._add_object(DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }))
        for paragraph in paragraphs:
            page = writer.add_blank_page(width=612, height=792)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            })
            if paragraph:
                stream = DecodedStreamObject()
                safe_text = paragraph.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                stream.set_data(f"BT /F1 12 Tf 45 700 Td ({safe_text}) Tj ET".encode("ascii"))
                page[NameObject("/Contents")] = writer._add_object(stream)
        if password is not None:
            writer.encrypt(password)
        with path.open("wb") as handle:
            writer.write(handle)

    def test_pdf_extraction_page_provenance(self):
        pdf_path = self.root / "service.pdf"
        self._make_pdf(pdf_path, [
            "Page one: check hydraulic fluid before every shift.",
            "Page two: inspect tracks for visible damage.",
        ])
        result = ingest_file(pdf_path, store=self.store, data_path=self.fleet)
        self.assertEqual(result["document"]["page_count"], 2)
        blocks = load_blocks(self.store, result["document"]["id"])
        self.assertEqual([b["locator"] for b in blocks], ["page:1", "page:2"])
        self.assertIn("hydraulic fluid", blocks[0]["text"])

    def test_pdf_blank_or_scanned_rejected(self):
        pdf_path = self.root / "scanned.pdf"
        self._make_pdf(pdf_path, [""])
        with self.assertRaisesRegex(DocumentError, "insufficient"):
            ingest_file(pdf_path, store=self.store, data_path=self.fleet)
        self.assertEqual(list_documents(self.store), [])

    def test_password_protected_pdf_rejected(self):
        pdf_path = self.root / "password.pdf"
        self._make_pdf(pdf_path, ["Encrypted service manual for designated technicians."],
                       password="testing")
        with self.assertRaisesRegex(DocumentError, "Password-protected"):
            ingest_file(pdf_path, store=self.store, data_path=self.fleet)

    def test_docx_paragraphs_and_tables_in_document_order(self):
        from docx import Document
        path = self.root / "manual.docx"
        doc = Document()
        doc.add_paragraph("First paragraph: inspect the lift cylinder and fittings.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Oil grade"
        table.cell(0, 1).text = "Approved manufacturer specification"
        table.cell(1, 0).text = "Inspection"
        table.cell(1, 1).text = "Check before each shift"
        doc.add_paragraph("Final paragraph: follow site safety procedures.")
        doc.save(path)
        result = ingest_file(path, store=self.store, asset_id="WL-201", data_path=self.fleet)
        blocks = load_blocks(self.store, result["document"]["id"])
        self.assertEqual([b["locator"] for b in blocks],
                         ["paragraph:1", "table:1:row:1", "table:1:row:2", "paragraph:3"])
        self.assertIn("Oil grade | Approved", blocks[1]["text"])
        self.assertEqual(result["document"]["asset_ids"], ["WL-201"])

    def test_docx_zip_bomb_size_guard(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("This is a sample document with a technical service paragraph.")
        path = self.root / "manual.docx"
        doc.save(path)
        with patch("equipops_documents.MAX_DOCX_UNCOMPRESSED_BYTES", 10):
            with self.assertRaisesRegex(DocumentError, "excessive uncompressed"):
                ingest_file(path, store=self.store, data_path=self.fleet)

    def test_empty_pdf_does_not_leave_catalog(self):
        with patch("equipops_documents._pdf_blocks", return_value=([], ["no pages"], 1)):
            path = self.root / "fake.pdf"
            path.write_bytes(b"fakepdfpayload")
            with self.assertRaisesRegex(DocumentError, "insufficient"):
                ingest_file(path, store=self.store, data_path=self.fleet)
        self.assertFalse((self.store / "catalog.json").exists())


if __name__ == "__main__":
    unittest.main()
