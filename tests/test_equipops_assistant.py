"""Step 2: offline tests for the real Step 1 fleet and mocked Responses API.

No API key, network, model dependency, or project data is required.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from equipops_core import (
    EquipOpsError, add_asset, change_status, initialize, load_state, reserve,
)
from equipops_assistant import (
    AssistantError, DEFAULT_MODEL, INSTRUCTIONS, TOOLS, _typed_args, _usage,
    ask, main, run_tool,
)


def msg(answer: str, input_tokens: int | None = 10, output_tokens: int = 5):
    usage = (SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
             if input_tokens is not None else None)
    return SimpleNamespace(output=[], output_text=answer, usage=usage)


def tool_call(name: str, args: dict, *, call_id: str = "call_1",
              usage=None, item_kind: str = "dict"):
    item = {"type": "function_call", "name": name,
            "call_id": call_id, "arguments": json.dumps(args)}
    if item_kind == "model_dump":
        wrapper = SimpleNamespace(model_dump=lambda **kwargs: item)
        output = [wrapper]
    else:
        output = [item]
    return SimpleNamespace(output=output, output_text="", usage=usage)


class DomainToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name) / "data.json"
        initialize(self.store, currency="CAD")
        add_asset(self.store, "EX-101", "Mini excavator", "excavator", "240.00")
        add_asset(self.store, "WL-201", "Wheel loader", "loader", "325.00")
        add_asset(self.store, "SK-301", "Skid steer", "skid_steer", "185.00")
        self.base_booking = reserve(self.store, "EX-101", "Private Customer",
                                    "2035-01-10", "2035-01-12")

    def test_fleet_summary_real_state(self):
        result = run_tool("fleet_summary", {}, data_path=self.store)
        self.assertEqual(result["asset_count"], 3)
        self.assertEqual(result["scheduled_gross_value"], "720.00")
        self.assertEqual(result["currency"], "CAD")

    def test_assets_are_from_real_state(self):
        result = run_tool("list_assets", {"status": None, "category": None}, data_path=self.store)
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["items"][0]["id"], "EX-101")
        self.assertEqual(result["items"][0]["daily_rate"], "240.00")

    def test_assets_filter_by_status(self):
        change_status(self.store, "WL-201", "maintenance")
        results = run_tool("list_assets", {"status": "maintenance", "category": None},
                           data_path=self.store)
        self.assertEqual([a["id"] for a in results["items"]], ["WL-201"])

    def test_assets_filter_by_category_case_insensitive(self):
        results = run_tool("list_assets", {"status": None, "category": "EXCAVATOR"},
                           data_path=self.store)
        self.assertEqual([a["id"] for a in results["items"]], ["EX-101"])

    def test_availability_returns_only_unbooked(self):
        result = run_tool("check_availability", {"start": "2035-01-11",
                          "end": "2035-01-12", "category": None}, data_path=self.store)
        self.assertEqual([a["id"] for a in result["items"]], ["SK-301", "WL-201"])

    def test_availability_category(self):
        result = run_tool("check_availability", {"start": "2035-01-11",
                          "end": "2035-01-12", "category": "loader"}, data_path=self.store)
        self.assertEqual([a["id"] for a in result["items"]], ["WL-201"])

    def test_availability_invalid_date(self):
        with self.assertRaises(EquipOpsError):
            run_tool("check_availability", {"start": "2035-02-31", "end": "2035-03-01",
                      "category": None}, data_path=self.store)

    def test_bookings_redact_customers(self):
        result = run_tool("list_bookings", {"asset_id": None, "status": None},
                          data_path=self.store)
        self.assertEqual(result["count"], 1)
        self.assertNotIn("Private Customer", json.dumps(result))
        self.assertNotIn("customer", result["items"][0])
        self.assertEqual(result["items"][0]["scheduled_value"], "720.00")

    def test_bookings_filter_by_asset(self):
        result = run_tool("list_bookings", {"asset_id": "wl-201", "status": None},
                          data_path=self.store)
        self.assertEqual(result["count"], 0)

    def test_bookings_filter_by_status(self):
        result = run_tool("list_bookings", {"asset_id": None, "status": "closed"},
                          data_path=self.store)
        self.assertEqual(result["count"], 0)

    def test_booking_quote_exact_money_and_days(self):
        result = run_tool("quote_rental", {"asset_id": "WL-201", "start": "2035-01-10",
                          "end": "2035-01-12"}, data_path=self.store)
        self.assertEqual(result["days"], 3)
        self.assertEqual(result["daily_rate"], "325.00")
        self.assertEqual(result["scheduled_quote"], "975.00")
        self.assertFalse(result["booking_created"])
        self.assertEqual(len(load_state(self.store)["bookings"]), 1)

    def test_booking_quote_rejects_existing_overlap(self):
        with self.assertRaisesRegex(EquipOpsError, "unavailable"):
            run_tool("quote_rental", {"asset_id": "EX-101", "start": "2035-01-12",
                      "end": "2035-01-14"}, data_path=self.store)

    def test_booking_quote_rejects_maintenance(self):
        change_status(self.store, "WL-201", "maintenance")
        with self.assertRaisesRegex(EquipOpsError, "unavailable"):
            run_tool("quote_rental", {"asset_id": "WL-201", "start": "2035-01-11",
                      "end": "2035-01-13"}, data_path=self.store)

    def test_booking_quote_rejects_unknown_asset(self):
        with self.assertRaisesRegex(EquipOpsError, "Unknown asset"):
            run_tool("quote_rental", {"asset_id": "NO-999", "start": "2035-01-11",
                      "end": "2035-01-13"}, data_path=self.store)

    def test_booking_quote_rejects_backwards_range(self):
        with self.assertRaises(EquipOpsError):
            run_tool("quote_rental", {"asset_id": "WL-201", "start": "2035-01-13",
                      "end": "2035-01-11"}, data_path=self.store)

    def test_unsupported_tool_fails_closed(self):
        with self.assertRaises(AssistantError):
            run_tool("run_shell", {}, data_path=self.store)

    def test_missing_required_nullable_fields_rejected(self):
        with self.assertRaises(AssistantError):
            _typed_args("list_assets", {"status": None})

    def test_extra_field_rejected(self):
        with self.assertRaises(AssistantError):
            _typed_args("fleet_summary", {"allow_writes": True})

    def test_wrong_type_rejected(self):
        with self.assertRaises(AssistantError):
            _typed_args("quote_rental", {"asset_id": 42, "start": "2035-01-11",
                                         "end": "2035-01-13"})

    def test_bad_status_rejected(self):
        with self.assertRaises(AssistantError):
            _typed_args("list_assets", {"status": "reserved", "category": None})

    def test_bad_blank_argument_rejected(self):
        with self.assertRaises(AssistantError):
            _typed_args("list_assets", {"status": None, "category": "  "})

    def test_non_dict_arguments_rejected(self):
        with self.assertRaises(AssistantError):
            _typed_args("fleet_summary", [])

    def test_invalid_store_raises(self):
        with self.assertRaises(EquipOpsError):
            run_tool("fleet_summary", {}, data_path="does-not-exist.json")

    def test_no_write_tools_exposed(self):
        names = {tool["name"] for tool in TOOLS}
        self.assertEqual(names, {"fleet_summary", "list_assets", "check_availability",
                                 "list_bookings", "quote_rental"})
        self.assertIn("read-only", INSTRUCTIONS.lower())

    def test_strict_tool_schemas(self):
        for tool in TOOLS:
            with self.subTest(tool=tool["name"]):
                self.assertTrue(tool["strict"])
                self.assertFalse(tool["parameters"]["additionalProperties"])
                self.assertEqual(set(tool["parameters"]["required"]),
                                 set(tool["parameters"]["properties"]))

    def test_truncation_does_not_misreport_count(self):
        # 45 assets and one booking; only 40 can be sent in one tool output.
        for n in range(42):
            add_asset(self.store, f"ZZ-{n:03d}", "Rental equipment", "other", "1.00")
        result = run_tool("list_assets", {"status": None, "category": None},
                          data_path=self.store)
        self.assertEqual(result["count"], 45)
        self.assertEqual(len(result["items"]), 40)
        self.assertTrue(result["truncated"])


class ResponseLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name) / "fleet.json"
        initialize(self.store, currency="CAD")
        add_asset(self.store, "EX-101", "Mini excavator", "excavator", "240.00")

    def fake(self, *responses):
        client = Mock()
        client.responses.create.side_effect = responses
        return client

    def test_direct_answer_one_request(self):
        client = self.fake(msg("Utilization means days booked / days available."))
        result = ask("What is utilization?", data_path=self.store, client=client)
        self.assertEqual(result["tool_calls"], [])
        self.assertEqual(result["model_requests"], 1)
        self.assertTrue(result["read_only"])
        self.assertEqual(result["usage"], {"input_tokens": 10, "output_tokens": 5})
        self.assertFalse(client.responses.create.call_args.kwargs["store"])

    def test_one_real_tool_call_and_replay(self):
        client = self.fake(
            tool_call("fleet_summary", {}, item_kind="model_dump"),
            msg("The fleet has one asset."))
        result = ask("How many assets are there?", data_path=self.store, client=client)
        self.assertEqual(result["tool_calls"][0]["result"]["asset_count"], 1)
        self.assertEqual(result["model_requests"], 2)
        calls = client.responses.create.call_args_list
        self.assertEqual(calls[0].kwargs["tool_choice"], "auto")
        self.assertEqual(calls[1].kwargs["input"][1]["type"], "function_call")
        self.assertEqual(calls[1].kwargs["input"][2]["type"], "function_call_output")
        self.assertEqual(calls[1].kwargs["input"][2]["call_id"], "call_1")

    def test_two_sequential_tools(self):
        client = self.fake(
            tool_call("list_assets", {"status": None, "category": None}),
            tool_call("quote_rental", {"asset_id": "EX-101", "start": "2035-02-01",
                                       "end": "2035-02-03"}, call_id="call_2"),
            msg("One excavator. Three days costs CAD 720.00."))
        result = ask("What assets and quote?", data_path=self.store, client=client)
        self.assertEqual(len(result["tool_calls"]), 2)
        self.assertEqual(result["tool_calls"][1]["result"]["scheduled_quote"], "720.00")
        self.assertEqual(result["model_requests"], 3)
        self.assertEqual(len(load_state(self.store)["bookings"]), 0)

    def test_tool_validation_error_returned_to_model(self):
        client = self.fake(
            tool_call("quote_rental", {"asset_id": "EX-101", "start": "2035-02-05",
                                       "end": "2035-02-01"}),
            msg("Those dates are invalid."))
        result = ask("Quote an invalid range", data_path=self.store, client=client)
        self.assertTrue(result["tool_calls"][0]["result"]["tool_failed"])
        self.assertEqual(result["model_requests"], 2)

    def test_no_network_call_when_store_missing(self):
        client = self.fake(msg("Not called"))
        with self.assertRaises(EquipOpsError):
            ask("Hello", data_path=self.store.parent / "missing.json", client=client)
        client.responses.create.assert_not_called()

    def test_invalid_question(self):
        for bad in (None, "", "   ", "x" * 4001):
            with self.subTest(bad=str(bad)[:9]), self.assertRaises(AssistantError):
                ask(bad, data_path=self.store, client=self.fake())

    def test_invalid_model(self):
        with self.assertRaises(AssistantError):
            ask("Question", data_path=self.store, model="", client=self.fake())

    def test_invalid_tool_budget(self):
        for bad in (0, -1, 9, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(AssistantError):
                ask("Question", data_path=self.store, max_tool_calls=bad, client=self.fake())

    def test_parallel_tool_calls_rejected(self):
        response = tool_call("fleet_summary", {})
        response.output.append({"type": "function_call", "call_id": "call_2",
                                "name": "fleet_summary", "arguments": "{}"})
        client = self.fake(response)
        with self.assertRaisesRegex(AssistantError, "parallel"):
            ask("question", data_path=self.store, client=client)

    def test_unknown_tool_rejected(self):
        with self.assertRaisesRegex(AssistantError, "Unsupported tool"):
            ask("question", data_path=self.store,
                client=self.fake(tool_call("delete_everything", {})))

    def test_nonjson_tool_arguments_rejected(self):
        call = tool_call("fleet_summary", {})
        call.output[0]["arguments"] = "{invalid"
        with self.assertRaisesRegex(AssistantError, "not valid JSON"):
            ask("question", data_path=self.store, client=self.fake(call))

    def test_missing_tool_call_id_rejected(self):
        call = tool_call("fleet_summary", {})
        call.output[0]["call_id"] = ""
        with self.assertRaisesRegex(AssistantError, "invalid tool call"):
            ask("question", data_path=self.store, client=self.fake(call))

    def test_tool_limit_sets_no_more_tools(self):
        client = self.fake(tool_call("fleet_summary", {}), msg("One asset."))
        ask("question", data_path=self.store, client=client, max_tool_calls=1)
        self.assertEqual(client.responses.create.call_args.kwargs["tool_choice"], "none")

    def test_tool_call_after_limit_fails_closed(self):
        client = self.fake(tool_call("fleet_summary", {}),
                           tool_call("fleet_summary", {}, call_id="call_2"))
        with self.assertRaisesRegex(AssistantError, "budget"):
            ask("question", data_path=self.store, client=client, max_tool_calls=1)

    def test_duplicate_call_id_rejected(self):
        client = self.fake(tool_call("fleet_summary", {}),
                           tool_call("fleet_summary", {}, call_id="call_1"))
        with self.assertRaisesRegex(AssistantError, "reused"):
            ask("question", data_path=self.store, client=client)

    def test_output_tokens_capped(self):
        client = self.fake(msg("done"))
        ask("question", data_path=self.store, client=client)
        self.assertEqual(client.responses.create.call_args.kwargs["max_output_tokens"], 1800)

    def test_no_answer_rejected(self):
        with self.assertRaisesRegex(AssistantError, "no usable answer"):
            ask("question", data_path=self.store, client=self.fake(msg("  ")))

    def test_no_output_list_rejected(self):
        response = SimpleNamespace(output=None, output_text="irrelevant", usage=None)
        with self.assertRaisesRegex(AssistantError, "output item list"):
            ask("question", data_path=self.store, client=self.fake(response))

    def test_unserializable_output_rejected(self):
        response = SimpleNamespace(output=[SimpleNamespace(type="weird")], output_text="x", usage=None)
        with self.assertRaisesRegex(AssistantError, "Unsupported"):
            ask("question", data_path=self.store, client=self.fake(response))

    def test_missing_usage_report_is_null_not_invented(self):
        response = msg("Answer", input_tokens=None)
        result = ask("question", data_path=self.store, client=self.fake(response))
        self.assertIsNone(result["usage"])

    def test_usage_totals_across_requests(self):
        a = tool_call("fleet_summary", {}, usage=SimpleNamespace(input_tokens=15, output_tokens=10))
        b = msg("Answer", 20, 8)
        result = ask("question", data_path=self.store, client=self.fake(a, b))
        self.assertEqual(result["usage"], {"input_tokens": 35, "output_tokens": 18})

    def test_request_parallel_disabled(self):
        client = self.fake(msg("done"))
        ask("question", data_path=self.store, client=client)
        self.assertIs(client.responses.create.call_args.kwargs["parallel_tool_calls"], False)

    def test_no_api_key_when_injected_client(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(ask("hello", data_path=self.store,
                                 client=self.fake(msg("hi")))["answer"], "hi")

    def test_failed_sdk_call_propagates_without_mutation(self):
        before = self.store.read_bytes()
        client = self.fake(RuntimeError("remote failure"))
        with self.assertRaisesRegex(RuntimeError, "remote failure"):
            ask("question", data_path=self.store, client=client)
        self.assertEqual(self.store.read_bytes(), before)

    def test_ai_cannot_mutate_store(self):
        before = self.store.read_bytes()
        client = self.fake(tool_call("quote_rental", {"asset_id": "EX-101",
                                  "start": "2035-02-01", "end": "2035-02-03"}),
                           msg("Quote only"))
        ask("quote", data_path=self.store, client=client)
        self.assertEqual(self.store.read_bytes(), before)

    def test_cli_success(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = main(["--data", str(self.store), "How many assets?"],
                      client=self.fake(msg("One")))
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["answer"], "One")

    def test_cli_missing_store_error(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            rc = main(["--data", str(self.store.parent / "missing"), "How many assets?"],
                      client=self.fake(msg("One")))
        self.assertEqual(rc, 2)
        self.assertIn("Data store not found", error.getvalue())

    def test_cli_api_failure_clean(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            rc = main(["--data", str(self.store), "Question"],
                      client=self.fake(RuntimeError("connection interrupted")))
        self.assertEqual(rc, 1)
        self.assertIn("Model API request failed", error.getvalue())

    def test_usage_helper_valid(self):
        self.assertEqual(_usage(msg("x")), {"input_tokens": 10, "output_tokens": 5})

    def test_usage_helper_missing(self):
        self.assertIsNone(_usage(msg("x", input_tokens=None)))

    def test_usage_helper_invalid(self):
        self.assertIsNone(_usage(SimpleNamespace(usage=SimpleNamespace(
            input_tokens=-1, output_tokens=2))))


class DotEnvConfigurationTests(unittest.TestCase):
    """Verify project-root .env configuration without making API requests."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "fleet.json"
        initialize(self.store, currency="CAD")
        add_asset(self.store, "EX-101", "Mini excavator", "excavator", "240.00")

    @staticmethod
    def fake_openai_module():
        from types import ModuleType
        module = ModuleType("openai")
        module.OpenAI = Mock()
        return module

    def test_ask_reads_project_env_and_constructs_client(self):
        from equipops_assistant import ask
        (self.root / ".env").write_text("OPENAI_API_KEY=test-key-from-dotenv\n", encoding="utf-8")
        with patch.dict("os.environ", {}, clear=True), \
                patch("equipops_assistant.PROJECT_ROOT", self.root), \
                patch.dict("sys.modules", {"openai": self.fake_openai_module()}) as module_patch:
            client_cls = sys.modules["openai"].OpenAI
            client_cls.return_value.responses.create.return_value = msg("Hello")
            result = ask("What is in the fleet?", data_path=self.store)
            self.assertEqual(result["answer"], "Hello")
            self.assertEqual(__import__("os").environ["OPENAI_API_KEY"], "test-key-from-dotenv")
            client_cls.assert_called_once_with()

    def test_cli_model_reads_env(self):
        from equipops_assistant import build_parser
        (self.root / ".env").write_text(
            "OPENAI_API_KEY=test-key\nOPENAI_MODEL=example-model\n", encoding="utf-8")
        with patch.dict("os.environ", {}, clear=True), \
                patch("equipops_assistant.PROJECT_ROOT", self.root):
            args = build_parser().parse_args(["Fleet status?"])
            self.assertEqual(args.model, "example-model")

    def test_absent_key_mentions_env_file(self):
        from equipops_assistant import AssistantError, ask
        with patch.dict("os.environ", {}, clear=True), \
                patch("equipops_assistant.PROJECT_ROOT", self.root):
            with self.assertRaisesRegex(AssistantError, r"OPENAI_API_KEY.*\.env"):
                ask("Fleet status?", data_path=self.store)

    def test_system_key_not_overwritten_by_env(self):
        from equipops_assistant import ask
        (self.root / ".env").write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
        with patch.dict("os.environ", {"OPENAI_API_KEY": "from-system"}, clear=True), \
                patch("equipops_assistant.PROJECT_ROOT", self.root), \
                patch.dict("sys.modules", {"openai": self.fake_openai_module()}):
            client_cls = sys.modules["openai"].OpenAI
            client_cls.return_value.responses.create.return_value = msg("ok")
            self.assertEqual(ask("hello", data_path=self.store)["answer"], "ok")
            self.assertEqual(__import__("os").environ["OPENAI_API_KEY"], "from-system")


if __name__ == "__main__":
    unittest.main()
