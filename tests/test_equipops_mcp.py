"""Step 12 MCP adapter, real domain service and optional protocol integration tests."""
from __future__ import annotations

import asyncio
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from equipops_mcp import (MCPBridgeError, TOOL_NAMES, _clean_result, _ensure_database,
                          _mcp_sdk, build_server, client_command, dispatch, main,
                          parse_arguments)
from equipops_database import initialize


class MCPBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / 'fleet.sqlite3'
        # initialize SQL schema, then insert a fleet using the public SQL services
        initialize(self.db)

    def test_tool_inventory(self):
        self.assertEqual(len(TOOL_NAMES), 9)
        self.assertIn('fleet_summary', TOOL_NAMES)
        self.assertIn('manual_answer', TOOL_NAMES)

    def test_dispatch_actual_sql_summary(self):
        answer = dispatch('fleet_summary', {}, db_path=self.db)
        self.assertIsInstance(answer, dict)
        self.assertEqual(answer['asset_count'], 0)

    def test_no_missing_db_created_by_client(self):
        absent = Path(self.temp.name) / 'missing.sqlite3'
        with self.assertRaises(MCPBridgeError):
            _ensure_database(absent)
        self.assertFalse(absent.exists())

    def test_unknown_tool_rejected(self):
        with self.assertRaises(ValueError):
            dispatch('delete_asset', {}, db_path=self.db)

    def test_wrong_arguments_rejected(self):
        with self.assertRaises(ValueError):
            dispatch('fleet_summary', {'delete': True}, db_path=self.db)

    def test_injection_in_tool_name_rejected(self):
        with self.assertRaises(ValueError):
            dispatch('../../etc/passwd', {}, db_path=self.db)

    def test_wrong_date_rejected(self):
        with self.assertRaises(ValueError):
            dispatch('check_availability', {'start': 'tomorrow', 'end': '2027-02-01', 'category': None}, db_path=self.db)

    def test_tool_cannot_write(self):
        with self.assertRaises(ValueError):
            dispatch('book', {'asset_id': 'X'}, db_path=self.db)

    def test_parse_empty_dict(self):
        self.assertEqual(parse_arguments('{}'), {})

    def test_parse_bad_json(self):
        with self.assertRaises(MCPBridgeError):
            parse_arguments('{')

    def test_parse_nonobject(self):
        with self.assertRaises(MCPBridgeError):
            parse_arguments('[]')

    def test_parse_too_large(self):
        with self.assertRaises(MCPBridgeError):
            parse_arguments(' '*8193)

    def test_result_structured(self):
        result = MagicMock()
        result.is_error = False
        result.structured_content = {'count': 4}
        self.assertEqual(_clean_result(result), {'count': 4})

    def test_result_content_fallback(self):
        result = MagicMock()
        result.is_error = False
        result.structured_content = None
        result.content = [type('Text', (), {'text': '{"count": 4}'})()]
        self.assertEqual(_clean_result(result), {'count': 4})

    def test_protocol_error_rejected(self):
        result = MagicMock()
        result.is_error = True
        result.content = [type('Text', (), {'text': 'bad arguments'})()]
        with self.assertRaisesRegex(MCPBridgeError, 'bad arguments'):
            _clean_result(result)

    def test_invalid_content_rejected(self):
        result = MagicMock()
        result.is_error = False
        result.structured_content = None
        result.content = [type('Text', (), {'text': 'nonsense'})()]
        with self.assertRaises(MCPBridgeError):
            _clean_result(result)

    def test_error_propagates_if_backend_fails(self):
        with patch('equipops_mcp.run_tool', side_effect=RuntimeError('backend failure')):
            with self.assertRaisesRegex(RuntimeError, 'backend failure'):
                dispatch('fleet_summary', {}, db_path=self.db)

    def test_result_size_limit(self):
        with patch('equipops_mcp.run_tool', return_value={'a': 'x' * 100000}):
            with self.assertRaisesRegex(MCPBridgeError, 'too large'):
                dispatch('fleet_summary', {}, db_path=self.db)

    def test_main_rejects_unavailable_db(self):
        missing = str(Path(self.temp.name) / 'absent.sqlite3')
        with self.assertRaises(SystemExit) as info:
            main(['list', '--db', missing])
        self.assertEqual(info.exception.code, 2)

    def test_reject_unknown_client_action(self):
        with self.assertRaises(MCPBridgeError):
            asyncio.run(client_command('purge', db_path=self.db))

    def test_no_extra_parameters_in_client(self):
        with self.assertRaises(ValueError):
            asyncio.run(client_command('call', name='fleet_summary', arguments={'x': 'y'}, db_path=self.db))

    def test_client_uses_actual_mcp_discovery_mock(self):
        # Fake protocol transport tests business logic without claiming SDK runtime coverage.
        class FakeTools:
            tools = [type('T', (), {'name': 'fleet_summary', 'description': 'Summary',
                                    'input_schema': {'type': 'object'}})()]
        class FakeClient:
            def __init__(self, params):
                self.params = params
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def list_tools(self): return FakeTools()
            async def call_tool(self, name, arguments):
                return type('R', (), {'is_error': False, 'structured_content': {'ok': True}})()
        with patch('equipops_mcp._mcp_sdk', return_value=(object(), FakeClient, lambda **kw: kw)):
            out = asyncio.run(client_command('call', name='fleet_summary', arguments={}, db_path=self.db))
            self.assertEqual(out['result'], {'ok': True})
            self.assertTrue(out['read_only'])
            info = asyncio.run(client_command('list', db_path=self.db))
            self.assertEqual(info['tools'][0]['name'], 'fleet_summary')

    def test_client_rejects_nonadvertised(self):
        class FakeTools: tools = []
        class FakeClient:
            def __init__(self, params): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def list_tools(self): return FakeTools()
        with patch('equipops_mcp._mcp_sdk', return_value=(object(), FakeClient, lambda **kw: kw)):
            with self.assertRaisesRegex(MCPBridgeError, 'not advertised'):
                asyncio.run(client_command('call', name='fleet_summary', arguments={}, db_path=self.db))


class MCPProtocolIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(__import__('importlib').util.find_spec('mcp') is not None,
                         'MCP SDK v2 not installed in this environment')
    def test_real_in_process_protocol_list_and_call(self):
        from mcp import Client
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'fleet.sqlite3'
            initialize(db)
            server = build_server(db_path=db)
            async def run():
                async with Client(server) as session:
                    available = await session.list_tools()
                    names = {tool.name for tool in available.tools}
                    self.assertEqual(names, TOOL_NAMES)
                    result = await session.call_tool('fleet_summary', {})
                    self.assertFalse(result.is_error)
                    self.assertIsInstance(_clean_result(result), dict)
            asyncio.run(run())

if __name__ == '__main__':
    unittest.main()
