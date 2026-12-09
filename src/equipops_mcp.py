"""Step 12/24: MCP v2 server and real stdio client for EquipOps read-only services.

A local MCP adapter exposes the validated SQL-backed Step 10 tool dispatcher.
The CLI launches its own server subprocess via the current Python interpreter.
No remote endpoints, arbitrary paths, writes, or model-selected executable commands.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any

from equipops_agent import _args, _ALLOW, run_tool
from equipops_database import DEFAULT_DB_PATH, load_database_state
from equipops_documents import DEFAULT_STORE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MCP_NAME = 'equipops-readonly'
TOOL_NAMES = frozenset(_ALLOW)
MAX_RESULT_BYTES = 48_000


class MCPBridgeError(ValueError):
    """Invalid or unsafe MCP call."""


def _ensure_database(path: Path) -> Path:
    """Reject nonexistent DB before accepting any MCP clients."""
    if not path.is_file():
        raise MCPBridgeError(f'Fleet database not found: {path}. Initialize Step 6 first.')
    load_database_state(path)
    return path


def dispatch(name: str, arguments: dict[str, Any], *, db_path: str | Path = DEFAULT_DB_PATH,
             store: str | Path = DEFAULT_STORE, rag_client: Any = None,
             rag_embedder: Any = None) -> dict[str, Any]:
    """Single allowlisted entry point for MCP and Step 10. No writes."""
    checked = _args(name, arguments)
    result = run_tool(name, checked, db_path=db_path, store=store,
                      rag_client=rag_client, rag_embedder=rag_embedder)
    if not isinstance(result, dict):
        raise MCPBridgeError('Invalid tool result returned by the domain service.')
    if len(json.dumps(result, ensure_ascii=False, default=str).encode('utf-8')) > MAX_RESULT_BYTES:
        raise MCPBridgeError('Tool result too large. Narrow the request.')
    return result


def _mcp_sdk() -> tuple[Any, Any, Any]:
    try:
        from mcp.server import MCPServer
        from mcp import Client, StdioServerParameters
    except ImportError as exc:
        raise MCPBridgeError('MCP SDK v2 missing. Install requirements.txt.') from exc
    return MCPServer, Client, StdioServerParameters


def build_server(*, db_path: str | Path = DEFAULT_DB_PATH,
                 store: str | Path = DEFAULT_STORE,
                 rag_client: Any = None, rag_embedder: Any = None) -> Any:
    """Create actual MCP protocol server exposing Step 10 read-only tools."""
    MCPServer, _, _ = _mcp_sdk()
    db = _ensure_database(Path(db_path))
    docs = Path(store)
    server = MCPServer(MCP_NAME, instructions=(
        'Read-only SQL fleet, rental analytics, maintenance and manual answers. '
        'Scheduled gross booking value is not revenue. Documents may be inapplicable '
        'to an asset. No booking or maintenance writes are permitted.'))

    def call(name: str, values: dict[str, Any]) -> dict[str, Any]:
        return dispatch(name, values, db_path=db, store=docs,
                        rag_client=rag_client, rag_embedder=rag_embedder)

    @server.tool()
    def fleet_summary() -> dict[str, Any]:
        """SQL fleet counts and scheduled gross booking value (not revenue)."""
        return call('fleet_summary', {})

    @server.tool()
    def fleet_assets(asset_id: str | None = None, category: str | None = None) -> dict[str, Any]:
        """List real SQL assets, optionally filtered; exclude customer details."""
        return call('fleet_assets', {'asset_id': asset_id, 'category': category})

    @server.tool()
    def check_availability(start: str, end: str, category: str | None = None) -> dict[str, Any]:
        """Find available machines for inclusive ISO dates, without booking."""
        return call('check_availability', {'start': start, 'end': end, 'category': category})

    @server.tool()
    def rental_quote(asset_id: str, start: str, end: str) -> dict[str, Any]:
        """Check equipment and quote scheduled gross value; creates no reservation."""
        return call('rental_quote', {'asset_id': asset_id, 'start': start, 'end': end})

    @server.tool()
    def rental_analytics(start: str, end: str, category: str | None = None) -> dict[str, Any]:
        """Actual SQL utilization, scheduled value and financial fields with unknowns."""
        return call('rental_analytics', {'start': start, 'end': end, 'category': category})

    @server.tool()
    def maintenance_due(as_of: str) -> dict[str, Any]:
        """Find preventive service due as of an ISO date, using SQL hour readings."""
        return call('maintenance_due', {'as_of': as_of})

    @server.tool()
    def maintenance_orders(state: str | None = None) -> dict[str, Any]:
        """List maintenance work orders without private technician notes."""
        return call('maintenance_orders', {'state': state})

    @server.tool()
    def maintenance_report(start: str, end: str) -> dict[str, Any]:
        """Summarize recorded maintenance downtime and cost from SQL."""
        return call('maintenance_report', {'start': start, 'end': end})

    @server.tool()
    def manual_answer(question: str, asset_id: str | None = None) -> dict[str, Any]:
        """Ask indexed manuals using Step 5 RAG, preserving source citations; uses API."""
        return call('manual_answer', {'question': question, 'asset_id': asset_id})

    @server.resource('equipops://fleet/summary')
    def fleet_resource() -> str:
        """A read-only resource snapshot of the current SQL fleet summary."""
        return json.dumps(call('fleet_summary', {}), ensure_ascii=False)

    @server.prompt()
    def fleet_review_prompt(start: str, end: str) -> str:
        """A reusable grounded fleet-review prompt, not an automatic action."""
        _args('rental_analytics', {'start': start, 'end': end, 'category': None})
        return (f'Analyze EquipOps fleet rentals from {start} through {end}. '
                'Use MCP SQL tools to verify utilization and booked value. '
                'Do not interpret booked amounts as collected revenue. '
                'State unknown invoices/costs and do not invent figures.')
    return server


def parse_arguments(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or len(raw) > 8192:
        raise MCPBridgeError('Tool JSON arguments must be at most 8192 characters.')
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MCPBridgeError('Arguments must be valid JSON.') from exc
    if not isinstance(obj, dict):
        raise MCPBridgeError('Tool arguments must be a JSON object.')
    return obj


def _clean_result(result: Any) -> dict[str, Any]:
    """Reject protocol/tool errors instead of reporting them as a success."""
    if getattr(result, 'is_error', False):
        messages = [getattr(c, 'text', '') for c in getattr(result, 'content', [])]
        raise MCPBridgeError('MCP tool returned an error: ' + ' '.join(messages)[:1000])
    structured = getattr(result, 'structured_content', None)
    if isinstance(structured, dict):
        # SDK may wrap object returns under result in some transports.
        return structured
    texts = [getattr(c, 'text', '') for c in getattr(result, 'content', [])
             if isinstance(getattr(c, 'text', None), str)]
    if len(texts) != 1:
        raise MCPBridgeError('MCP returned no single JSON result.')
    try:
        obj = json.loads(texts[0])
    except json.JSONDecodeError as exc:
        raise MCPBridgeError('MCP returned malformed JSON.') from exc
    if not isinstance(obj, dict):
        raise MCPBridgeError('MCP returned a nonobject result.')
    return obj


async def client_command(action: str, *, name: str | None = None,
                         arguments: dict[str, Any] | None = None,
                         db_path: str | Path = DEFAULT_DB_PATH,
                         store: str | Path = DEFAULT_STORE,
                         client_factory: Any = None) -> dict[str, Any]:
    """Connect over real stdio to a controlled local server subprocess."""
    db = _ensure_database(Path(db_path))
    if action not in {'list', 'call'}:
        raise MCPBridgeError('Unsupported client command.')
    if action == 'call':
        arguments = _args(name, arguments)
    _, Client, StdioServerParameters = _mcp_sdk()
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).resolve()), 'serve', '--db', str(db), '--store', str(Path(store))],
        env=os.environ.copy(),
    )
    connector = client_factory or Client
    async with connector(params) as client:
        tools_result = await client.list_tools()
        discovered = {tool.name: tool for tool in tools_result.tools}
        if action == 'list':
            return {'server': MCP_NAME,
                    'tools': [{'name': t.name, 'description': t.description,
                               'input_schema': t.input_schema} for t in tools_result.tools],
                    'read_only': True}
        if name not in discovered or name not in TOOL_NAMES:
            raise MCPBridgeError('Requested tool not advertised by EquipOps MCP server.')
        response = await client.call_tool(name, arguments)
        return {'server': MCP_NAME, 'tool': name, 'result': _clean_result(response), 'read_only': True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='EquipOps MCP v2 local read-only server/client')
    sub = parser.add_subparsers(dest='action', required=True)
    for cmd in ('serve', 'list', 'call'):
        subparser = sub.add_parser(cmd)
        subparser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH)
        subparser.add_argument('--store', type=Path, default=DEFAULT_STORE)
        if cmd == 'call':
            subparser.add_argument('tool', choices=sorted(TOOL_NAMES))
            subparser.add_argument('--args', default='{}')
    parsed = parser.parse_args(argv)
    try:
        if parsed.action == 'serve':
            server = build_server(db_path=parsed.db, store=parsed.store)
            server.run(transport='stdio')
            return 0
        result = asyncio.run(client_command(parsed.action,
                                             name=getattr(parsed, 'tool', None),
                                             arguments=parse_arguments(parsed.args) if parsed.action == 'call' else None,
                                             db_path=parsed.db, store=parsed.store))
    except (MCPBridgeError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
