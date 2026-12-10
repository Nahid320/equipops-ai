"""Step 13/24: OpenAI and Anthropic tool-using agents over ONE SQL service layer.

Both providers execute only equipops_agent's existing nine allowlisted, read-only tools.
Providers are selected explicitly; no automatic fallback can conceal billing/errors.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from equipops_agent import DEFAULT_MODEL as OPENAI_DEFAULT_MODEL
from equipops_agent import (
    INSTRUCTIONS,
    MAX_TEXT,
    MAX_TOOL_RESPONSE_CHARS,
    MAX_TOOLS,
    TOOLS,
    AgentError,
    _args,
    _require_text,
    run_tool,
)
from equipops_agent import ask as openai_agent_ask
from equipops_analytics import AnalyticsError
from equipops_core import EquipOpsError
from equipops_database import DEFAULT_DB_PATH, DatabaseError, load_database_state
from equipops_documents import DEFAULT_STORE
from equipops_maintenance import MaintenanceError
from equipops_rag import RAGError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLAUDE_MODEL = 'claude-sonnet-5'
SUPPORTED_PROVIDERS = ('openai', 'anthropic')
MAX_HISTORY_BYTES = 120_000


class ProviderError(AgentError):
    """Provider configuration, protocol, or execution error."""


def load_configuration() -> dict[str, str | None]:
    """Load root .env before reading ANY provider setting or creating a client."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ProviderError('python-dotenv missing; install requirements.txt.') from exc
    load_dotenv(ROOT / '.env', override=True)
    return {'openai_key': os.getenv('OPENAI_API_KEY'),
            'anthropic_key': os.getenv('ANTHROPIC_API_KEY'),
            'openai_model': os.getenv('OPENAI_MODEL'),
            'anthropic_model': os.getenv('ANTHROPIC_MODEL'),
            'default_provider': os.getenv('EQUIPOPS_PROVIDER', 'openai')}


def _client(provider: str, config: dict[str, str | None]) -> Any:
    if provider == 'openai':
        key = config['openai_key']
        if not key:
            raise ProviderError('OPENAI_API_KEY is missing from project-root .env.')
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderError('OpenAI SDK missing; install requirements.txt.') from exc
        return OpenAI(api_key=key, timeout=60, max_retries=2)
    if provider == 'anthropic':
        key = config['anthropic_key']
        if not key:
            raise ProviderError('ANTHROPIC_API_KEY is missing from project-root .env.')
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ProviderError('Anthropic SDK missing; install requirements.txt.') from exc
        return Anthropic(api_key=key, timeout=60, max_retries=2)
    raise ProviderError('Unsupported provider.')


def _tool_specs() -> list[dict[str, Any]]:
    """Convert the SAME strict Step 10 tool schemas into Anthropic's wire shape."""
    return [{'name': tool['name'], 'description': tool['description'],
             'input_schema': tool['parameters']} for tool in TOOLS]


def _block(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return dict(obj)
    if callable(getattr(obj, 'model_dump', None)):
        result = obj.model_dump(mode='json', exclude_none=True)
        if isinstance(result, dict):
            return result
    raise ProviderError('Model returned an unsupported content block.')


def _cite(executed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for item in executed:
        if item['name'] != 'manual_answer':
            continue
        for claim in item['result'].get('claims', []):
            citation = {k: claim[k] for k in ('statement', 'reference', 'evidence_quote') if k in claim}
            if set(citation) == {'statement', 'reference', 'evidence_quote'} and citation not in citations:
                citations.append(citation)
    return citations


def ask(question: str, *, provider: str | None = None, model: str | None = None,
        db_path: str | Path = DEFAULT_DB_PATH, store: str | Path = DEFAULT_STORE,
        client: Any = None, rag_client: Any = None, rag_embedder: Any = None,
        max_tool_calls: int = MAX_TOOLS) -> dict[str, Any]:
    """Execute an OpenAI or Claude agent against the identical read-only dispatcher.

    Injected client supports offline protocol tests; live SDK credentials come from .env.
    """
    _require_text(question, 'question', max_chars=MAX_TEXT)
    if type(max_tool_calls) is not int or not 1 <= max_tool_calls <= 8:
        raise ProviderError('max_tool_calls must be between 1 and 8.')
    if model is not None:
        model = _require_text(model, 'model', max_chars=120)
    # Loading .env is deterministic even with an injected test client.
    config = load_configuration()
    selected = provider if provider is not None else config['default_provider']
    if selected not in SUPPORTED_PROVIDERS:
        raise ProviderError('provider must be openai or anthropic.')
    chosen = model or config[f'{selected}_model'] or (OPENAI_DEFAULT_MODEL if selected == 'openai' else DEFAULT_CLAUDE_MODEL)
    chosen = _require_text(chosen, 'model', max_chars=120)
    load_database_state(db_path)  # Fail before billable model call.
    if client is None:
        client = _client(selected, config)
    if selected == 'openai':
        response = openai_agent_ask(question, db_path=db_path, store=store,
                                    client=client, model=chosen, rag_client=rag_client,
                                    rag_embedder=rag_embedder, max_tool_calls=max_tool_calls)
        result = dict(response)
        result['provider'] = 'openai'
        return result
    return _anthropic_ask(question.strip(), chosen, client=client, db_path=db_path,
                           store=store, rag_client=rag_client, rag_embedder=rag_embedder,
                           max_tool_calls=max_tool_calls)


def _anthropic_ask(question: str, model: str, *, client: Any,
                   db_path: str | Path, store: str | Path, rag_client: Any,
                   rag_embedder: Any, max_tool_calls: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{'role': 'user', 'content': question}]
    executed: list[dict[str, Any]] = []
    call_ids: set[str] = set()
    usage_input = usage_output = 0
    usage_present = True
    tools = _tool_specs()
    for turn in range(max_tool_calls + 1):
        if len(json.dumps(messages, ensure_ascii=False)) > MAX_HISTORY_BYTES:
            raise ProviderError('Model conversation exceeds safe size limit.')
        try:
            response = client.messages.create(
                model=model, max_tokens=2000, system=INSTRUCTIONS,
                messages=messages, tools=tools,
                tool_choice={'type': 'none' if len(executed) >= max_tool_calls else 'auto'},
            )
        except Exception as exc:
            raise ProviderError(f'Anthropic model request failed ({type(exc).__name__}).') from exc
        stop = getattr(response, 'stop_reason', None)
        if stop not in ('end_turn', 'tool_use'):
            raise ProviderError(f'Anthropic response did not finish safely: {stop}.')
        blocks = [_block(b) for b in getattr(response, 'content', [])]
        if not blocks:
            raise ProviderError('Anthropic returned empty content.')
        usage = getattr(response, 'usage', None)
        token_in = getattr(usage, 'input_tokens', None)
        token_out = getattr(usage, 'output_tokens', None)
        if type(token_in) is int and type(token_out) is int and token_in >= 0 and token_out >= 0:
            usage_input += token_in
            usage_output += token_out
        else:
            usage_present = False
        calls = [b for b in blocks if b.get('type') == 'tool_use']
        if len(calls) > 1:
            raise ProviderError('Parallel tool calls are not allowed.')
        if calls:
            if stop != 'tool_use':
                raise ProviderError('Tool invocation has inconsistent stop reason.')
            if len(executed) >= max_tool_calls:
                raise ProviderError('Agent exhausted its tool budget.')
            call = calls[0]
            call_id = call.get('id')
            if not isinstance(call_id, str) or not call_id or call_id in call_ids:
                raise ProviderError('Missing or repeated tool-use ID.')
            call_ids.add(call_id)
            name = call.get('name')
            try:
                arguments = _args(name, call.get('input'))
            except AgentError as exc:
                raise ProviderError(str(exc)) from exc
            try:
                value = run_tool(name, arguments, db_path=db_path, store=store,
                                 rag_client=rag_client, rag_embedder=rag_embedder)
            except AgentError as exc:
                value = {'error': str(exc), 'tool_failed': True}
            except (DatabaseError, AnalyticsError, MaintenanceError, RAGError, EquipOpsError) as exc:
                value = {'error': f'Tool failed ({type(exc).__name__}).', 'tool_failed': True}
            serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
            if len(serialized) > MAX_TOOL_RESPONSE_CHARS:
                value = {'error': 'Tool result is too large; narrow query.', 'tool_failed': True}
                serialized = json.dumps(value)
            executed.append({'name': name, 'arguments': arguments, 'result': value})
            messages.append({'role': 'assistant', 'content': blocks})
            messages.append({'role': 'user', 'content': [{'type': 'tool_result',
                             'tool_use_id': call_id, 'content': serialized}]})
            continue
        if stop != 'end_turn':
            raise ProviderError('Unexpected tool-use response without a tool call.')
        text_blocks = [b.get('text') for b in blocks if b.get('type') == 'text']
        if not text_blocks or not all(isinstance(t, str) for t in text_blocks):
            raise ProviderError('Model did not return a text answer.')
        answer = '\n'.join(t for t in text_blocks if t.strip()).strip()
        if not answer or len(answer) > 20000:
            raise ProviderError('Model returned no usable answer.')
        return {'answer': answer, 'provider': 'anthropic', 'model': model,
                'database': str(db_path), 'document_store': str(store), 'read_only': True,
                'tool_calls': executed, 'citations': _cite(executed),
                'model_requests': turn + 1,
                'usage': {'input_tokens': usage_input, 'output_tokens': usage_output} if usage_present else None}
    raise ProviderError('Model request budget exhausted.')


def compare(question: str, *, db_path: str | Path = DEFAULT_DB_PATH,
            store: str | Path = DEFAULT_STORE, model_openai: str | None = None,
            model_anthropic: str | None = None, clients: dict[str, Any] | None = None,
            max_tool_calls: int = MAX_TOOLS) -> dict[str, Any]:
    """Run each provider separately. Never silently fail over or assume equal quality."""
    results = {}
    for provider in SUPPORTED_PROVIDERS:
        try:
            result = ask(question, provider=provider,
                         model=model_openai if provider == 'openai' else model_anthropic,
                         db_path=db_path, store=store,
                         client=clients.get(provider) if clients else None,
                         max_tool_calls=max_tool_calls)
            results[provider] = result
        except (AgentError, ProviderError) as exc:
            results[provider] = {'provider': provider, 'error': str(exc)}
    return {'question': question, 'results': results,
            'usage_comparison': {name: entry.get('usage') for name, entry in results.items()},
            'note': 'Token counts differ between providers and do not measure quality or cost equivalently.'}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Step 13/24 SQL-backed OpenAI/Claude agent')
    parser.add_argument('question')
    parser.add_argument('--provider', choices=['openai', 'anthropic', 'compare'], default=None)
    parser.add_argument('--model', default=None)
    parser.add_argument('--db', type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument('--store', type=Path, default=DEFAULT_STORE)
    parser.add_argument('--max-tools', type=int, default=MAX_TOOLS)
    args = parser.parse_args(argv)
    try:
        if args.provider == 'compare':
            if args.model:
                raise ProviderError('--model is not supported in compare mode; set provider models in .env.')
            result = compare(args.question, db_path=args.db, store=args.store, max_tool_calls=args.max_tools)
        else:
            result = ask(args.question, provider=args.provider, model=args.model,
                         db_path=args.db, store=args.store, max_tool_calls=args.max_tools)
    except (AgentError, ProviderError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
