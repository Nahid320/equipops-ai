"""Step 14/24: OpenAI Agents SDK adapter for the existing read-only SQL tool layer.

No duplicated SQL/RAG logic. Tools reuse equipops_agent validation and dispatcher.
The SDK is imported lazily, so unit tests can exercise local policy without API calls.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Callable

from equipops_agent import (
    AgentError, DEFAULT_MODEL, INSTRUCTIONS, MAX_TEXT, MAX_TOOL_RESPONSE_CHARS,
    TOOLS, _args, _require_text, run_tool,
)
from equipops_database import DEFAULT_DB_PATH, load_database_state
from equipops_documents import DEFAULT_STORE
from equipops_rag import EvidenceValidationError, RAGError

ROOT = Path(__file__).resolve().parents[1]
MAX_CALLS = 6


class AgentsSDKError(ValueError):
    """A policy violation, invalid run configuration, or SDK error."""


def configuration() -> dict[str, str]:
    """Load the project-root .env before reading secrets or SDK setup."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise AgentsSDKError('python-dotenv is required; install requirements.txt.') from exc
    load_dotenv(ROOT / '.env', override=False)
    key = os.getenv('OPENAI_API_KEY', '').strip()
    if not key:
        raise AgentsSDKError('OPENAI_API_KEY missing from project-root .env.')
    return {'api_key': key, 'model': os.getenv('OPENAI_MODEL', DEFAULT_MODEL).strip() or DEFAULT_MODEL}


def validate_request(question: str, *, max_calls: int = MAX_CALLS, model: str | None = None) -> str:
    try:
        answer = _require_text(question, 'question', max_chars=MAX_TEXT)
        if model is not None:
            _require_text(model, 'model', max_chars=120)
    except AgentError as exc:
        raise AgentsSDKError(str(exc)) from exc
    if type(max_calls) is not int or not 1 <= max_calls <= 8:
        raise AgentsSDKError('max_calls must be an integer between 1 and 8.')
    return answer


class ToolPolicy:
    """Per-run tool budget and evidence ledger, independent of model instructions."""

    def __init__(self, *, db_path: str | Path = DEFAULT_DB_PATH,
                 store: str | Path = DEFAULT_STORE, max_calls: int = MAX_CALLS,
                 dispatcher: Callable[..., dict[str, Any]] = run_tool) -> None:
        if type(max_calls) is not int or not 1 <= max_calls <= 8:
            raise AgentsSDKError('max_calls must be an integer between 1 and 8.')
        self.db_path = Path(db_path)
        self.store = Path(store)
        self.max_calls = max_calls
        self.dispatcher = dispatcher
        self.calls: list[dict[str, Any]] = []

    def execute(self, name: str, payload: Any) -> str:
        """Apply strict shared schema, budget, size limit, then invoke existing service."""
        if len(self.calls) >= self.max_calls:
            raise AgentsSDKError('Tool execution budget exhausted; no more tools executed.')
        try:
            args = _args(name, payload)
        except AgentError as exc:
            raise AgentsSDKError(str(exc)) from exc
        try:
            outcome = self.dispatcher(name, args, db_path=self.db_path, store=self.store)
        except EvidenceValidationError:
            # Invalid/missing/incorrectly attributed model evidence is a safe
            # refusal. Never accept or paraphrase the rejected model output.
            if name != 'manual_answer':
                raise AgentsSDKError('Evidence validation failed in an unexpected tool.')
            outcome = {
                'answer': 'Insufficient verified evidence in indexed manuals.',
                'abstained': True,
                'claims': [],
                'sources': [],
                'usage': None,
                'error_code': 'unverified_evidence_quote',
                'instruction': 'Do not answer this manual question from memory or invent citations.',
            }
        except RAGError as exc:
            # Configuration, index, and provider failures must NOT be hidden.
            raise AgentsSDKError('Business tool failed (RAGError).') from exc
        except Exception as exc:
            # Never leak SQL internals, paths, or customer details into the model.
            raise AgentsSDKError(f'Business tool failed ({type(exc).__name__}).') from exc
        if not isinstance(outcome, dict):
            raise AgentsSDKError('Business tool returned non-dictionary data.')
        serialized = json.dumps(outcome, ensure_ascii=False, sort_keys=True, default=str)
        if len(serialized) > MAX_TOOL_RESPONSE_CHARS:
            raise AgentsSDKError('Tool result is too large; narrow the query.')
        self.calls.append({'name': name, 'arguments': args, 'result': outcome})
        return serialized

    def citations(self) -> list[dict[str, str]]:
        """Copy provenance ONLY from existing RAG tool evidence, never model prose."""
        citations: list[dict[str, str]] = []
        for event in self.calls:
            if event['name'] != 'manual_answer':
                continue
            for claim in event['result'].get('claims', []):
                if not isinstance(claim, dict):
                    continue
                keys = ('statement', 'reference', 'evidence_quote')
                if all(isinstance(claim.get(key), str) and claim[key] for key in keys):
                    citation = {key: claim[key] for key in keys}
                    if citation not in citations:
                        citations.append(citation)
        return citations


def build_tools(policy: ToolPolicy, *, tool_type: Any = None) -> list[Any]:
    """Build nine Agents SDK FunctionTools from Step 10 JSON schemas.

    tool_type is injectable for offline integration tests; normal execution uses
    the official agents.FunctionTool. The same closure captures the run policy.
    """
    if tool_type is None:
        try:
            from agents import FunctionTool
        except ImportError as exc:
            raise AgentsSDKError('openai-agents missing; install requirements.txt.') from exc
        tool_type = FunctionTool

    tools = []
    for definition in TOOLS:
        name = definition['name']

        async def invoke(_ctx: Any, params: str, *, _name: str = name) -> str:
            try:
                body = json.loads(params)
            except (TypeError, ValueError) as exc:
                raise AgentsSDKError('Malformed JSON tool arguments.') from exc
            return policy.execute(_name, body)

        tools.append(tool_type(name=name, description=definition['description'],
                               params_json_schema=definition['parameters'],
                               on_invoke_tool=invoke, strict_json_schema=True))
    return tools


def format_result(result: Any, policy: ToolPolicy, *, model: str) -> dict[str, Any]:
    """Expose the audit ledger independently of any generated final text."""
    answer = getattr(result, 'final_output', None)
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 20_000:
        raise AgentsSDKError('SDK returned no usable text answer.')
    return {'provider': 'openai', 'framework': 'openai-agents', 'model': model,
            'answer': answer.strip(), 'read_only': True,
            'tool_calls': list(policy.calls), 'citations': policy.citations(),
            'tool_calls_used': len(policy.calls)}


async def ask_async(question: str, *, db_path: str | Path = DEFAULT_DB_PATH,
                    store: str | Path = DEFAULT_STORE, model: str | None = None,
                    max_calls: int = MAX_CALLS, runner: Any = None,
                    sdk: Any = None, dispatcher: Callable[..., dict[str, Any]] = run_tool) -> dict[str, Any]:
    """Run a read-only Agents SDK agent against the real EquipOps SQL repository.

    SDK/runner injection permits no-network integration tests. Production code
    uses the official SDK + async OpenAI client with key sourced from .env.
    """
    prompt = validate_request(question, model=model, max_calls=max_calls)
    load_database_state(db_path)  # Validate data before any billable model call.
    if sdk is None:
        try:
            import agents as sdk
        except ImportError as exc:
            raise AgentsSDKError('openai-agents missing; install requirements.txt.') from exc
    config = configuration() if runner is None else {'api_key': '', 'model': DEFAULT_MODEL}
    chosen = model or config['model']
    policy = ToolPolicy(db_path=db_path, store=store, max_calls=max_calls, dispatcher=dispatcher)
    tools = build_tools(policy, tool_type=sdk.FunctionTool)
    agent = sdk.Agent(name='EquipOps SQL Operations', instructions=INSTRUCTIONS + '\nTools are read-only. Do not claim transactions occurred.',
                      model=chosen, tools=tools,
                      model_settings=sdk.ModelSettings(parallel_tool_calls=False))
    # One active function call at a time. Trace contents may include private fleet
    # data; disable tracing until dedicated observability/security milestones.
    run_config = sdk.RunConfig(tracing_disabled=True,
                               tool_execution=sdk.ToolExecutionConfig(max_function_tool_concurrency=1))
    if runner is not None:
        result = await runner.run(agent, prompt, max_turns=max_calls + 2, run_config=run_config)
    else:
        from openai import AsyncOpenAI
        from agents.models.openai_provider import OpenAIProvider
        async with AsyncOpenAI(api_key=config['api_key'], timeout=60, max_retries=2) as client:
            run_config.model_provider = OpenAIProvider(openai_client=client)
            result = await sdk.Runner.run(agent, prompt, max_turns=max_calls + 2,
                                          run_config=run_config)
    return format_result(result, policy, model=chosen)


def ask(question: str, **kwargs: Any) -> dict[str, Any]:
    """CLI-friendly synchronous entry point; use ask_async from async applications."""
    return asyncio.run(ask_async(question, **kwargs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Step 14: OpenAI Agents SDK, SQL-backed EquipOps assistant')
    parser.add_argument('question', help='Equipment, rental, maintenance, or manual question')
    parser.add_argument('--db', default=str(DEFAULT_DB_PATH))
    parser.add_argument('--store', default=str(DEFAULT_STORE))
    parser.add_argument('--model')
    parser.add_argument('--max-calls', type=int, default=MAX_CALLS)
    args = parser.parse_args(argv)
    try:
        response = ask(args.question, db_path=args.db, store=args.store,
                       model=args.model, max_calls=args.max_calls)
    except (AgentsSDKError, AgentError, ValueError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(json.dumps(response, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
