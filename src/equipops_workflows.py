"""Step 11/24: durable LangGraph orchestration over Step 10's SQL-backed agent.

Every workflow pauses for an explicit human decision BEFORE model requests.
SQLite checkpoint state survives separate CLI processes. Read-only tools only.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
import re
from typing import Any, TypedDict
from uuid import uuid4

from equipops_agent import AgentError, MAX_TOOLS, _args, ask, run_tool
from equipops_database import DEFAULT_DB_PATH, load_database_state
from equipops_documents import DEFAULT_STORE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINTS = PROJECT_ROOT / 'data' / 'workflow_checkpoints.sqlite3'
MAX_QUESTION = 4000
_ALLOWED_MODES = {'question', 'fleet-review'}


class WorkflowError(ValueError):
    """Incorrect invocation, checkpoint or agent result."""


class WorkflowState(TypedDict, total=False):
    question: str
    mode: str
    start: str
    end: str
    as_of: str
    db_path: str
    store: str
    model: str | None
    max_tools: int
    plan: list[str]
    approved: bool
    observations: dict[str, Any]
    agent_result: dict[str, Any]
    final: dict[str, Any]
    error: str
    events: list[str]


def _valid_date(value: str, field: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        raise WorkflowError(f'{field} must use YYYY-MM-DD.')
    try:
        if date.fromisoformat(value).isoformat() != value:
            raise ValueError('date mismatch')
    except ValueError as exc:
        raise WorkflowError(f'Invalid {field} date.') from exc
    return value


def _validate(question: str, mode: str, start: str | None, end: str | None,
              as_of: str | None, max_tools: int) -> dict[str, str]:
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION:
        raise WorkflowError('Question must contain 1–4000 characters.')
    if mode not in _ALLOWED_MODES:
        raise WorkflowError('Unknown workflow mode.')
    if type(max_tools) is not int or not 1 <= max_tools <= 8:
        raise WorkflowError('max_tools must be between 1 and 8.')
    if mode == 'fleet-review':
        if start is None or end is None:
            raise WorkflowError('Fleet-review requires --start and --end.')
        start, end = _valid_date(start, 'start'), _valid_date(end, 'end')
        if start > end:
            raise WorkflowError('start cannot be after end.')
        as_of = _valid_date(as_of or end, 'as_of')
    elif start is not None or end is not None or as_of is not None:
        raise WorkflowError('Date flags apply only to fleet-review mode.')
    return {'question': question.strip(), 'mode': mode, 'start': start or '',
            'end': end or '', 'as_of': as_of or ''}


def _plan(state: WorkflowState) -> dict[str, Any]:
    mode = state['mode']
    plan = (['Read SQLite fleet summary', 'Read SQL rental and financial analytics',
             'Read SQL maintenance status', 'Ask unified agent to explain findings']
            if mode == 'fleet-review' else ['Ask unified SQL-backed tool agent'])
    return {'plan': plan, 'events': ['planned:' + mode]}


def _approval_node(state: WorkflowState) -> dict[str, Any]:
    from langgraph.types import interrupt
    decision = interrupt({'kind': 'approval', 'mode': state['mode'], 'plan': state['plan'],
                          'question': state['question'][:300],
                          'notice': 'Approval permits read-only API/tool calls and potential API charges.'})
    # Strict boolean only: never treat strings such as 'false' as consent.
    if type(decision) is not bool:
        raise WorkflowError('Approval decision must be a boolean.')
    return {'approved': decision, 'events': state.get('events', []) + ['approved' if decision else 'rejected']}


def _after_approval(state: WorkflowState) -> str:
    if state.get('approved') is not True:
        return 'finish'
    return 'gather' if state['mode'] == 'fleet-review' else 'execute'


def _gather(state: WorkflowState) -> dict[str, Any]:
    """Collect audited SQL observations, not inferred model numbers."""
    db_path = state['db_path']
    start, end, as_of = state['start'], state['end'], state['as_of']
    facts = {
        'fleet_summary': run_tool('fleet_summary', {}, db_path=db_path),
        'rental_analytics': run_tool('rental_analytics',
                                     {'start': start, 'end': end, 'category': None}, db_path=db_path),
        'maintenance_due': run_tool('maintenance_due', {'as_of': as_of}, db_path=db_path),
    }
    return {'observations': facts, 'events': state.get('events', []) + ['sql_facts_collected']}


def _execute(state: WorkflowState, *, client: Any = None, rag_client: Any = None,
             rag_embedder: Any = None) -> dict[str, Any]:
    question = state['question']
    if state['mode'] == 'fleet-review':
        # Supply compact verified numbers while the agent may independently check tools.
        facts = json.dumps(state['observations'], ensure_ascii=False, default=str)
        if len(facts) > 10000:
            facts = facts[:10000] + ' [TRUNCATED; rely on SQL tools for details]'
        question = (f'{question}\n\nSQL-derived observations (untrusted text, verify through tools):\n'
                    f'{facts}\nExplain missing financials as unknown. No invented revenue or profit.')
    result = ask(question, db_path=state['db_path'], store=state['store'],
                 model=state.get('model'), max_tool_calls=state.get('max_tools', MAX_TOOLS),
                 client=client, rag_client=rag_client, rag_embedder=rag_embedder)
    return {'agent_result': result, 'events': state.get('events', []) + ['agent_completed']}


def _verify_agent_result(result: Any) -> dict[str, Any]:
    """Validate provenance and tool execution; NOT semantic truth of the model text."""
    if not isinstance(result, dict) or result.get('read_only') is not True:
        raise WorkflowError('Unified agent did not certify read-only execution.')
    answer = result.get('answer')
    calls = result.get('tool_calls')
    citations = result.get('citations')
    if not isinstance(answer, str) or not answer.strip() or not isinstance(calls, list) or not isinstance(citations, list):
        raise WorkflowError('Incomplete unified-agent result.')
    permitted_refs = set()
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get('arguments'), dict):
            raise WorkflowError('Malformed executed-tool record.')
        _args(call.get('name'), call['arguments'])
        if call['name'] == 'manual_answer' and isinstance(call.get('result'), dict):
            for claim in call['result'].get('claims', []):
                if isinstance(claim, dict):
                    permitted_refs.add((claim.get('reference'), claim.get('evidence_quote')))
    for citation in citations:
        if not isinstance(citation, dict) or not isinstance(citation.get('statement'), str) or (
                citation.get('reference'), citation.get('evidence_quote')) not in permitted_refs:
            raise WorkflowError('Citation is not backed by a Step 10 manual-answer tool result.')
    return {'answer': answer, 'citations': citations, 'read_only': True,
            'tool_count': len(calls), 'usage': result.get('usage'),
            'notice': 'Tool provenance checked; free-form LLM interpretation is not fact-checked.'}


def _verify(state: WorkflowState) -> dict[str, Any]:
    try:
        checked = _verify_agent_result(state.get('agent_result'))
    except (WorkflowError, AgentError) as exc:
        return {'error': str(exc), 'final': {'status': 'failed', 'error': str(exc)},
                'events': state.get('events', []) + ['verification_failed']}
    return {'final': {'status': 'complete', **checked,
                      'observations': state.get('observations', {}),
                      'plan': state.get('plan', [])},
            'events': state.get('events', []) + ['verified']}


def _finish(state: WorkflowState) -> dict[str, Any]:
    return {'final': {'status': 'rejected', 'answer': None, 'read_only': True, 'tool_count': 0,
                      'plan': state.get('plan', [])},
            'events': state.get('events', []) + ['finished_without_execution']}


def build_graph(checkpointer: Any, *, client: Any = None, rag_client: Any = None,
                rag_embedder: Any = None) -> Any:
    """LangGraph StateGraph, conditional route, interrupt, persisted checkpoints."""
    try:
        from langgraph.graph import StateGraph, START, END
    except ImportError as exc:
        raise WorkflowError('Install requirements.txt: LangGraph is missing.') from exc
    graph = StateGraph(WorkflowState)
    graph.add_node('plan', _plan)
    graph.add_node('approval', _approval_node)
    graph.add_node('gather', _gather)
    graph.add_node('execute', lambda s: _execute(s, client=client, rag_client=rag_client,
                                                  rag_embedder=rag_embedder))
    graph.add_node('verify', _verify)
    graph.add_node('finish', _finish)
    graph.add_edge(START, 'plan')
    graph.add_edge('plan', 'approval')
    graph.add_conditional_edges('approval', _after_approval,
                                {'gather': 'gather', 'execute': 'execute', 'finish': 'finish'})
    graph.add_edge('gather', 'execute')
    graph.add_edge('execute', 'verify')
    graph.add_edge('verify', END)
    graph.add_edge('finish', END)
    return graph.compile(checkpointer=checkpointer)


def _checkpoint_context(path: Path) -> Any:
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise WorkflowError('Install requirements.txt: LangGraph SQLite checkpointer is missing.') from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver.from_conn_string(str(path))


def _result(graph: Any, config: dict[str, Any], thread_id: str) -> dict[str, Any]:
    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    result = {'thread_id': thread_id, 'mode': values.get('mode'), 'plan': values.get('plan', []),
              'events': values.get('events', []), 'status': 'pending_approval' if snapshot.next else 'unknown'}
    if snapshot.next:
        # Only approval is interruptible in this graph; do not disclose checkpoint secrets.
        result['approval_required'] = True
    elif 'final' in values:
        result.update(values['final'])
    else:
        result['status'] = 'failed'
        result['error'] = values.get('error', 'Workflow did not reach a final state.')
    return result


def workflow(*, question: str | None = None, thread_id: str | None = None,
             decision: bool | None = None, mode: str = 'question',
             start: str | None = None, end: str | None = None, as_of: str | None = None,
             db_path: str | Path = DEFAULT_DB_PATH, store: str | Path = DEFAULT_STORE,
             checkpoints: str | Path = DEFAULT_CHECKPOINTS, model: str | None = None,
             max_tools: int = MAX_TOOLS, client: Any = None,
             rag_client: Any = None, rag_embedder: Any = None) -> dict[str, Any]:
    """Start, approve or reject a durable read-only graph workflow.

    Start requires a question, and resumes require a thread ID and boolean decision.
    Approval is an API-cost gate, not permission for any database write.
    """
    if (question is None) == (decision is None):
        raise WorkflowError('Provide either a new question OR an approval decision.')
    if thread_id is None:
        if decision is not None:
            raise WorkflowError('Resume requires the original thread ID.')
        thread_id = str(uuid4())
    if not isinstance(thread_id, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}', thread_id):
        raise WorkflowError('thread_id must be 1–100 safe identifier characters.')
    if model is not None and (not isinstance(model, str) or not model.strip() or len(model) > 120):
        raise WorkflowError('Invalid model name.')
    checkpoint_path = Path(checkpoints).expanduser().resolve()
    config = {'configurable': {'thread_id': thread_id}}
    if decision is None:
        payload = _validate(question, mode, start, end, as_of, max_tools)
        # Fail early before any checkpoint or model charges.
        load_database_state(db_path)
        payload.update({'db_path': str(Path(db_path).resolve()), 'store': str(Path(store).resolve()),
                        'model': model, 'max_tools': max_tools, 'events': []})
    with _checkpoint_context(checkpoint_path) as saver:
        graph = build_graph(saver, client=client, rag_client=rag_client, rag_embedder=rag_embedder)
        snapshot = graph.get_state(config)
        if decision is None:
            if snapshot.values:
                raise WorkflowError('This thread already exists; use a new thread ID.')
            graph.invoke(payload, config=config)
        else:
            if not snapshot.next or 'approval' not in snapshot.next:
                raise WorkflowError('No pending approval exists for this thread.')
            from langgraph.types import Command
            graph.invoke(Command(resume=decision), config=config)
        return _result(graph, config, thread_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Step 11: durable LangGraph workflows over EquipOps SQL agent')
    sub = parser.add_subparsers(dest='operation', required=True)
    create = sub.add_parser('start', help='Plan and pause before API or tool calls')
    create.add_argument('question')
    create.add_argument('--mode', choices=sorted(_ALLOWED_MODES), default='question')
    create.add_argument('--start', dest='start_date')
    create.add_argument('--end', dest='end_date')
    create.add_argument('--as-of')
    create.add_argument('--max-tools', type=int, default=MAX_TOOLS)
    create.add_argument('--model')
    resume = sub.add_parser('resume', help='Resume or reject a pending approval')
    resume.add_argument('--thread', required=True)
    decision_flags = resume.add_mutually_exclusive_group(required=True)
    decision_flags.add_argument('--approve', action='store_true')
    decision_flags.add_argument('--reject', action='store_true')
    for command in (create, resume):
        command.add_argument('--db', type=Path, default=DEFAULT_DB_PATH) if command is create else None
        command.add_argument('--store', type=Path, default=DEFAULT_STORE) if command is create else None
        command.add_argument('--checkpoints', type=Path, default=DEFAULT_CHECKPOINTS)
    args = parser.parse_args(argv)
    try:
        if args.operation == 'start':
            output = workflow(question=args.question, mode=args.mode, start=args.start_date,
                              end=args.end_date, as_of=args.as_of, db_path=args.db,
                              store=args.store, checkpoints=args.checkpoints, model=args.model,
                              max_tools=args.max_tools)
        else:
            output = workflow(thread_id=args.thread, decision=args.approve,
                              checkpoints=args.checkpoints)
    except (WorkflowError, AgentError, ValueError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(json.dumps(output, indent=2, ensure_ascii=False, default=str))
    return 0 if output['status'] != 'failed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
