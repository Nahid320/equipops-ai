"""Step 14 regression tests: strict policies and SDK adapter without billable API calls."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equipops_agents_sdk as subject
from equipops_database import initialize


class FakeTool:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeAgent:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeModelSettings:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeRunConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class FakeToolExecutionConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


FAKE_SDK = SimpleNamespace(FunctionTool=FakeTool, Agent=FakeAgent, ModelSettings=FakeModelSettings,
                           RunConfig=FakeRunConfig, ToolExecutionConfig=FakeToolExecutionConfig)


class FakeRunner:
    def __init__(self, calls=None):
        self.calls = calls or []
        self.agent = None
        self.run_config = None

    async def run(self, agent, prompt, *, max_turns, run_config):
        self.agent = agent
        self.run_config = run_config
        for name, arguments in self.calls:
            tool = next(item for item in agent.tools if item.name == name)
            await tool.on_invoke_tool(None, json.dumps(arguments))
        return SimpleNamespace(final_output='Evidence-backed response.')


class AgentSDKTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / 'fleet.sqlite3'
        initialize(self.db)
        self.executed = []

        def dispatch(name, args, **kwargs):
            self.executed.append((name, args))
            return {'count': 2, 'source': 'sqlite'}

        self.dispatch = dispatch
        self.policy = subject.ToolPolicy(db_path=self.db, max_calls=2, dispatcher=dispatch)

    def test_request_rejects_empty(self):
        with self.assertRaises(subject.AgentsSDKError):
            subject.validate_request('')

    def test_request_rejects_overlong(self):
        with self.assertRaises(subject.AgentsSDKError):
            subject.validate_request('x' * (subject.MAX_TEXT + 1))

    def test_request_rejects_invalid_budget(self):
        for value in (0, 9, True, '3'):
            with self.subTest(value=value), self.assertRaises(subject.AgentsSDKError):
                subject.validate_request('Question', max_calls=value)

    def test_policy_rejects_unknown_tool(self):
        with self.assertRaises(subject.AgentsSDKError):
            self.policy.execute('create_reservation', {})
        self.assertEqual(self.executed, [])

    def test_policy_rejects_extra_arguments(self):
        with self.assertRaises(subject.AgentsSDKError):
            self.policy.execute('fleet_summary', {'sql': 'DROP TABLE assets'})
        self.assertFalse(self.executed)

    def test_policy_fleet_dispatch(self):
        value = json.loads(self.policy.execute('fleet_summary', {}))
        self.assertEqual(value['source'], 'sqlite')
        self.assertEqual(self.executed, [('fleet_summary', {})])
        self.assertEqual(len(self.policy.calls), 1)

    def test_policy_budget_exhaustion(self):
        self.policy.execute('fleet_summary', {})
        self.policy.execute('fleet_summary', {})
        with self.assertRaises(subject.AgentsSDKError):
            self.policy.execute('fleet_summary', {})
        self.assertEqual(len(self.executed), 2)

    def test_invalid_tool_does_not_consume_budget(self):
        with self.assertRaises(subject.AgentsSDKError):
            self.policy.execute('fleet_summary', {'bad': 1})
        self.assertEqual(len(self.policy.calls), 0)
        self.policy.execute('fleet_summary', {})

    def test_dispatch_errors_do_not_expose_secrets(self):
        def broken(*args, **kwargs):
            raise RuntimeError('private/customer/123')
        policy = subject.ToolPolicy(dispatcher=broken)
        with self.assertRaisesRegex(subject.AgentsSDKError, 'Business tool failed') as context:
            policy.execute('fleet_summary', {})
        self.assertNotIn('private/customer', str(context.exception))

    def test_unverified_manual_quote_abstains_without_crashing_agent(self):
        from equipops_rag import EvidenceValidationError
        def invalid_quote(*args, **kwargs):
            raise EvidenceValidationError('Evidence for S4 was not found in the cited passage; no answer returned.')
        policy = subject.ToolPolicy(db_path=self.db, dispatcher=invalid_quote)
        tool = next(t for t in subject.build_tools(policy, tool_type=FakeTool)
                    if t.name == 'manual_answer')
        schema = next(d['parameters'] for d in subject.TOOLS if d['name'] == 'manual_answer')
        # Construct a valid call from the shared JSON schema.
        arguments = {'question': 'Hydraulic hose inspection?', 'asset_id': None}
        output = json.loads(asyncio.run(tool.on_invoke_tool(None, json.dumps(arguments))))
        self.assertTrue(output['abstained'])
        self.assertEqual(output['claims'], [])
        self.assertEqual(output['sources'], [])
        self.assertEqual(output['error_code'], 'unverified_evidence_quote')
        self.assertEqual(policy.citations(), [])
        self.assertEqual(policy.calls[0]['name'], 'manual_answer')

    def test_malformed_quote_abstains_without_crashing_agent(self):
        from equipops_rag import EvidenceValidationError
        def invalid_claim(*args, **kwargs):
            raise EvidenceValidationError('Claim, citation, or evidence excerpt is invalid.')
        policy = subject.ToolPolicy(db_path=self.db, dispatcher=invalid_claim)
        tool = next(t for t in subject.build_tools(policy, tool_type=FakeTool)
                    if t.name == 'manual_answer')
        result = json.loads(asyncio.run(tool.on_invoke_tool(None, json.dumps(
            {'question': 'Hydraulic hose inspection?', 'asset_id': None}))))
        self.assertTrue(result['abstained'])
        self.assertEqual(result['claims'], [])
        self.assertEqual(policy.citations(), [])
        self.assertEqual(result['error_code'], 'unverified_evidence_quote')

    def test_all_evidence_schema_failures_classified(self):
        from equipops_rag import EvidenceValidationError, _check_claims
        sources = [{'id': 'S4', 'text': 'Inspect the hydraulic hoses carefully.', 'reference': 'manual p. 4'}]
        malformed = {'abstain': False, 'claims': [
            {'statement': 'Inspect', 'source_id': 'S4', 'evidence_quote': 'short'}]}
        with self.assertRaises(EvidenceValidationError):
            _check_claims(malformed, sources)
        fake_quote = {'abstain': False, 'claims': [
            {'statement': 'Inspect', 'source_id': 'S4', 'evidence_quote': 'This sentence is not present in the manual.'}]}
        with self.assertRaises(EvidenceValidationError):
            _check_claims(fake_quote, sources)

    def test_other_rag_errors_remain_explicit(self):
        from equipops_rag import RAGError
        def stale(*args, **kwargs):
            raise RAGError('Document index is stale. Run Step 4 index again.')
        policy = subject.ToolPolicy(db_path=self.db, dispatcher=stale)
        with self.assertRaisesRegex(subject.AgentsSDKError, 'RAGError'):
            policy.execute('manual_answer', {'question': 'Maintenance?', 'asset_id': None})
        self.assertFalse(policy.calls)

    def test_oversize_result_rejected(self):
        policy = subject.ToolPolicy(dispatcher=lambda *a, **k: {'text': 'x' * 18000})
        with self.assertRaises(subject.AgentsSDKError):
            policy.execute('fleet_summary', {})
        self.assertFalse(policy.calls)

    def test_nondictionary_result_rejected(self):
        policy = subject.ToolPolicy(dispatcher=lambda *a, **k: ['wrong'])
        with self.assertRaises(subject.AgentsSDKError):
            policy.execute('fleet_summary', {})

    def test_all_nine_tools_share_step10_schema(self):
        tools = subject.build_tools(self.policy, tool_type=FakeTool)
        self.assertEqual(len(tools), 9)
        self.assertEqual({x.name for x in tools}, {x['name'] for x in subject.TOOLS})
        self.assertTrue(all(x.strict_json_schema for x in tools))
        for tool, spec in zip(tools, subject.TOOLS):
            self.assertEqual(tool.params_json_schema, spec['parameters'])

    def test_function_tool_valid_call(self):
        tool = subject.build_tools(self.policy, tool_type=FakeTool)[0]
        result = asyncio.run(tool.on_invoke_tool(None, '{}'))
        self.assertEqual(json.loads(result)['count'], 2)

    def test_function_tool_rejects_malformed_json(self):
        tool = subject.build_tools(self.policy, tool_type=FakeTool)[0]
        with self.assertRaises(subject.AgentsSDKError):
            asyncio.run(tool.on_invoke_tool(None, '{bad json'))
        self.assertFalse(self.executed)

    def test_function_tool_rejects_bad_args(self):
        tool = subject.build_tools(self.policy, tool_type=FakeTool)[0]
        with self.assertRaises(subject.AgentsSDKError):
            asyncio.run(tool.on_invoke_tool(None, '[]'))

    def test_citations_copied_only_from_manual_tool(self):
        self.policy.calls.append({'name': 'manual_answer', 'arguments': {}, 'result': {'claims': [
            {'statement': 'Inspect before use', 'reference': 'manual.pdf p.12',
             'evidence_quote': 'Inspect before use'},
            {'statement': 'No quote', 'reference': 'manual.pdf p.13'},
        ]}})
        self.policy.calls.append({'name': 'fleet_summary', 'arguments': {}, 'result': {'claims': [
            {'statement': 'Fake', 'reference': 'fake', 'evidence_quote': 'fake'}]}})
        self.assertEqual(self.policy.citations(), [{'statement': 'Inspect before use',
            'reference': 'manual.pdf p.12', 'evidence_quote': 'Inspect before use'}])

    def test_result_rejects_empty_output(self):
        with self.assertRaises(subject.AgentsSDKError):
            subject.format_result(SimpleNamespace(final_output=''), self.policy, model='test')

    def test_result_has_separate_audit(self):
        self.policy.execute('fleet_summary', {})
        output = subject.format_result(SimpleNamespace(final_output='Response'), self.policy, model='model')
        self.assertEqual(output['tool_calls_used'], 1)
        self.assertTrue(output['read_only'])
        self.assertEqual(output['framework'], 'openai-agents')

    def test_async_sdk_runner_integration(self):
        runner = FakeRunner(calls=[('fleet_summary', {})])
        result = asyncio.run(subject.ask_async('Summarize fleet', db_path=self.db,
            sdk=FAKE_SDK, runner=runner, dispatcher=self.dispatch))
        self.assertEqual(result['tool_calls_used'], 1)
        self.assertEqual(len(runner.agent.tools), 9)
        self.assertFalse(runner.agent.model_settings.parallel_tool_calls)
        self.assertTrue(runner.run_config.tracing_disabled)
        self.assertEqual(runner.run_config.tool_execution.max_function_tool_concurrency, 1)

    def test_async_rejects_missing_database_before_runner(self):
        runner = FakeRunner()
        with self.assertRaises(Exception):
            asyncio.run(subject.ask_async('Query', db_path=Path(self.tmp.name)/'missing.db',
                sdk=FAKE_SDK, runner=runner))
        self.assertIsNone(runner.agent)

    def test_env_loader_reads_dotenv_before_key(self):
        with patch.object(subject, 'ROOT', Path(self.tmp.name)):
            (Path(self.tmp.name) / '.env').write_text('OPENAI_API_KEY=loaded_from_env\nOPENAI_MODEL=model-from-env\n')
            with patch.dict(os.environ, {}, clear=True):
                config = subject.configuration()
        self.assertEqual(config['api_key'], 'loaded_from_env')
        self.assertEqual(config['model'], 'model-from-env')

    @unittest.skipUnless(__import__('importlib').util.find_spec('agents'), 'OpenAI Agents SDK not installed')
    def test_real_functiontool_construction(self):
        tools = subject.build_tools(self.policy)
        self.assertEqual(len(tools), 9)
        self.assertEqual(tools[0].name, 'fleet_summary')


if __name__ == '__main__':
    unittest.main()
