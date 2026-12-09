"""EquipOps AI Step 9: reproducible, labeled offline/optional-live evaluation.

Uses actual Step 3 catalog, Step 4 retrieval, Step 5 grounded-answer service,
and Step 6/7 SQL analytics. No unlabeled fixture counts as a quality result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

from equipops_documents import DEFAULT_STORE, ingest_file
from equipops_search import search_documents, sync_index
from equipops_rag import answer_question
from equipops_database import integrity as database_integrity, DEFAULT_DB_PATH
from equipops_analytics import report as rental_report

SCHEMA_VERSION = 1
MAX_CASES = 1000
MAX_LINE = 30000


class EvaluationError(ValueError):
    """Invalid benchmark, inconsistent results, or failed evaluation setup."""


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 2000:
        raise EvaluationError(f"{name} must be a nonempty string (up to 2000 characters).")
    return value.strip()


def load_cases(file: str | Path) -> tuple[list[dict[str, Any]], str]:
    """Load strictly labeled JSONL; reject duplicate IDs and ambiguous ground truth."""
    path = Path(file)
    try:
        raw = path.read_bytes()
        text = raw.decode('utf-8-sig')
    except (OSError, UnicodeError) as exc:
        raise EvaluationError(f"Could not read benchmark: {exc}") from exc
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if len(line) > MAX_LINE:
            raise EvaluationError(f"Line {lineno} exceeds the maximum size.")
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"Invalid JSON on line {lineno}.") from exc
        if not isinstance(case, dict) or case.get('type') not in {'retrieval', 'rag', 'business'}:
            raise EvaluationError(f"Line {lineno}: type must be retrieval, rag, or business.")
        kind = case['type']
        allowed = {'id', 'type', 'question', 'expected_references', 'expected_abstain',
                   'asset_id', 'start', 'end', 'expected_metrics', 'min_claims'}
        if set(case) - allowed:
            raise EvaluationError(f"Line {lineno}: unsupported fields: {sorted(set(case)-allowed)}")
        key = _string(case.get('id'), 'id')
        if key in seen:
            raise EvaluationError(f"Duplicate benchmark ID: {key}")
        seen.add(key)
        if kind in {'retrieval', 'rag'}:
            _string(case.get('question'), 'question')
            if 'asset_id' in case and case['asset_id'] is not None:
                _string(case['asset_id'], 'asset_id')
        refs = case.get('expected_references')
        if kind == 'retrieval':
            if not isinstance(refs, list) or not refs or len(refs) != len(set(map(str, refs))) or any(not isinstance(r, str) or not r.strip() for r in refs):
                raise EvaluationError(f"Case {key}: expected_references must contain unique source references.")
        if kind == 'rag':
            if type(case.get('expected_abstain')) is not bool:
                raise EvaluationError(f"Case {key}: expected_abstain must be true or false.")
            if refs is not None and (not isinstance(refs, list) or any(not isinstance(r, str) or not r for r in refs)):
                raise EvaluationError(f"Case {key}: expected_references is invalid.")
            minimum = case.get('min_claims', 1)
            if type(minimum) is not int or not 0 <= minimum <= 8:
                raise EvaluationError(f"Case {key}: min_claims must be 0..8.")
        if kind == 'business':
            _string(case.get('start'), 'start')
            _string(case.get('end'), 'end')
            metrics = case.get('expected_metrics')
            if not isinstance(metrics, dict) or not metrics or any(not isinstance(k, str) or not k or not isinstance(v, (int, float, str, bool, type(None))) or isinstance(v, float) and not math.isfinite(v) for k, v in metrics.items()):
                raise EvaluationError(f"Case {key}: expected_metrics must be a nonempty mapping of scalar values.")
        cases.append(case)
        if len(cases) > MAX_CASES:
            raise EvaluationError(f"Benchmark exceeds {MAX_CASES} cases.")
    if not cases:
        raise EvaluationError('Benchmark contains no labeled cases.')
    return cases, hashlib.sha256(raw).hexdigest()


def retrieval_metrics(hits: list[dict[str, Any]], relevant: list[str], k: int) -> dict[str, float]:
    """Compute document passage retrieval hit rate, recall, reciprocal rank and nDCG."""
    if type(k) is not int or k < 1:
        raise EvaluationError('k must be a positive integer.')
    labels = set(relevant)
    if not labels:
        raise EvaluationError('Retrieval requires at least one relevant reference.')
    ranks: list[int] = []
    seen: set[str] = set()
    for pos, hit in enumerate(hits[:k], 1):
        ref = hit.get('reference')
        if not isinstance(ref, str):
            raise EvaluationError('Search result is missing source reference.')
        if ref in labels and ref not in seen:
            ranks.append(pos)
            seen.add(ref)
    dcg = sum(1 / math.log2(pos + 1) for pos in ranks)
    ideal = sum(1 / math.log2(pos + 1) for pos in range(1, min(len(labels), k) + 1))
    return {'hit_at_k': float(bool(ranks)), 'recall_at_k': len(seen) / len(labels),
            'mrr_at_k': 1.0 / min(ranks) if ranks else 0.0,
            'ndcg_at_k': dcg / ideal if ideal else 0.0}


def _metric(report: dict[str, Any], dotted: str) -> Any:
    value: Any = report
    for key in dotted.split('.'):
        if not isinstance(value, dict) or key not in value:
            raise EvaluationError(f"Unknown business report metric: {dotted}")
        value = value[key]
    if isinstance(value, (dict, list)):
        raise EvaluationError(f"Metric must be scalar: {dotted}")
    return value


def evaluate_cases(cases: list[dict[str, Any]], *, store: str | Path = DEFAULT_STORE,
                   index_path: str | Path | None = None, database: str | Path = DEFAULT_DB_PATH,
                   mode: str = 'lexical', k: int = 5, run_rag: bool = False,
                   retrieval: Callable[..., list[dict[str, Any]]] = search_documents,
                   rag: Callable[..., dict[str, Any]] = answer_question,
                   business: Callable[..., dict[str, Any]] = rental_report,
                   embedder: Any = None, client: Any = None) -> dict[str, Any]:
    """Evaluate all labeled cases. A failed case is evidence, not a silent skip."""
    if mode not in {'lexical', 'semantic', 'hybrid'}:
        raise EvaluationError('Mode must be lexical, semantic, or hybrid.')
    if type(k) is not int or not 1 <= k <= 8:
        raise EvaluationError('k must be between 1 and 8 (RAG context limit).')
    if any(c['type'] == 'rag' for c in cases) and not run_rag:
        raise EvaluationError('RAG cases require explicit --run-rag (may incur API charges).')
    output: list[dict[str, Any]] = []
    for case in cases:
        kind, key = case['type'], case['id']
        try:
            if kind == 'retrieval':
                hits = retrieval(case['question'], store=store, index_path=index_path,
                                 mode=mode, asset_id=case.get('asset_id'), limit=k, embedder=embedder)
                metrics = retrieval_metrics(hits, case['expected_references'], k)
                value = {'id': key, 'type': kind, 'passed': metrics['hit_at_k'] == 1.,
                         'metrics': metrics, 'returned_references': [h['reference'] for h in hits]}
            elif kind == 'rag':
                result = rag(case['question'], store=store, index_path=index_path,
                             asset_id=case.get('asset_id'), mode=mode, limit=k,
                             client=client, embedder=embedder)
                claims = result.get('claims', [])
                if not isinstance(claims, list):
                    raise EvaluationError('RAG result claims must be a list.')
                refs = set(case.get('expected_references') or [])
                cited = [claim.get('reference') for claim in claims if isinstance(claim, dict)]
                sources = result.get('sources', [])
                valid_pairs = {(s['id'], s['reference']) for s in sources}
                citations_valid = all(isinstance(claim, dict)
                                      and (claim.get('source_id'), claim.get('reference')) in valid_pairs
                                      for claim in claims)
                passed = (type(result.get('abstained')) is bool
                          and result['abstained'] == case['expected_abstain']
                          and citations_valid
                          and (result['abstained'] or len(claims) >= case.get('min_claims', 1))
                          and (not refs or bool(refs.intersection(cited))))
                value = {'id': key, 'type': kind, 'passed': bool(passed),
                         'abstained': result.get('abstained'), 'claim_count': len(claims),
                         'citation_references': cited, 'citation_integrity': citations_valid,
                         'model_called': result.get('model_called', False), 'usage': result.get('usage')}
            else:
                report = business(case['start'], case['end'], path=database)
                actual = {name: _metric(report, name) for name in case['expected_metrics']}
                failures = {name: {'expected': expected, 'actual': actual[name]}
                            for name, expected in case['expected_metrics'].items()
                            if actual[name] != expected}
                value = {'id': key, 'type': kind, 'passed': not failures,
                         'observed_metrics': actual, 'mismatches': failures}
        except Exception as exc:
            # Keep case-level error visible in the report. Do not turn an infrastructure
            # failure into a successful abstention or a zero-quality observation.
            value = {'id': key, 'type': kind, 'passed': False,
                     'error': f'{type(exc).__name__}: {exc}'}
        output.append(value)
    # Failed retrieval calls count as zero, not omitted from aggregate quality.
    retrieval_cases = [c for c in output if c["type"] == "retrieval"]
    scores = {metric: round(sum(c.get("metrics", {}).get(metric, 0.) for c in retrieval_cases)
                            / len(retrieval_cases), 6)
              for metric in ("hit_at_k", "recall_at_k", "mrr_at_k", "ndcg_at_k")} if retrieval_cases else None
    return {'schema_version': SCHEMA_VERSION, 'settings': {'mode': mode, 'k': k, 'run_rag': run_rag},
            'total': len(output), 'passed': sum(x['passed'] for x in output),
            'failed': sum(not x['passed'] for x in output),
            'retrieval_means': scores,
            'cases': output}


def compare_reports(current: dict[str, Any], baseline: dict[str, Any], *,
                    max_pass_rate_drop: float = 0.0, max_mrr_drop: float = 0.0) -> dict[str, Any]:
    """Regression gates on comparable benchmark runs; never compare unrelated datasets."""
    if (not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (max_pass_rate_drop, max_mrr_drop))
            or not (0 <= max_pass_rate_drop <= 1 and 0 <= max_mrr_drop <= 1)):
        raise EvaluationError('Regression tolerances must be in [0, 1].')
    keys = ('benchmark_sha256', 'total', 'settings')
    if any(current.get(key) != baseline.get(key) for key in keys):
        raise EvaluationError('Baseline and current benchmark, case count or settings differ.')
    if not isinstance(current.get('total'), int) or current['total'] <= 0 or not isinstance(baseline.get('total'), int) or baseline['total'] <= 0:
        raise EvaluationError('Reports need a positive benchmark case count.')
    current_rate = current['passed'] / current['total']
    baseline_rate = baseline['passed'] / baseline['total']
    current_mrr = (current.get('retrieval_means') or {}).get('mrr_at_k')
    baseline_mrr = (baseline.get('retrieval_means') or {}).get('mrr_at_k')
    drop = max(0., baseline_rate - current_rate)
    mrr_drop = max(0., baseline_mrr - current_mrr) if current_mrr is not None and baseline_mrr is not None else 0.
    return {'passed': drop <= max_pass_rate_drop and mrr_drop <= max_mrr_drop,
            'pass_rate_drop': round(drop, 6), 'mrr_drop': round(mrr_drop, 6)}


def save_report(path: str | Path, data: dict[str, Any]) -> None:
    """Write a complete report atomically, avoiding partially written baselines."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.tmp')
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def build_demo(folder: str | Path) -> dict[str, str]:
    """Generate a SELF-CONTAINED synthetic, labeled offline retrieval benchmark."""
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=True)
    source = dest / 'demo_excavator_manual.txt'
    source.write_text('TRAINING-ONLY SYNTHETIC MANUAL. NOT EQUIPMENT SAFETY GUIDANCE.\n'
                      'Hydraulic inspection: record the visual condition of the hose assembly and report defects to a qualified technician.\n'
                      'Maintenance log: record the hour meter at each scheduled service.\n', encoding='utf-8')
    store = dest / 'documents'
    doc = ingest_file(source, store=store)
    sync_index(store=store)  # lexical, no credentials and no network
    # Use the true indexed reference from Step 4, not a guessed page/line.
    hits = search_documents('Hydraulic inspection hose assembly', store=store, mode='lexical', limit=3)
    if not hits:
        raise EvaluationError('Synthetic demo index did not return the test passage.')
    fixture = dest / 'benchmark.jsonl'
    fixture.write_text(json.dumps({'id': 'synthetic-hydraulic-reference', 'type': 'retrieval',
                                   'question': 'Hydraulic inspection hose assembly',
                                   'expected_references': [hits[0]['reference']]}) + '\n', encoding='utf-8')
    return {'manual': str(source), 'store': str(store), 'benchmark': str(fixture),
            'document_id': doc['document']['id']}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='EquipOps AI labeled regression evaluation (Step 9)')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='Create synthetic manual and real Step 3/4 offline benchmark')
    demo.add_argument('--out', type=Path, default=Path('data/evaluation_demo'))
    run = sub.add_parser('run', help='Evaluate labeled benchmark JSONL')
    run.add_argument('benchmark', type=Path)
    run.add_argument('--store', type=Path, default=DEFAULT_STORE)
    run.add_argument('--index', type=Path, default=None)
    run.add_argument('--db', type=Path, default=DEFAULT_DB_PATH)
    run.add_argument('--mode', choices=('lexical', 'semantic', 'hybrid'), default='lexical')
    run.add_argument('--k', type=int, default=5)
    run.add_argument('--run-rag', action='store_true', help='Explicit opt-in to paid model calls')
    run.add_argument('--out', type=Path, default=Path('data/evaluation/report.json'))
    run.add_argument('--baseline', type=Path, default=None)
    run.add_argument('--max-pass-rate-drop', type=float, default=0.)
    run.add_argument('--max-mrr-drop', type=float, default=0.)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'demo':
            print(json.dumps(build_demo(args.out), indent=2))
            return 0
        cases, digest = load_cases(args.benchmark)
        result = evaluate_cases(cases, store=args.store, index_path=args.index,
                                database=args.db, mode=args.mode, k=args.k,
                                run_rag=args.run_rag)
        result['benchmark_sha256'] = digest
        if args.baseline is not None:
            baseline = json.loads(args.baseline.read_text(encoding='utf-8'))
            result['regression'] = compare_reports(result, baseline,
                max_pass_rate_drop=args.max_pass_rate_drop, max_mrr_drop=args.max_mrr_drop)
        save_report(args.out, result)
        print(json.dumps({'report': str(args.out), 'total': result['total'],
                          'passed': result['passed'], 'failed': result['failed'],
                          'retrieval_means': result['retrieval_means'],
                          'regression': result.get('regression')}, indent=2))
        return 0 if result['failed'] == 0 and result.get('regression', {}).get('passed', True) else 1
    except (EvaluationError, ValueError, OSError, KeyError) as exc:
        print(f'Evaluation error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
