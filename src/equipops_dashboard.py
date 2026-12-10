"""Step 18: local Streamlit application over existing EquipOps services.

UI is intentionally local-only until authentication and API security in Steps 19-20.
No model call occurs on page load; all model/media operations need explicit action.
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from equipops_database import DEFAULT_DB_PATH, load_database_state, summarize
from equipops_analytics import report as rental_report
from equipops_maintenance import due_report, orders as maintenance_orders
from equipops_documents import DEFAULT_STORE, document_stats, ingest_file, list_documents
from equipops_search import index_status, search_documents, sync_index
from equipops_multimodal import (ask as session_ask, attach_audio, attach_image,
                                  history as session_history, memory as set_memory,
                                  start as start_session)

APP_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = APP_ROOT / 'data' / 'ui_uploads'
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_UPLOADS = frozenset({'.pdf', '.docx', '.txt', '.jpg', '.jpeg', '.png', '.webp',
                             '.wav', '.mp3', '.m4a', '.mp4', '.webm', '.ogg', '.flac'})
PAGE_NAMES = ('Overview', 'Rentals', 'Maintenance', 'Documents', 'AI Workspace')


class DashboardError(ValueError):
    """Invalid UI request or unavailable local project data."""


def period(start: date, end: date) -> tuple[str, str]:
    if not isinstance(start, date) or not isinstance(end, date):
        raise DashboardError('Dates are required.')
    if end < start:
        raise DashboardError('End date must not precede start date.')
    if (end - start).days > 3660:
        raise DashboardError('Period must be at most ten years.')
    return start.isoformat(), end.isoformat()


def fleet(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Read actual SQL state; never silently create demo equipment."""
    state = load_database_state(db_path)
    return {'summary': summarize(db_path),
            'assets': sorted(state['assets'].values(), key=lambda x: x['id']),
            'bookings': sorted(state['bookings'].values(), key=lambda x: x['id'])}


def rental(start: date, end: date, *, db_path: str | Path = DEFAULT_DB_PATH,
           category: str | None = None) -> dict[str, Any]:
    first, last = period(start, end)
    return rental_report(first, last, path=db_path, category=category)


def maintenance(*, db_path: str | Path = DEFAULT_DB_PATH,
                as_of: date | None = None) -> dict[str, Any]:
    today = as_of or date.today()
    return {'due': due_report(as_of=today.isoformat(), path=db_path),
            'orders': maintenance_orders(path=db_path)}


def normalize_name(filename: str) -> str:
    """Use only validated suffix; uploaded client filenames never become filesystem paths."""
    if not isinstance(filename, str) or len(filename) > 255 or not filename.strip():
        raise DashboardError('Invalid uploaded filename.')
    if '\x00' in filename or '/' in filename or '\\' in filename or filename in {'.', '..'}:
        raise DashboardError('Uploaded filenames cannot contain paths.')
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOADS:
        raise DashboardError('Unsupported upload format.')
    return suffix


def upload_bytes(filename: str, payload: bytes) -> tuple[str, bytes]:
    suffix = normalize_name(filename)
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_UPLOAD_BYTES:
        raise DashboardError('Upload must contain between 1 byte and 20 MB.')
    return suffix, payload


@contextmanager
def temporary_upload(filename: str, payload: bytes, *, folder: str | Path = UPLOAD_ROOT) -> Iterator[Path]:
    """Contain and delete temporary input, even if processing fails.

    Step 3 catalogs source paths; therefore successful document uploads use a durable
    content-addressed source file instead of this temporary helper.
    """
    suffix, content = upload_bytes(filename, payload)
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', suffix=suffix, prefix='ui-',
                                         dir=target, delete=False) as handle:
            name = Path(handle.name)
            handle.write(content)
        yield name
    finally:
        if name is not None:
            name.unlink(missing_ok=True)


def import_document(filename: str, payload: bytes, *, store: str | Path = DEFAULT_STORE,
                    uploads: str | Path = UPLOAD_ROOT) -> dict[str, Any]:
    """Persist a stable content-addressed source so Step 3 doesn't point to a deleted temp file.

    Does not assign a Step 6 asset ID: Step 3 asset linking still uses the legacy
    Step 1 JSON store. This limitation is visible in the UI.
    """
    import hashlib
    suffix, content = upload_bytes(filename, payload)
    if suffix not in {'.txt', '.pdf', '.docx'}:
        raise DashboardError('Document ingestion accepts PDF, DOCX, or TXT.')
    folder = Path(uploads) / 'manuals'
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (hashlib.sha256(content).hexdigest() + suffix)
    created = False
    if not destination.exists():
        with destination.open('xb') as handle:
            handle.write(content)
        created = True
    try:
        result = ingest_file(destination, store=store, asset_id=None)
    except Exception:
        if created:
            destination.unlink(missing_ok=True)
        raise
    return result


def _draw_table(st: Any, rows: Any, *, empty: str = 'No records found.') -> None:
    if not rows:
        st.info(empty)
    else:
        st.dataframe(rows, use_container_width=True, hide_index=True)


def _show_error(st: Any, error: Exception) -> None:
    # Local UI; do not leak API secrets or stack traces into browser output.
    st.error(f'{type(error).__name__}: {str(error)[:400]}')


def _page_overview(st: Any, db_path: Path) -> None:
    st.header('Fleet overview')
    data = fleet(db_path)
    summary = data['summary']
    a, b, c, d = st.columns(4)
    a.metric('Assets', summary['asset_count'])
    b.metric('Available status', summary['available_assets'])
    c.metric('Open bookings', summary['open_bookings'])
    d.metric('Scheduled gross value', f"{summary['currency']} {summary['scheduled_gross_value']}")
    st.caption(summary['note'])
    st.subheader('Equipment')
    _draw_table(st, data['assets'])
    st.subheader('Bookings')
    _draw_table(st, data['bookings'])


def _page_rentals(st: Any, db_path: Path) -> None:
    st.header('Rental utilization and financials')
    col1, col2 = st.columns(2)
    start = col1.date_input('From', value=date(date.today().year, 1, 1), key='rent_from')
    end = col2.date_input('Through', value=date.today(), key='rent_end')
    categories = sorted({x['category'] for x in fleet(db_path)['assets']})
    category = st.selectbox('Category', ['All'] + categories)
    if st.button('Run SQL report', type='primary'):
        data = rental(start, end, db_path=db_path,
                      category=None if category == 'All' else category)
        st.metric('Booked utilization', f"{data['booked_utilization_pct']}%" if data['booked_utilization_pct'] is not None else 'N/A')
        st.metric('Scheduled gross value', f"{data['currency']} {data['scheduled_gross_value_in_window']}")
        st.caption('Scheduled value is not cash received, invoiced revenue, or profit. Missing actuals are unknown, not zero.')
        _draw_table(st, data['assets'])
        with st.expander('Detailed reporting definitions'):
            st.json(data['definitions'])
            st.json(data['financials_completed_in_window'])


def _page_maintenance(st: Any, db_path: Path) -> None:
    st.header('Maintenance intelligence')
    cutoff = st.date_input('Due as of', value=date.today())
    if st.button('Refresh maintenance view', type='primary'):
        result = maintenance(db_path=db_path, as_of=cutoff)
        st.subheader('Service schedules and alerts')
        st.json(result['due'])
        st.subheader('Maintenance work orders')
        _draw_table(st, result['orders'])
        st.caption('This view is read-only. Scheduling and status changes remain in the controlled Step 8 service.')


def _page_documents(st: Any, db_path: Path, store: Path) -> None:
    st.header('Technical manuals and search')
    st.caption('Step 3 manual-to-asset links still depend on Step 1 JSON. UI imports are intentionally unlinked until the stores are unified.')
    item = st.file_uploader('Upload a technical manual (PDF, DOCX, TXT)', type=['pdf', 'docx', 'txt'])
    if st.button('Import manual', disabled=item is None):
        result = import_document(item.name, item.getvalue(), store=store)
        st.success('Manual imported. Rebuild the index to include it.')
        st.json(result)
    st.subheader('Document catalog')
    st.json(document_stats(store))
    _draw_table(st, list_documents(store))
    st.subheader('Search index')
    st.json(index_status(store=store))
    embedding = st.checkbox('Generate semantic embeddings (billable)', value=False)
    if st.button('Synchronize search index'):
        if embedding:
            from equipops_search import OpenAIEmbedder
            result = sync_index(store=store, embedder=OpenAIEmbedder())
        else:
            result = sync_index(store=store)
        st.json(result)
    query = st.text_input('Find passages', max_chars=500)
    mode = st.selectbox('Retrieval mode', ['lexical', 'hybrid', 'semantic'])
    if st.button('Search documents', disabled=not query.strip()):
        st.json(search_documents(query, store=store, mode=mode))


def _page_workspace(st: Any, db_path: Path, store: Path) -> None:
    st.header('AI workspace')
    st.warning('Local trusted-operator use only. Login and network security arrive in Step 20.')
    assets = fleet(db_path)['assets']
    if not assets:
        st.info('No equipment records. Initialize or migrate the Step 6 SQL fleet first.')
        return
    choices = [a['id'] for a in assets]
    asset_id = st.selectbox('Equipment', choices, key='session_asset')
    remember = st.checkbox('Allow bounded conversation memory', value=False)
    if st.button('Start new equipment session'):
        session = start_session(asset_id, remember=remember, db_path=db_path)
        st.session_state['equipops_session_id'] = session['session_id']
        st.session_state['equipops_session_asset'] = asset_id
        st.success('Session created.')
    sid = st.session_state.get('equipops_session_id')
    if not sid:
        st.info('Start an equipment session to ask questions or attach media.')
        return
    if st.session_state.get('equipops_session_asset') != asset_id:
        st.info('Change back to the session equipment or start a new session.')
        return
    record = session_history(sid, db_path=db_path)
    st.caption(f"Session: {sid} | Asset: {record['session']['asset_id']} | Memory: {'on' if record['session']['memory_enabled'] else 'off'}")
    for event in record['events']:
        with st.chat_message('assistant' if event['kind'] == 'answer' else 'user'):
            st.write(event['content'])
            if event.get('source_id'):
                st.caption(f"Source ID: {event['source_id']}")
    question = st.chat_input('Ask about this machine or its manuals')
    if question:
        result = session_ask(sid, question, db_path=db_path, store=store)
        st.write(result['answer'])
        if result['citations']:
            st.json(result['citations'])
        st.rerun()
    st.subheader('Attach inspection evidence')
    image = st.file_uploader('Inspection image', type=['jpg','jpeg','png','webp'], key='ui_image')
    if st.button('Analyze image (billable)', disabled=image is None):
        with temporary_upload(image.name, image.getvalue()) as file:
            output = attach_image(sid, file, db_path=db_path)
        st.json(output)
    audio = st.file_uploader('Technician recording', type=['wav','mp3','m4a','mp4','webm','ogg','flac'], key='ui_audio')
    if st.button('Transcribe and analyze audio (billable)', disabled=audio is None):
        with temporary_upload(audio.name, audio.getvalue()) as file:
            output = attach_audio(sid, file, db_path=db_path)
        st.json(output)
    st.caption('Vision and audio findings are unverified and require independent human review.')
    if st.button('Disable conversation memory'):
        st.json(set_memory(sid, False, db_path=db_path))


def run_dashboard(*, db_path: str | Path = DEFAULT_DB_PATH,
                  store: str | Path = DEFAULT_STORE, st_module: Any = None) -> None:
    """Run the interface; importing this module does not launch Streamlit."""
    if st_module is None:
        try:
            import streamlit as st_module
        except ImportError as exc:
            raise DashboardError('Install project requirements.txt to use the Streamlit UI.') from exc
    st = st_module
    st.set_page_config(page_title='EquipOps AI', page_icon='🏗️', layout='wide')
    st.title('EquipOps AI')
    st.caption('Fleet operations, rental intelligence, maintenance, technical manuals and multimodal AI')
    db = Path(db_path)
    catalog = Path(store)
    if not db.is_file():
        st.error(f'SQL fleet database missing: {db}. Use Step 6 init or migrate-json first.')
        st.stop()
    page = st.sidebar.radio('Workspace', PAGE_NAMES)
    try:
        pages = {'Overview': lambda: _page_overview(st, db),
                 'Rentals': lambda: _page_rentals(st, db),
                 'Maintenance': lambda: _page_maintenance(st, db),
                 'Documents': lambda: _page_documents(st, db, catalog),
                 'AI Workspace': lambda: _page_workspace(st, db, catalog)}
        pages[page]()
    except Exception as exc:
        _show_error(st, exc)


def main(argv: list[str] | None = None) -> int:
    # Streamlit supplies its own command-line entrypoint; running with `python`
    # avoids accidentally starting a web server without warning.
    parser = argparse.ArgumentParser(description='EquipOps Streamlit dashboard (Step 18)')
    parser.add_argument('--db', default=str(DEFAULT_DB_PATH))
    parser.add_argument('--store', default=str(DEFAULT_STORE))
    args, _ = parser.parse_known_args(argv)
    run_dashboard(db_path=args.db, store=args.store)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
