"""
tab_official.py – Tab 1: Manage Official Answer Keys.
Call render_tab_official(server_script) inside `with tab1:`.
"""
import json
import time as _time

import fitz  # PyMuPDF
import streamlit as st

from app_utils import _ring_spinner, save_uploaded_file, render_math_preview
from mcp_worker import run_mcp_calls_with_worker
from store_parsed_answers import query_official_answers

# Map radio label → (method, ocr_type) for parse_answer_sheet
_METHOD_MAP = {
    "PaddleOCR + AI":     ("ocr_parser",  "printed"),
    "Vision LLM (VLLM)":  ("vllm_parser", "printed"),
    "Chandra (Qwen2-VL)": ("chandra",     "handwritten"),
}

def render_tab_official(server_script: str) -> None:
    """Render the 'Manage Official Answers' tab."""
    st.header("📚 Upload Official Answer Key")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        official_method = st.radio(
            "Select Parsing Method:",
            ["PaddleOCR + AI", "Vision LLM (VLLM)", "Chandra (Qwen2-VL)"],
            key="official_parse_method"
        )
        uploaded_official = st.file_uploader(
            "Upload Official Answer PDF", type="pdf", key="official_uploader_mcp"
        )
    with col2:
        st.info(
            "💡 **Tips:**\n\n"
            "- PDF quality affects OCR accuracy\n"
            "- Vision LLM works better with complex layouts\n"
            "- PaddleOCR is faster for simple formats\n"
            "- Chandra uses Qwen2-VL (Colab) — best for handwritten/complex PDFs"
        )

    # ── Chandra polling (runs on every rerender while job is active) ──────
    _chandra_job = st.session_state.get("official_chandra_job_id")
    if _chandra_job:
        worker       = st.session_state.get("mcp_worker")
        _exam_key    = st.session_state.get("official_chandra_exam_id", "")
        _cur_page    = st.session_state.get("official_chandra_current_page", 0)
        _total_pages = st.session_state.get("official_chandra_total_pages", 1)
        _elapsed     = int(_time.time() - st.session_state.get("official_chandra_start", _time.time()))
        st.info(f"🔄 Chandra OCR page {_cur_page + 1}/{_total_pages}… ⏱️ {_elapsed}s  (job: `{_chandra_job[:8]}…`)")

        res_text = worker.call("get_job_result", {"job_id": _chandra_job})
        try:
            res = json.loads(res_text)
        except Exception:
            res = {}

        job_status = res.get("status", "")
        if job_status in ("pending", "processing"):
            _time.sleep(3)
            st.rerun()
        elif job_status == "completed":
            data = res.get("result", {})
            del st.session_state["official_chandra_job_id"]

            # Accumulate questions from this page
            page_questions = data.get("questions", []) if data and data.get("success") else []
            all_q = st.session_state.get("official_chandra_all_questions", [])
            all_q.extend(page_questions)
            st.session_state["official_chandra_all_questions"] = all_q

            next_page = _cur_page + 1
            if next_page < _total_pages:
                # Start next page job
                st.session_state["official_chandra_current_page"] = next_page
                _pdf = st.session_state.get("official_chandra_pdf_path", "")
                resp_text = worker.call(
                    "parse_answer_sheet_page",
                    {"file_path": _pdf, "page_num": next_page,
                     "exam_id": _exam_key, "method": "chandra", "ocr_type": "handwritten"}
                )
                try:
                    resp = json.loads(resp_text)
                    next_job_id = resp.get("job_id") if resp.get("success") else None
                except Exception:
                    next_job_id = None
                if next_job_id:
                    st.session_state["official_chandra_job_id"] = next_job_id
                    st.session_state["official_chandra_start"]  = _time.time()
                    st.rerun()
                else:
                    st.error(f"Failed to start job for page {next_page + 1}: {resp_text[:200]}")
            else:
                # All pages done — save to DB
                _pdf_path_done = st.session_state.pop("official_chandra_pdf_path", "")
                st.session_state.pop("official_chandra_current_page", None)
                st.session_state.pop("official_chandra_total_pages", None)
                st.session_state.pop("official_chandra_all_questions", None)
                if all_q:
                    db_payload = {"exam_id": _exam_key, "questions": all_q}
                    try:
                        st.session_state.db.insert_official_answers(db_payload)
                        st.success(f"✅ Chandra parsed {len(all_q)} questions from {_total_pages} page(s) — saved to DB (Exam ID: {_exam_key})")
                        with st.expander("View Parsed Questions"):
                            st.json({"exam_id": _exam_key, "questions": all_q})
                    except Exception as e:
                        st.error(f"DB save failed: {e}")
                else:
                    st.warning("Chandra returned 0 questions across all pages.")
        else:
            err = res.get("result", {}).get("error", res_text[:300]) if isinstance(res.get("result"), dict) else res_text[:300]
            st.error(f"Chandra job failed: {err}")
            del st.session_state["official_chandra_job_id"]

    if uploaded_official:
        if st.button("Process Official Answer (MCP)"):
            pdf_path    = save_uploaded_file(uploaded_official, "temp_official")
            exam_id_key = uploaded_official.name.replace('.pdf', '')

            if official_method == "Chandra (Qwen2-VL)":
                # ── Async job-based path for Chandra (all pages) ──────
                worker = st.session_state.get("mcp_worker")
                if not worker or not worker.is_alive():
                    st.error("MCP Worker is not running.")
                else:
                    # Detect total pages
                    try:
                        _doc = fitz.open(pdf_path)
                        total_pages = len(_doc)
                        _doc.close()
                    except Exception:
                        total_pages = 1

                    resp_text = worker.call(
                        "parse_answer_sheet_page",
                        {"file_path": pdf_path, "page_num": 0,
                         "exam_id": exam_id_key, "method": "chandra",
                         "ocr_type": "handwritten"}
                    )
                    try:
                        resp   = json.loads(resp_text)
                        job_id = resp.get("job_id") if resp.get("success") else None
                    except Exception:
                        job_id = None

                    if not job_id:
                        st.error(f"Failed to start Chandra job: {resp_text[:300]}")
                    else:
                        st.session_state["official_chandra_job_id"]       = job_id
                        st.session_state["official_chandra_exam_id"]      = exam_id_key
                        st.session_state["official_chandra_start"]        = _time.time()
                        st.session_state["official_chandra_pdf_path"]     = pdf_path
                        st.session_state["official_chandra_current_page"] = 0
                        st.session_state["official_chandra_total_pages"]  = total_pages
                        st.session_state["official_chandra_all_questions"] = []
                        st.rerun()
            else:
                # ── Synchronous path for PaddleOCR / Vision LLM ───────
                method, ocr_type = _METHOD_MAP[official_method]
                with _ring_spinner("Processing official answer sheet…"):
                    calls = [(
                        "parse_answer_sheet",
                        {"file_path": pdf_path, "exam_id": exam_id_key,
                         "method": method, "ocr_type": ocr_type}
                    )]
                    responses = run_mcp_calls_with_worker(server_script, calls)
                    try:
                        data = json.loads(responses[0])
                    except Exception:
                        st.error("MCP parser returned invalid JSON")
                        st.code(responses[0])
                        data = None

                    if data and data.get("success"):
                        exam_id = data.get('exam_id') or exam_id_key
                        try:
                            st.session_state.db.insert_official_answers(data)
                            st.success(f"Saved to DB with Exam ID: {exam_id}")
                            with st.expander("View Parsed Questions"):
                                st.json(data)
                        except Exception as e:
                            st.error(f"DB save failed: {e}")
                    else:
                        st.error(f"Parsing failed: {data.get('error') if data else 'Unknown'}")

    # ── Edit Official Answers ────────────────────────────────────────
    st.divider()
    st.subheader("✏️ Edit Official Answers")

    available_exams_edit = st.session_state.db.get_all_exam_ids()
    if not available_exams_edit:
        st.info("No exams in database yet. Upload an answer key above.")
        return

    edit_exam_id = st.selectbox(
        "Select Answer Key to Edit",
        ["-- Select --"] + available_exams_edit,
        key="select_edit_exam"
    )

    if not edit_exam_id or edit_exam_id == "-- Select --":
        return

    db_path = "mcp_grading_system.db"

    # ── Exam ID rename field ────────────────────────────────────────
    _rename_key = f"rename_exam_{edit_exam_id}"
    if _rename_key not in st.session_state:
        st.session_state[_rename_key] = edit_exam_id
    _new_exam_name = st.text_input(
        "📋 Exam Name (rename here)",
        key=_rename_key,
        help="Change the name and click 'Save All Changes' to rename this exam everywhere."
    )
    _name_changed = _new_exam_name.strip() and _new_exam_name.strip() != edit_exam_id
    if _name_changed:
        st.caption(f"⚠️ Will rename **{edit_exam_id}** → **{_new_exam_name.strip()}** on save")

    if f"data_{edit_exam_id}" not in st.session_state:
        st.session_state[f"data_{edit_exam_id}"] = query_official_answers(edit_exam_id, db_path)

    official_data = st.session_state[f"data_{edit_exam_id}"]

    if not official_data or not official_data.get('questions'):
        st.info("No questions found for this exam.")
        return

    questions = official_data.get('questions', [])

    # Track which question IDs are marked for deletion
    _del_key = f"del_ids_{edit_exam_id}"
    if _del_key not in st.session_state:
        st.session_state[_del_key] = set()

    st.caption(
        f"📋 {len(questions)} questions — supports **Markdown** and **LaTeX math**\n\n"
        "Inline: `$x^2 + y^2 = r^2$`    Block: `$$\\frac{{a}}{{b}}$$`\n\n"
        "Expand each question to edit; right column shows a live preview."
    )

    for q in questions:
        q_id       = q.get('id')
        q_num      = q.get('question_number', '?')
        orig_ans   = q.get('answer_text', '') or ''
        orig_marks = float(q.get('total_marks') or 1)

        # Skip questions marked for deletion
        if q_id in st.session_state[_del_key]:
            st.markdown(f"~~**Q{q_num}**~~ *(marked for deletion)*")
            if st.button("↩️ Undo", key=f"undo_{edit_exam_id}_{q_id}"):
                st.session_state[_del_key].discard(q_id)
                st.rerun()
            continue

        _ans_key   = f"ans_{edit_exam_id}_{q_id}"
        _marks_key = f"marks_{edit_exam_id}_{q_id}"

        # Initialise session state with DB values (only on first load)
        if _ans_key not in st.session_state:
            st.session_state[_ans_key] = orig_ans
        if _marks_key not in st.session_state:
            st.session_state[_marks_key] = orig_marks

        _changed = (
            st.session_state[_ans_key] != orig_ans
            or st.session_state[_marks_key] != orig_marks
        )
        _label = f"**Q{q_num}** — {orig_marks} marks{'  ✏️ *(modified)*' if _changed else ''}"

        with st.expander(_label, expanded=False):
            col_edit, col_prev = st.columns([1, 1])
            with col_edit:
                st.caption("✏️ Edit (Markdown + LaTeX: `$formula$` / `$$formula$$`)")
                st.text_area(
                    "answer_text",
                    height=200,
                    key=_ans_key,
                    label_visibility="collapsed",
                )
            with col_prev:
                st.caption("👁️ Preview")
                _preview_text = st.session_state.get(_ans_key, "") or ""
                render_math_preview(_preview_text)

            c1, _, c3 = st.columns([2, 3, 1])
            with c1:
                st.number_input("Marks", min_value=0.0, step=0.5, format="%.1f", key=_marks_key)
            with c3:
                if st.button("🗑️ Delete", key=f"del_{edit_exam_id}_{q_id}", type="secondary"):
                    st.session_state[_del_key].add(q_id)
                    st.rerun()

    # ── Add new question ────────────────────────────────────────────
    st.divider()
    with st.expander("➕ Add Question"):
        new_qnum = st.text_input("Question No. (e.g. 1, 2a…)", key=f"new_qnum_{edit_exam_id}")
        col_e, col_p = st.columns([1, 1])
        with col_e:
            st.caption("✏️ Model Answer (Markdown + LaTeX: `$formula$` / `$$formula$$`)")
            st.text_area(
                "new_answer",
                height=150,
                key=f"new_qans_{edit_exam_id}",
                label_visibility="collapsed",
            )
        with col_p:
            st.caption("👁️ Preview")
            _new_prev = st.session_state.get(f"new_qans_{edit_exam_id}", "") or ""
            render_math_preview(_new_prev)
        st.number_input("Marks", min_value=0.0, step=0.5, value=1.0, format="%.1f", key=f"new_qmarks_{edit_exam_id}")

    # ── Save ────────────────────────────────────────────────────────
    if st.button("💾 Save All Changes to DB", key="save_official", type="primary"):
        try:
            updates_count = 0
            del_count     = 0

            for q in questions:
                q_id   = q.get('id')
                _ans_k = f"ans_{edit_exam_id}_{q_id}"
                _mrk_k = f"marks_{edit_exam_id}_{q_id}"

                if q_id in st.session_state.get(_del_key, set()):
                    st.session_state.db.delete_question(q_id)
                    del_count += 1
                    continue

                new_ans   = st.session_state.get(_ans_k, q.get('answer_text'))
                new_marks = float(st.session_state.get(_mrk_k, q.get('total_marks') or 1))
                if new_ans != q.get('answer_text') or new_marks != float(q.get('total_marks') or 1):
                    st.session_state.db.update_question(q_id, new_ans, new_marks)
                    updates_count += 1

            # New question
            adds_count = 0
            new_qnum_val  = st.session_state.get(f"new_qnum_{edit_exam_id}", "").strip()
            new_qans_val  = st.session_state.get(f"new_qans_{edit_exam_id}", "").strip()
            new_qmarks_val = float(st.session_state.get(f"new_qmarks_{edit_exam_id}", 1.0))
            if new_qnum_val:
                st.session_state.db.insert_question(
                    edit_exam_id, new_qnum_val, new_qans_val, new_qmarks_val
                )
                adds_count = 1

            # ── Rename exam if name was changed ─────────────────────
            _final_name = st.session_state.get(_rename_key, edit_exam_id).strip() or edit_exam_id
            if _final_name != edit_exam_id:
                st.session_state.db.rename_exam(edit_exam_id, _final_name)
                # Propagate rename into grading results cache
                from grading_cache import save_grading_cache
                _cache = st.session_state.get('grading_results', [])
                _changed_cache = False
                for _entry in _cache:
                    if _entry.get('exam_id') == edit_exam_id:
                        _entry['exam_id'] = _final_name
                        _changed_cache = True
                if _changed_cache:
                    st.session_state.grading_results = _cache
                    save_grading_cache(_cache)
                st.success(
                    f"Saved! Updated: {updates_count}, Added: {adds_count}, "
                    f"Deleted: {del_count}  |  Renamed → **{_final_name}**"
                )
            else:
                st.success(
                    f"Saved! Updated: {updates_count}, Added: {adds_count}, Deleted: {del_count}"
                )
            # Reset state
            del st.session_state[f"data_{edit_exam_id}"]
            st.session_state[_del_key] = set()
            st.session_state.pop(_rename_key, None)
            # Clear per-question keys so they reload from DB
            for q in questions:
                q_id = q.get('id')
                st.session_state.pop(f"ans_{edit_exam_id}_{q_id}", None)
                st.session_state.pop(f"marks_{edit_exam_id}_{q_id}", None)
            st.rerun()

        except Exception as e:
            st.error(f"Save failed: {e}")
