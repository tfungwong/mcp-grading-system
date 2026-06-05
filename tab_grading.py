"""
tab_grading.py – Tab 2: Grade Student Answers.
Call render_tab_grading(server_script, grading_model, excel_export_path) inside `with tab2:`.
"""
import json
import os
import time
from pathlib import Path

import fitz
import streamlit as st
from PIL import Image

from app_utils import (
    _ring_spinner,
    clickable_image,
    extract_student_info_from_text,
    format_ocr_text,
    generate_layout_pdf,
    render_math_preview,
    save_student_grade_to_excel,
    save_uploaded_file,
)
from grading_cache import save_grading_cache
from mcp_worker import MCPWorker


# ─── Card styles ──────────────────────────────────────────────────────────

_CARD_CSS = """
<style>
.stu-card-pass {
    border-top: 4px solid #4caf50;
    background: linear-gradient(180deg, rgba(76,175,80,0.10) 0%, transparent 50%);
    border-radius: 10px; padding: 16px 14px 12px 14px;
}
.stu-card-fail {
    border-top: 4px solid #f44336;
    background: linear-gradient(180deg, rgba(244,67,54,0.10) 0%, transparent 50%);
    border-radius: 10px; padding: 16px 14px 12px 14px;
}
.stu-name { font-size: 1.05em; font-weight: 700; color: #e0e0e0; }
.stu-score { font-size: 1.5em; font-weight: 800; color: #90caf9; margin: 6px 0 4px 0; }
.stu-badge {
    font-size: 0.82em; font-weight: 600; padding: 3px 12px;
    border-radius: 20px; letter-spacing: 0.04em; display: inline-block;
}
.badge-pass { background:#1b5e20; color:#a5d6a7; }
.badge-fail { background:#b71c1c; color:#ffcdd2; }
</style>
"""



def render_tab_grading(
    server_script: str,
    grading_model: str,
    excel_export_path: str,
) -> None:
    """Render the 'Grade Student Answers' tab."""

    st.header("🎓 Grade Student Answers")
    st.markdown("Upload and automatically grade student answer sheets")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])

    with col1:
        available_exams = st.session_state.db.get_all_exam_ids()
        if not available_exams:
            st.warning(
                "⚠️ No official answers found. "
                "Please upload an official answer key first (Tab 1)."
            )
            exam_id_input = None
        else:
            exam_id_input = st.selectbox("📋 Select Exam ID", available_exams)

        student_ocr_mode = st.selectbox(
            "🔍 Student OCR Mode",
            ["Chandra", "handwritten", "official-paddle"],
            index=0
        )

    with col2:
        st.info(
            "💡 **Grading Info:**\n\n"
            "- Select appropriate OCR mode\n"
            "- Upload multiple PDFs\n"
            "- View results in real-time\n"
            "- Edit scores manually"
        )

    uploaded_students = st.file_uploader(
        "Upload Student Answer PDFs (multiple)",
        type="pdf",
        accept_multiple_files=True,
        key="student_uploader_mcp"
    )

    # ── Grading workflow ─────────────────────────────────────────────
    if uploaded_students and exam_id_input:
        if st.button("Start Grading"):
            _run_grading(
                uploaded_students,
                exam_id_input,
                student_ocr_mode,
                server_script,
                grading_model,
            )

    # ── Results display ──────────────────────────────────────────────
    if st.session_state.grading_results:
        _render_results(excel_export_path)


# ─── Grading logic ────────────────────────────────────────────────────────

def _run_grading(uploaded_students, exam_id_input, student_ocr_mode,
                 server_script, grading_model):
    progress_bar = st.progress(0)
    # Preserve results from other files/exams — only evict the files being re-graded now
    _uploading_names = {f.name for f in uploaded_students}
    _kept = [
        r for r in st.session_state.get('grading_results', [])
        if r.get('filename') not in _uploading_names
    ]
    st.session_state.grading_results = _kept
    save_grading_cache(_kept)

    worker: MCPWorker | None = st.session_state.get("mcp_worker")
    if not worker or not worker.is_alive():
        st.error("MCP Worker is not running. Cannot start grading.")
        st.stop()

    for i, student_file in enumerate(uploaded_students):
        _student_ph = st.empty()
        _student_ph.markdown(
            f'<div style="display:flex;align-items:center;gap:14px;padding:8px 0">'
            f'<div style="width:32px;height:32px;border-radius:50%;border:4px solid rgba(255,255,255,0.12);'
            f'border-top:4px solid #4a9ee8;animation:_rspin 0.85s linear infinite;flex-shrink:0"></div>'
            f'<span style="font-size:1.15em;font-weight:700;color:#e0e0e0">'
            f'📄 {student_file.name}</span>'
            f'&nbsp;<span style="font-size:0.85em;color:#888">({i+1}/{len(uploaded_students)})</span>'
            f'<style>@keyframes _rspin{{0%{{transform:rotate(0deg)}}100%{{transform:rotate(360deg)}}}}</style>'
            f'</div>',
            unsafe_allow_html=True
        )

        # Auto-restart the MCP worker if it died during a previous file
        if not worker.is_alive():
            st.warning(f"⚠️ MCP worker restarting before {student_file.name}…")
            worker.start()
            time.sleep(2)   # give the subprocess a moment to initialise

        pdf_path = save_uploaded_file(student_file, "temp_students")

        import fitz
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        doc.close()

        # 1. Start all page parsing jobs
        job_ids = []
        for p in range(total_pages):
            method = "chandra" if student_ocr_mode == "Chandra" else "ocr_parser"
            ocr_type = (
                "handwritten" if student_ocr_mode == "handwritten" else "official-paddle"
            )
            if student_ocr_mode == "Chandra":
                ocr_type = "handwritten"

            # Restart worker if it died between submissions
            if not worker.is_alive():
                st.warning(f"⚠️ Worker died before page {p+1} — restarting…")
                worker.start()
                time.sleep(2)

            resp_text = worker.call(
                "parse_answer_sheet_page",
                {"file_path": pdf_path, "page_num": p,
                 "exam_id": exam_id_input, "method": method, "ocr_type": ocr_type}
            )
            try:
                resp_json = json.loads(resp_text)
                if resp_json.get("success") and resp_json.get("job_id"):
                    job_ids.append(resp_json["job_id"])
                else:
                    st.error(
                        f"Failed to start job for page {p+1} of {student_file.name}: "
                        f"{resp_json.get('error', 'Unknown error')}"
                    )
            except Exception as e:
                st.error(f"Error starting job for page {p+1}: {e}")

        if not job_ids:
            st.error(
                f"Could not start any parsing jobs for {student_file.name}. Skipping."
            )
            _student_ph.markdown(
                f"### ⚠️ {student_file.name} ({i+1}/{len(uploaded_students)}) — skipped"
            )
            continue

        # 2. Poll for completion
        parsed_questions = []
        page_debug_info = []

        with st.status(f"Processing {total_pages} pages...", expanded=True) as status:
            all_done = False
            ocr_aborted = False
            start_time = time.time()
            timeout = 600   # 10 min — OCR + retry backoff can exceed 300 s
            consecutive_mcp_errors = 0
            MAX_MCP_ERRORS = 5

            while not all_done and time.time() - start_time < timeout:
                # Worker died mid-poll — no point waiting, break immediately
                if not worker.is_alive():
                    status.update(
                        label="⚠️ Worker died during OCR polling — partial results collected",
                        state="error",
                    )
                    ocr_aborted = True
                    break

                all_done = True
                completed_count = 0
                iter_had_mcp_error = False
                for job_id in job_ids:
                    resp_text = worker.call("get_job_result", {"job_id": job_id})
                    try:
                        resp_json = json.loads(resp_text)
                        s = resp_json.get("status")
                        if s == "completed":
                            completed_count += 1
                        elif s in ["pending", "processing"]:
                            all_done = False
                        elif s == "failed":
                            st.warning(
                                f"Job {job_id} failed: "
                                f"{resp_json.get('result', {}).get('error')}"
                            )
                            completed_count += 1
                        elif not resp_json.get("success", True):
                            # MCP transport error (no 'status' key) — not a job status
                            iter_had_mcp_error = True
                            all_done = False
                        else:
                            all_done = False
                    except Exception:
                        iter_had_mcp_error = True
                        all_done = False

                if iter_had_mcp_error:
                    consecutive_mcp_errors += 1
                    if consecutive_mcp_errors >= MAX_MCP_ERRORS:
                        status.update(
                            label=f"⚠️ MCP errors on {consecutive_mcp_errors} consecutive polls — aborting",
                            state="error",
                        )
                        ocr_aborted = True
                        break
                else:
                    consecutive_mcp_errors = 0

                elapsed = int(time.time() - start_time)
                status.update(
                    label=f"🔍 OCR Processing: {completed_count}/{len(job_ids)} pages | ⏱️ {elapsed}s",
                    state="running",
                )
                if not all_done:
                    time.sleep(2)

            if ocr_aborted:
                status.update(
                    label=f"⚠️ OCR Incomplete: partial pages collected, worker restarting",
                    state="error",
                )
            else:
                status.update(
                    label=f"✅ OCR Complete: {len(job_ids)} pages processed",
                    state="complete"
                )

        # Restart worker if it died during OCR, before collecting results or grading
        if not worker.is_alive():
            st.info("🔄 Restarting MCP worker after OCR phase crash...")
            worker.start()
            time.sleep(3)

        # 3. Collect results
        full_raw_text = []
        for job_id in job_ids:
            resp_text = worker.call("get_job_result", {"job_id": job_id})
            try:
                resp_json = json.loads(resp_text)
                if (resp_json.get("status") == "completed"
                        and resp_json.get("result", {}).get("success")):
                    result_data = resp_json["result"]
                    parsed_questions.extend(result_data.get("questions", []))

                    raw_text = result_data.get("raw_ocr_text", "")
                    if not raw_text and result_data.get("warning"):
                        raw_text = result_data.get("warning")

                    # Encode layout image to base64 so it survives cross-OS cache
                    _lip = result_data.get("layout_image_path", "")
                    _lib64 = ""
                    if _lip and os.path.exists(_lip):
                        try:
                            import base64 as _b64
                            with open(_lip, "rb") as _f:
                                _lib64 = _b64.b64encode(_f.read()).decode()
                        except Exception:
                            pass
                    # If no layout image, render PDF page to base64
                    if not _lib64:
                        try:
                            import base64 as _b64
                            _pno = result_data.get("page_number", 1)
                            _pdoc = fitz.open(pdf_path)
                            _ppix = _pdoc[int(_pno) - 1].get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
                            _lib64 = _b64.b64encode(_ppix.tobytes("png")).decode()
                            _pdoc.close()
                        except Exception:
                            pass
                    page_debug_info.append({
                        "page":              result_data.get("page_number", "?"),
                        "raw_text":          raw_text,
                        "image_path":        result_data.get("ocr_image_path", ""),
                        "text_path":         result_data.get("ocr_text_path", ""),
                        "layout_image_path": _lip,
                        "layout_image_b64":  _lib64,
                    })
                    if raw_text:
                        full_raw_text.append(
                            f"--- Page {result_data.get('page_number', '?')} ---\n{raw_text}"
                        )
            except Exception:
                pass

        full_page_context_str = "\n\n".join(full_raw_text)

        if not parsed_questions:
            st.warning(
                f"⚠️ Parsing returned 0 structured questions for {student_file.name}. "
                "Grading will use full-page OCR context as fallback."
            )

        # 4. Build student_answers_map
        student_answers_map = {}
        last_question_num = None
        for q in parsed_questions:
            qn = q.get('question_number')
            is_continuation = str(qn).upper() == 'CONTINUATION'
            if is_continuation and last_question_num:
                qn = last_question_num
            else:
                last_question_num = qn

            if q.get('sub_questions'):
                ans_text = ''
                for sq in q['sub_questions']:
                    sub_num = sq.get('sub_number', '').strip()
                    sub_ans = sq.get('answer_text', '').strip()
                    if sub_num:
                        ans_text += f"{sub_num} {sub_ans}\n"
                    elif sub_ans:
                        ans_text += f"{sub_ans}\n"
            else:
                ans_text = q.get('answer_text', '')

            key_qn = str(qn)
            if key_qn in student_answers_map:
                existing = student_answers_map[key_qn].rstrip()
                extra = ans_text.strip()
                if extra:
                    student_answers_map[key_qn] = existing + '\n' + extra
            else:
                student_answers_map[key_qn] = ans_text

        # 5. Submit batch_grade_exam as async job, then poll for result
        _grade_args = {
            "exam_id":            exam_id_input,
            "student_answers":    student_answers_map,
            "grading_mode":       "ocr_tolerant",
            "model":              grading_model,
            "full_page_context":  full_page_context_str,
        }
        grade_submit_resp = worker.call("batch_grade_exam", _grade_args)

        grade_resp_text = None
        try:
            grade_submit_json = json.loads(grade_submit_resp)
            grading_job_id = grade_submit_json.get("job_id")
        except Exception:
            grading_job_id = None

        # If first attempt failed due to dead worker, restart once and retry
        if not grading_job_id and not worker.is_alive():
            st.info("🔄 Worker died before grading — restarting and retrying...")
            worker.start()
            time.sleep(3)
            grade_submit_resp = worker.call("batch_grade_exam", _grade_args)
            try:
                grade_submit_json = json.loads(grade_submit_resp)
                grading_job_id = grade_submit_json.get("job_id")
            except Exception:
                grading_job_id = None

        if not grading_job_id:
            st.error(f"Failed to start grading job for {student_file.name}: {grade_submit_resp}")
            progress_bar.progress((i + 1) / len(uploaded_students))
            _student_ph.markdown(
                f"### ⚠️ {student_file.name} ({i+1}/{len(uploaded_students)}) — grading error"
            )
            continue

        with st.status("🤖 AI Grading in progress...", expanded=False) as grade_status:
            grade_start = time.time()
            grade_timeout = 600   # 10 minutes
            while time.time() - grade_start < grade_timeout:
                if not worker.is_alive():
                    grade_status.update(label="⚠️ Worker died during grading", state="error")
                    break
                gr = worker.call("get_job_result", {"job_id": grading_job_id})
                try:
                    gr_json = json.loads(gr)
                    g_status = gr_json.get("status")
                    elapsed = int(time.time() - grade_start)
                    if g_status == "completed":
                        grade_resp_text = json.dumps(gr_json.get("result", {}),
                                                     ensure_ascii=False)
                        grade_status.update(
                            label=f"✅ Grading complete ({elapsed}s)", state="complete"
                        )
                        break
                    elif g_status == "failed":
                        grade_status.update(
                            label=f"❌ Grading failed: "
                                  f"{gr_json.get('result', {}).get('error', 'unknown')}",
                            state="error",
                        )
                        break
                    else:
                        _msg = gr_json.get("message", "")
                        if _msg:
                            grade_status.update(
                                label=f"🤖 {_msg} ⏱️ {elapsed}s",
                                state="running",
                            )
                        else:
                            grade_status.update(
                                label=f"🤖 AI Grading in progress… ⏱️ {elapsed}s",
                                state="running",
                            )
                except Exception:
                    pass
                time.sleep(2)
            else:
                grade_status.update(label="⚠️ Grading timed out after 10 min", state="error")

        if not grade_resp_text:
            progress_bar.progress((i + 1) / len(uploaded_students))
            _student_ph.markdown(
                f"### ⚠️ {student_file.name} ({i+1}/{len(uploaded_students)}) — grading error"
            )
            continue

        st.success("✅ Grading Complete")

        try:
            grade_json = json.loads(grade_resp_text)
        except Exception:
            st.error(f"Grading tool returned invalid JSON for {student_file.name}")
            st.code(grade_resp_text)
            progress_bar.progress((i + 1) / len(uploaded_students))
            _student_ph.markdown(
                f"### ⚠️ {student_file.name} ({i+1}/{len(uploaded_students)}) — grading error"
            )
            continue

        grade_json['filename']    = student_file.name
        grade_json['pdf_path']    = pdf_path
        grade_json['total_pages'] = total_pages
        grade_json['debug_info']  = page_debug_info

        # Scan all pages; prefer the first page that yields both name+sid,
        # fall back to any page with at least one field.
        _sinfo = {"name": None, "sid": None}
        for _page in (page_debug_info or []):
            _candidate = extract_student_info_from_text(_page.get('raw_text', ''))
            if _candidate['name'] and _candidate['sid']:
                _sinfo = _candidate
                break
            if (_candidate['name'] or _candidate['sid']) and not (_sinfo['name'] or _sinfo['sid']):
                _sinfo = _candidate
        grade_json['student_name'] = _sinfo['name'] or Path(student_file.name).stem
        grade_json['student_id']   = _sinfo['sid'] or ""

        if page_debug_info:
            with _ring_spinner("📄 Generating Layout PDF…"):
                layout_pdf_path, error = generate_layout_pdf(page_debug_info, pdf_path)
            if layout_pdf_path:
                grade_json['layout_pdf_path'] = layout_pdf_path
                st.caption(f"✅ Layout PDF: {Path(layout_pdf_path).name}")
            elif error:
                st.warning(f"⚠️ Layout PDF failed: {error}")

        # Strip base64 blobs from debug_info – images are rendered on-demand
        # from pdf_path, so we don't need to keep them in RAM / session state.
        for _p in grade_json.get('debug_info', []):
            _p.pop('layout_image_b64', None)

        st.session_state.grading_results.append(grade_json)
        save_grading_cache(st.session_state.grading_results)

        _student_ph.markdown(
            f"### ✅ {student_file.name} ({i+1}/{len(uploaded_students)})"
        )
        progress_bar.progress((i + 1) / len(uploaded_students))
        st.markdown("---")

    progress_bar.progress(1.0)
    st.success(f"✅ All {len(uploaded_students)} file(s) processed successfully!")


# ─── Results rendering ────────────────────────────────────────────────────

def _render_results(excel_export_path: str) -> None:
    st.markdown("---")
    st.markdown("### 📋 Grading Results Summary")
    st.markdown("")

    all_results = st.session_state.grading_results

    # Layout PDFs summary
    layout_pdfs = [
        (res.get('filename'), res.get('layout_pdf_path'))
        for res in all_results if res.get('layout_pdf_path')
    ]
    if layout_pdfs:
        with st.expander(
            f"📊 Generated Layout PDFs ({len(layout_pdfs)} files)", expanded=False
        ):
            st.markdown("Download visual overlays showing detected text regions")
            st.markdown("")
            for filename, pdf_path in layout_pdfs:
                c1, c2 = st.columns([0.7, 0.3])
                with c1:
                    st.markdown(f"✅ **{Path(pdf_path).stem}**")
                with c2:
                    if os.path.exists(pdf_path):
                        with open(pdf_path, 'rb') as f:
                            st.download_button(
                                label="📥 Download",
                                data=f.read(),
                                file_name=Path(pdf_path).name,
                                mime="application/pdf",
                                key=f"dl_summary_{filename}",
                                use_container_width=True,
                            )

    st.markdown("")
    st.subheader("📝 Detailed Results")
    st.markdown(_CARD_CSS, unsafe_allow_html=True)

    CARD_COLS = 3

    if 'detail_student_idx' not in st.session_state:
        st.session_state.detail_student_idx = None

    if st.session_state.detail_student_idx is not None:
        _render_detail_page(all_results, excel_export_path)
    else:
        _render_card_grid(all_results, CARD_COLS, excel_export_path)


# ─── Detail page ─────────────────────────────────────────────────────────

def _find_answer_page(debug_info: list, question_number: str) -> int:
    """
    Scan each page's raw_text to find which page contains the student's
    answer for the given question number.
    Returns 1-based page number, or 0 if not found.
    """
    from server_grading_tools import _extract_answer_snippet as _eas
    for page_info in (debug_info or []):
        raw = page_info.get('raw_text', '')
        if raw and _eas(raw, str(question_number)):
            return page_info.get('page', 0)
    return 0

def _render_detail_page(all_results: list, excel_export_path: str) -> None:
    idx = st.session_state.detail_student_idx
    res = all_results[idx]
    total_score = res.get('total_score', 0) or 0
    total_max   = res.get('total_max_marks', 0) or 0
    filename    = res.get('filename', f'Student {idx+1}')
    pct         = (total_score / total_max * 100) if total_max > 0 else 0
    passed      = pct >= 50

    hcol1, hcol2 = st.columns([1, 8])
    with hcol1:
        if st.button("← Back", key="detail_back", use_container_width=True):
            st.session_state.detail_student_idx = None
            st.rerun()
    with hcol2:
        badge_color = '#4caf50' if passed else '#f44336'
        badge_txt   = '✅ Pass' if passed else '❌ Fail'
        st.markdown(
            f'<h2 style="margin:0">📄 {filename}'
            f'&nbsp;&nbsp;<span style="font-size:.65em;color:{badge_color}">{badge_txt}</span>'
            f'&nbsp;&nbsp;<span style="font-size:.6em;color:#aaa">'
            f'{total_score} / {total_max} ({pct:.0f}%)</span></h2>',
            unsafe_allow_html=True
        )
    st.markdown("")

    # Editable student info card
    with st.container(border=True):
        _ic1, _ic2 = st.columns(2)
        with _ic1:
            cur_name = st.session_state.grading_results[idx].get('student_name', '')
            new_name = st.text_input(
                "👤 Student Name", value=cur_name,
                key=f"edit_name_{idx}",
                help="Extracted from OCR. Edit if incorrect."
            )
            if new_name != cur_name:
                st.session_state.grading_results[idx]['student_name'] = new_name
                save_grading_cache(st.session_state.grading_results)
        with _ic2:
            cur_sid = st.session_state.grading_results[idx].get('student_id', '')
            new_sid = st.text_input(
                "🪪 Student ID", value=cur_sid,
                key=f"edit_sid_{idx}",
                help="Extracted from OCR. Edit if incorrect."
            )
            if new_sid != cur_sid:
                st.session_state.grading_results[idx]['student_id'] = new_sid
                save_grading_cache(st.session_state.grading_results)

    dt1, dt2 = st.tabs(["📊 Scores & Edit", "🛠️ OCR Pages"])

    with dt1:
        results_data = res.get('results', [])
        if not results_data:
            st.info("No grading data.")
        else:
            # ── Status helper ──────────────────────────────────────────────
            def _get_status(q: dict) -> str:
                if str(q.get('status', '')).startswith('✏️'):
                    return '✏️ Edited'
                conf = q.get('confidence', 'high')
                if conf == 'low':
                    return '⚠️ Review'
                if q.get('grading_mode_used', '') == 'context_aware' or conf == 'medium':
                    return '⚠️ Fallback'
                return '✅ Auto'

            # ── Summary bar ────────────────────────────────────────────────
            _live_total = sum(q.get('score', 0) or 0 for q in results_data)
            _pct_total  = (_live_total / total_max * 100) if total_max else 0
            _pass_col   = 'green' if _pct_total >= 50 else 'red'
            _edited_n   = sum(1 for q in results_data if _get_status(q).startswith('✏️'))
            _review_n   = sum(1 for q in results_data if _get_status(q).startswith('⚠️'))

            _sm1, _sm2, _sm3 = st.columns(3)
            with _sm1:
                _delta_str = (
                    f"{_live_total - total_score:+.1f}"
                    if abs(_live_total - total_score) > 0.01 else None
                )
                st.metric("Total Score", f"{_live_total:.1f} / {total_max}", delta=_delta_str)
            with _sm2:
                st.markdown(f"**Score Rate** &nbsp; :{_pass_col}[{_pct_total:.1f}%]")
            with _sm3:
                if _edited_n:
                    st.caption(f"✏️ {_edited_n} edited &nbsp;·&nbsp; ⚠️ {_review_n} to review")
                elif _review_n:
                    st.caption(f"⚠️ {_review_n} questions to review")
                else:
                    st.caption("✅ All auto-graded")

            st.divider()

            # ── Build official answer lookup from DB ───────────────────────
            _exam_id_for_lookup = res.get('exam_id', '')
            _official_cache: dict = {}
            if _exam_id_for_lookup:
                try:
                    from store_parsed_answers import query_official_answers
                    _off_data = query_official_answers(_exam_id_for_lookup, "mcp_grading_system.db")
                    if _off_data and _off_data.get('questions'):
                        _official_cache = {
                            str(q.get('question_number', '')): q.get('answer_text', '')
                            for q in _off_data['questions']
                        }
                except Exception:
                    pass

            # ── Per-question expanders ─────────────────────────────────────
            for _q in results_data:
                _qn     = _q.get('question_number', '?')
                _sc     = _q.get('score', 0) or 0
                _mx     = _q.get('max_marks', 0) or 0
                _pct_q  = (_sc / _mx * 100) if _mx else 0
                _status = _get_status(_q)
                _color  = 'green' if _pct_q >= 60 else 'orange' if _pct_q >= 40 else 'red'
                _label  = f"Q{_qn} — :{_color}[{_sc:.1f} / {_mx}]  ({_pct_q:.0f}%)  {_status}"

                with st.expander(_label, expanded=False):
                    # Inline score editor
                    _score_key = f"inline_score_{idx}_{_qn}"
                    _max_val   = float(_mx) if _mx else 100.0
                    _new_sc    = st.number_input(
                        f"Score (max {_mx})",
                        min_value=0.0, max_value=_max_val,
                        value=min(float(_sc), _max_val), step=0.5,
                        key=_score_key,
                    )
                    if abs(_new_sc - _sc) > 0.01:
                        for _r in st.session_state.grading_results[idx]['results']:
                            if str(_r.get('question_number', '')) == str(_qn):
                                _r['score']  = round(_new_sc, 1)
                                _r['status'] = '✏️ Edited'
                        _new_total = sum(
                            r.get('score', 0)
                            for r in st.session_state.grading_results[idx]['results']
                        )
                        st.session_state.grading_results[idx]['total_score'] = round(_new_total, 1)
                        save_grading_cache(st.session_state.grading_results)
                        st.rerun()

                    st.divider()
                    _ex1, _ex2, _ex3 = st.columns(3)
                    with _ex1:
                        st.caption("🎯 Model Answer")
                        _model_ans = (
                            _q.get('official_answer')
                            or _q.get('model_answer')
                            or _official_cache.get(str(_qn), '')
                        )
                        render_math_preview(_model_ans)
                    with _ex2:
                        st.caption("✍️ Student Answer")
                        _sa = _q.get('student_answer') or ''
                        # Safety: clean up old OCR dumps
                        if not _sa.startswith('[AI used full page context]') \
                                and '--- Page' in _sa and len(_sa) > 300:
                            from server_grading_tools import _extract_answer_snippet as _eas
                            _extracted = _eas(_sa, str(_qn))
                            _sa = _extracted if _extracted else ''
                        # ── Page image with left/right navigation (on-demand render) ──
                        _dbg = res.get('debug_info') or []
                        _pdf_for_img = res.get('pdf_path', '')
                        _pages_nav = [p for p in _dbg if p.get('page')]
                        if _pages_nav and _pdf_for_img and os.path.exists(_pdf_for_img):
                            # Find best starting page (contains this answer)
                            _best_pg_num = _find_answer_page(
                                res.get('debug_info'), str(_qn)
                            )
                            _start_idx = 0
                            for _pi, _pitem in enumerate(_pages_nav):
                                if _pitem.get('page') == _best_pg_num:
                                    _start_idx = _pi
                                    break
                            _pg_key = f"img_pg_{idx}_{_qn}"
                            if _pg_key not in st.session_state:
                                st.session_state[_pg_key] = _start_idx
                            _cur_idx = st.session_state[_pg_key]
                            _cur_idx = max(0, min(_cur_idx, len(_pages_nav) - 1))
                            _cur_page = _pages_nav[_cur_idx]
                            _nav_l, _nav_mid, _nav_r = st.columns([1, 3, 1])
                            with _nav_l:
                                if st.button(
                                    "◀", key=f"pg_prev_{idx}_{_qn}",
                                    disabled=(_cur_idx == 0),
                                    use_container_width=True,
                                ):
                                    st.session_state[_pg_key] = _cur_idx - 1
                                    st.rerun()
                            with _nav_mid:
                                st.caption(
                                    f"Page {_cur_page.get('page', '?')}  "
                                    f"({_cur_idx + 1} / {len(_pages_nav)})"
                                )
                            with _nav_r:
                                if st.button(
                                    "▶", key=f"pg_next_{idx}_{_qn}",
                                    disabled=(_cur_idx >= len(_pages_nav) - 1),
                                    use_container_width=True,
                                ):
                                    st.session_state[_pg_key] = _cur_idx + 1
                                    st.rerun()
                            # Render page from PDF on-demand (no b64 stored in memory)
                            try:
                                _pno = int(_cur_page.get('page', 1)) - 1
                                _doc = fitz.open(_pdf_for_img)
                                if 0 <= _pno < len(_doc):
                                    _page_obj = _doc[_pno]
                                    # Cap width to 1400px to avoid memory explosion
                                    _pw = max(_page_obj.rect.width, 1)
                                    _scale = min(2.0, 1400 / _pw)
                                    _pix = _page_obj.get_pixmap(
                                        matrix=fitz.Matrix(_scale, _scale),
                                        colorspace=fitz.csRGB,  # force RGB, avoid RGBA crash
                                    )
                                    _pil = Image.frombytes(
                                        "RGB", [_pix.width, _pix.height], _pix.samples
                                    )
                                    del _pix  # free raw pixmap immediately
                                    st.image(_pil, use_container_width=True)
                                    del _pil
                                _doc.close()
                            except Exception:
                                render_math_preview(_sa or '(no image)')
                        else:
                            # No debug pages – try rendering full PDF directly
                            _fallback_key = f"full_pdf_{idx}"
                            _showed_fallback = False
                            if _pdf_for_img and os.path.exists(_pdf_for_img):
                                try:
                                    import fitz as _fitz_sa
                                    _fdoc = _fitz_sa.open(_pdf_for_img)
                                    _ftotal = len(_fdoc)
                                    _fdoc.close()
                                    if _ftotal > 0:
                                        if _fallback_key not in st.session_state:
                                            st.session_state[_fallback_key] = 0
                                        _fc = max(0, min(st.session_state[_fallback_key], _ftotal - 1))
                                        _fnavl, _fnavm, _fnavr = st.columns([1, 3, 1])
                                        with _fnavl:
                                            if st.button("◀", key=f"fprev_{idx}_{_qn}",
                                                         disabled=(_fc == 0), use_container_width=True):
                                                st.session_state[_fallback_key] = _fc - 1
                                                st.rerun()
                                        with _fnavm:
                                            st.caption(f"Full PDF — Page {_fc + 1} / {_ftotal}")
                                        with _fnavr:
                                            if st.button("▶", key=f"fnext_{idx}_{_qn}",
                                                         disabled=(_fc >= _ftotal - 1), use_container_width=True):
                                                st.session_state[_fallback_key] = _fc + 1
                                                st.rerun()
                                        _fdoc2 = _fitz_sa.open(_pdf_for_img)
                                        _fpobj = _fdoc2[_fc]
                                        _fpw = max(_fpobj.rect.width, 1)
                                        _fpscale = min(2.0, 1400 / _fpw)
                                        _fpix = _fpobj.get_pixmap(
                                            matrix=_fitz_sa.Matrix(_fpscale, _fpscale),
                                            colorspace=_fitz_sa.csRGB,
                                        )
                                        _fpil = Image.frombytes("RGB", [_fpix.width, _fpix.height], _fpix.samples)
                                        del _fpix
                                        st.image(_fpil, use_container_width=True)
                                        del _fpil
                                        _fdoc2.close()
                                        _showed_fallback = True
                                except Exception:
                                    pass
                            if not _showed_fallback:
                                render_math_preview(_sa or '(no image)')
                    with _ex3:
                        st.caption("🤖 AI Feedback")
                        _conf = _q.get('confidence', '')
                        if _conf:
                            _conf_badge = {'high': '🟢 High', 'medium': '🟡 Medium', 'low': '🔴 Low'}.get(_conf.lower(), _conf)
                            st.caption(f"Confidence: {_conf_badge}")
                        _fb = _q.get('feedback') or ''
                        render_math_preview(_fb if isinstance(_fb, str) else str(_fb))

    with dt2:
        debug_info = res.get('debug_info')
        if not debug_info or not isinstance(debug_info, list):
            _pdf_fallback = res.get('pdf_path', '')
            if _pdf_fallback and os.path.exists(_pdf_fallback):
                st.caption("⚠️ No OCR data — showing raw PDF pages")
                try:
                    import fitz as _fitz_fb
                    _fpdoc = _fitz_fb.open(_pdf_fallback)
                    _fp_tabs = st.tabs([f"Page {i+1}" for i in range(len(_fpdoc))])
                    for _fpi, _fptab in enumerate(_fp_tabs):
                        with _fptab:
                            _fpobj = _fpdoc[_fpi]
                            _fpw = max(_fpobj.rect.width, 1)
                            _fpscale = min(2.0, 1400 / _fpw)
                            _fppix = _fpobj.get_pixmap(
                                matrix=_fitz_fb.Matrix(_fpscale, _fpscale),
                                colorspace=_fitz_fb.csRGB,
                            )
                            _fppil = Image.frombytes("RGB", [_fppix.width, _fppix.height], _fppix.samples)
                            del _fppix
                            st.image(_fppil, use_container_width=True)
                            del _fppil
                    _fpdoc.close()
                except Exception as _fpe:
                    st.info(f"No OCR debug data available. ({_fpe})")
            else:
                st.info("No OCR debug data available.")
        else:
            page_tabs = st.tabs([f"Page {p['page']}" for p in debug_info])
            for d_idx, ptab in enumerate(page_tabs):
                info = debug_info[d_idx]
                with ptab:
                    left_col, right_col = st.columns([2, 3])
                    with left_col:
                        st.markdown("**OCR Text**")
                        raw_text      = info.get('raw_text', 'No text')
                        formatted_txt = format_ocr_text(raw_text)
                        if formatted_txt.startswith('|'):
                            st.markdown(formatted_txt)
                            with st.expander("📄 Raw OCR"):
                                st.code(raw_text, language='markdown')
                        else:
                            st.text_area(
                                "", formatted_txt, height=620, disabled=True,
                                label_visibility="collapsed",
                                key=f"dt_ocr_{idx}_{d_idx}"
                            )
                        if info.get('text_path'):
                            st.caption(f"Saved: {info['text_path']}")
                    with right_col:
                        st.markdown("**Layout**")
                        _rendered = False
                        # 1. Prefer embedded base64 (cross-OS safe)
                        _b64_data = info.get('layout_image_b64', '')
                        if _b64_data:
                            try:
                                import base64 as _b64
                                import io as _io
                                _img_bytes = _b64.b64decode(_b64_data)
                                _pil_img   = Image.open(_io.BytesIO(_img_bytes))
                                clickable_image(
                                    _pil_img,
                                    f"Page {info['page']}",
                                    uid=f"dt_{idx}_{d_idx}_b64"
                                )
                                _rendered = True
                            except Exception:
                                pass
                        # 2. Fallback: layout image file (same machine)
                        if not _rendered:
                            layout_path = info.get('layout_image_path')
                            if layout_path and os.path.exists(layout_path):
                                try:
                                    clickable_image(
                                        Image.open(layout_path),
                                        f"Page {info['page']}",
                                        uid=f"dt_{idx}_{d_idx}_a"
                                    )
                                    _rendered = True
                                except Exception:
                                    pass
                        # 3. Fallback: render from PDF file (same machine)
                        if not _rendered:
                            try:
                                import fitz as _fitz
                                _pdf_p = res.get('pdf_path', '')
                                if _pdf_p and os.path.exists(_pdf_p):
                                    _doc = _fitz.open(_pdf_p)
                                    _pno = info['page'] - 1
                                    if 0 <= _pno < len(_doc):
                                        _page_obj = _doc[_pno]
                                        _pw = max(_page_obj.rect.width, 1)
                                        _scale = min(2.0, 1400 / _pw)
                                        _pix = _page_obj.get_pixmap(
                                            matrix=_fitz.Matrix(_scale, _scale),
                                            colorspace=_fitz.csRGB,
                                        )
                                        _pil = Image.frombytes(
                                            "RGB", [_pix.width, _pix.height], _pix.samples
                                        )
                                        del _pix
                                        clickable_image(
                                            _pil,
                                            f"Page {info['page']} (PDF)",
                                            uid=f"dt_{idx}_{d_idx}_c"
                                        )
                                        del _pil
                                        _rendered = True
                                    _doc.close()
                            except Exception as e:
                                pass
                        if not _rendered:
                            st.caption("🖼️ Image not available (re-grade to restore)")


# ─── Card grid ────────────────────────────────────────────────────────────

def _render_card_grid(all_results: list, CARD_COLS: int, excel_export_path: str) -> None:
    import html as _html_card
    from collections import defaultdict

    # ── Initialise checkboxes ─────────────────────────────────────────────
    for _ii in range(len(all_results)):
        if f"chk_{_ii}" not in st.session_state:
            st.session_state[f"chk_{_ii}"] = True

    # ── Global toolbar (select helpers only) ────────────────────────────
    tb1, tb2, _tb_space = st.columns([1.2, 1.2, 6])
    with tb1:
        if st.button("☑️ Select All", use_container_width=True, key="sel_all"):
            for _ii in range(len(all_results)):
                st.session_state[f"chk_{_ii}"] = True
            st.rerun()
    with tb2:
        if st.button("🔲 Deselect All", use_container_width=True, key="desel_all"):
            for _ii in range(len(all_results)):
                st.session_state[f"chk_{_ii}"] = False
            st.rerun()

    st.markdown("")

    # ── Card CSS ──────────────────────────────────────────────────────────
    st.markdown(
        '<style>'
        '.snc-name{font-size:.82em;color:#aaa;margin-bottom:4px;word-break:break-all}'
        '.snc-score{font-size:1.55em;font-weight:700;color:#e0e0e0}'
        '.snc-badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.76em;margin-top:6px}'
        '.snc-hint{font-size:.7em;color:#666;margin-top:6px}'
        '.stu-nav-card{border-radius:0 0 10px 10px;padding:12px 18px 14px;'
        'width:100%;box-sizing:border-box;font-family:sans-serif;text-align:left}'
        '.snc-sel-bar{border-radius:10px 10px 0 0;padding:6px 12px 0;background:#1e1e2e}'
        '</style>',
        unsafe_allow_html=True
    )

    # ── Group results by exam_id (preserve original global index) ─────────
    _exam_groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for _gi, _gres in enumerate(all_results):
        _eid = _gres.get('exam_id') or '(No Exam ID)'
        _exam_groups[_eid].append((_gi, _gres))

    # ── Per-exam expanders ────────────────────────────────────────────────
    for _exam_id, _group in _exam_groups.items():
        # Exam-level summary stats
        _g_scores = [r.get('total_score', 0) or 0 for _, r in _group]
        _g_maxs   = [r.get('total_max_marks', 0) or 0 for _, r in _group]
        _g_total  = sum(_g_scores)
        _g_max_t  = sum(_g_maxs)
        _g_n      = len(_group)
        _g_pct    = (_g_total / _g_max_t * 100) if _g_max_t else 0
        _g_pass_n = sum(
            1 for s, m in zip(_g_scores, _g_maxs)
            if m > 0 and (s / m * 100) >= 50
        )
        _g_avg    = (_g_total / _g_n) if _g_n else 0
        _g_avg_max = (_g_max_t / _g_n) if _g_n else 0
        _g_sel_n  = sum(
            1 for _gi2, _ in _group
            if st.session_state.get(f"chk_{_gi2}", True)
        )

        _exp_label = (
            f"📋 **{_exam_id}** &nbsp;·&nbsp; "
            f"{_g_n} students &nbsp;·&nbsp; "
            f"Avg {_g_avg:.1f} / {_g_avg_max:.0f} &nbsp;·&nbsp; "
            f"Pass {_g_pass_n} / {_g_n}"
        )
        with st.expander(_exp_label, expanded=True):
            # Per-exam toolbar: select / deselect + Excel path + export
            _ea1, _ea2, _ea_path, _ea_export = st.columns([1, 1, 4, 1.8])
            with _ea1:
                if st.button("☑️ All", key=f"sel_exam_{_exam_id}",
                             use_container_width=True):
                    for _gi2, _ in _group:
                        st.session_state[f"chk_{_gi2}"] = True
                    st.rerun()
            with _ea2:
                if st.button("🔲 None", key=f"desel_exam_{_exam_id}",
                             use_container_width=True):
                    for _gi2, _ in _group:
                        st.session_state[f"chk_{_gi2}"] = False
                    st.rerun()

            # Per-exam Excel path (default: output/<exam_id>_grades.xlsx)
            _exam_path_key = f"excel_path_exam_{_exam_id}"
            _default_path  = excel_export_path or f"output/{_exam_id}_grades.xlsx"
            with _ea_path:
                _exam_excel_path = st.text_input(
                    "Excel path",
                    value=st.session_state.get(_exam_path_key, _default_path),
                    label_visibility="collapsed",
                    placeholder=f"output/{_exam_id}_grades.xlsx",
                    key=_exam_path_key,
                )

            # Export selected students in this exam
            _exam_sel = [
                (_gi2, _gres2) for _gi2, _gres2 in _group
                if st.session_state.get(f"chk_{_gi2}", True)
            ]
            with _ea_export:
                if st.button(
                    f"📤 Export ({len(_exam_sel)})",
                    key=f"export_exam_{_exam_id}",
                    use_container_width=True,
                    disabled=(len(_exam_sel) == 0),
                ):
                    _target = _exam_excel_path.strip() or _default_path
                    _errs   = []
                    for _gi2, _gres2 in _exam_sel:
                        _ok, _msg = save_student_grade_to_excel(
                            _target, _gres2.get('filename'), _gres2
                        )
                        if not _ok:
                            _errs.append(f"{_gres2.get('filename')}: {_msg}")
                    if _errs:
                        st.error("Export failed:\n" + "\n".join(_errs))
                    else:
                        st.success(f"✅ {len(_exam_sel)} student(s) → {_target}")

            st.markdown("")

            # Cards grid for this exam
            for row_start in range(0, len(_group), CARD_COLS):
                row_slice = _group[row_start:row_start + CARD_COLS]
                grid_cols = st.columns(CARD_COLS)
                for col_i, (_idx, res) in enumerate(row_slice):
                    _score    = res.get('total_score', 0) or 0
                    _maxm     = res.get('total_max_marks', 0) or 0
                    _fname    = res.get('filename', f'Student {_idx+1}')
                    _pct      = (_score / _maxm * 100) if _maxm > 0 else 0
                    _pass     = _pct >= 50
                    _has_review = any(
                        q.get('confidence', 'high') in ('low', 'medium')
                        for q in res.get('results', [])
                    )
                    if _has_review:
                        _border   = '#ff9800'
                        _badge_bg = '#4a2500'
                        _badge_fg = '#ffcc80'
                        _badge_txt = '⚠️ Review needed'
                    elif _pass:
                        _border   = '#4caf50'
                        _badge_bg = '#1b5e20'
                        _badge_fg = '#a5d6a7'
                        _badge_txt = '✅ Pass'
                    else:
                        _border   = '#f44336'
                        _badge_bg = '#b71c1c'
                        _badge_fg = '#ffcdd2'
                        _badge_txt = '❌ Fail'
                    with grid_cols[col_i]:
                        _disp_name = res.get('student_name') or _html_card.escape(_fname)
                        _disp_sid  = res.get('student_id') or ''
                        _sid_html  = (
                            f'<div class="snc-hint">🪪 {_html_card.escape(_disp_sid)}</div>'
                            if _disp_sid else ''
                        )
                        st.markdown(
                            f'<div class="stu-nav-card" style="border:1px solid {_border};'
                            f'border-top:4px solid {_border};background:#1e1e2e">'
                            f'<div class="snc-name">📄 {_html_card.escape(_fname)}</div>'
                            f'<div class="stu-name">{_html_card.escape(_disp_name)}</div>'
                            f'{_sid_html}'
                            f'<div class="snc-score">{_score} / {_maxm}</div>'
                            f'<span class="snc-badge" style="background:{_badge_bg};color:{_badge_fg}">'
                            f'{_badge_txt} ({_pct:.0f}%)</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                        _btn_col, _chk_col = st.columns([2, 3])
                        with _btn_col:
                            if st.button("📋 Open", key=f"nav_card_{_idx}",
                                          use_container_width=True):
                                st.session_state.detail_student_idx = _idx
                                st.rerun()
                        with _chk_col:
                            st.checkbox("Export to Excel", key=f"chk_{_idx}")
