import contextlib
import os
import re
import base64
import io as _io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image


# ─── LaTeX / Markdown preview helpers ────────────────────────────────────

_LATEX_PATTERN = re.compile(
    r'\\(?:frac|sqrt|int|sum|prod|lim|infty|pi|tau|alpha|beta|gamma|delta|theta|'
    r'lambda|mu|sigma|omega|times|div|cdot|leq|geq|neq|approx|equiv|pm|'
    r'begin|end|text|mathrm|mathbf|left|right|vec|hat|bar|dot|partial|nabla|'
    r'log|ln|sin|cos|tan|sec|csc|cot|exp|max|min|sup|inf)\b'
    r'|\\[A-Za-z]+'
)

_TAB_LATEX_TAILS = re.compile(
    r'\t((?:au|ext(?:bf|it|rm|t)?|imes|herefore|heta|op|ilde|o(?![A-Za-z])'
    r'|ag|riangle|rue)(?![A-Za-z]))'
)

_CR_LATEX_PREFIXES = ('ho', 'ight', 'angle', 'vert', 'floor', 'ceil', 'ef')


def repair_latex_escapes(text: str) -> str:
    r"""Restore backslash-letter sequences corrupted by JSON/Python escape processing.

    JSON drops backslashes from unrecognised escape sequences:
      \frac → \f → \x0c  |  \tau → \t → \x09
      \big  → \b → \x08  |  \vec → \v → \x0b
    Bare \r is OCR noise converted to a space unless it begins a known \r command.
    """
    text = text.replace('\x0c', '\\f')
    text = text.replace('\x08', '\\b')
    text = text.replace('\x0b', '\\v')
    text = text.replace('\r\n', '\n')

    def _fix_cr(m: re.Match) -> str:
        rest = m.group(1)
        for prefix in _CR_LATEX_PREFIXES:
            if rest.startswith(prefix):
                return '\\r' + rest
        return ' ' + rest
    text = re.sub(r'\r([A-Za-z])', _fix_cr, text)
    text = text.replace('\r', ' ')
    text = _TAB_LATEX_TAILS.sub(r'\\t\1', text)
    text = text.replace('\t', ' ')
    text = (text
            .replace('&gt;', '>').replace('&lt;', '<').replace('&amp;', '&')
            .replace('&ge;', '\\geq ').replace('&le;', '\\leq ').replace('&ne;', '\\neq '))
    return text


def render_math_preview(text) -> None:
    """Render text line-by-line with auto-detected LaTeX wrapped in $$ for KaTeX."""
    if not isinstance(text, str):
        text = str(text) if text else ''
    if not text or not text.strip():
        st.markdown("*(empty)*")
        return
    text = repair_latex_escapes(text)
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            st.markdown("&nbsp;")
        elif '$' in stripped:
            st.markdown(stripped)
        elif _LATEX_PATTERN.search(stripped):
            st.markdown(f"$${stripped}$$")
        else:
            st.markdown(stripped)


@contextlib.contextmanager
def _ring_spinner(label="Processing…"):
    """Show a CSS ring spinner in a placeholder while the block runs."""
    _ph = st.empty()
    _ph.markdown(
        f'<div style="display:flex;align-items:center;gap:14px;padding:10px 0">'
        f'<div style="width:44px;height:44px;border-radius:50%;'
        f'border:5px solid rgba(255,255,255,0.12);'
        f'border-top:5px solid #4a9ee8;'
        f'animation:_rspin 0.85s linear infinite;flex-shrink:0"></div>'
        f'<span style="color:#b0b8c8;font-size:0.97em">{label}</span>'
        f'<style>@keyframes _rspin{{'
        f'0%{{transform:rotate(0deg)}}'
        f'100%{{transform:rotate(360deg)}}'
        f'}}</style></div>',
        unsafe_allow_html=True
    )
    try:
        yield _ph
    finally:
        _ph.empty()


# OCR text formatter

def format_ocr_text(raw_text: str) -> str:
    """
    Format OCR text for better display.
    Convert simple Q/A format to a more readable table format.
    """
    if not raw_text:
        return "No text"

    # Remove HTML comments
    text = re.sub(r'<!--.*?-->', '', raw_text, flags=re.DOTALL)

    lines = [line.strip() for line in text.strip().split('\n') if line.strip()]

    # Pattern: Q followed by number, then answer
    qa_pattern = re.compile(r'^Q(\d+)\s+(.+)$', re.IGNORECASE)
    qa_pairs = []

    for line in lines:
        match = qa_pattern.match(line)
        if match:
            q_num = match.group(1)
            answer = match.group(2).strip()
            qa_pairs.append((q_num, answer))

    if qa_pairs:
        table_lines = ["| Question | Answer |", "|----------|--------|"]
        for q_num, answer in qa_pairs:
            table_lines.append(f"| **Q{q_num}** | `{answer}` |")
        return '\n'.join(table_lines)

    return text.strip()


# Layout PDF generator 

def generate_layout_pdf(page_debug_info, pdf_path, output_folder="output"):
    """
    Generate a PDF containing all layout visualization images from page_debug_info.
    Falls back to rendering raw PDF pages via fitz when no layout image exists.
    Returns (path_str, error_str).
    """
    try:
        output_dir = Path(output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)

        pdf_name = Path(pdf_path).stem
        output_pdf_path = output_dir / f"{pdf_name}_layout.pdf"

        layout_images = []

        for info in page_debug_info:
            page_num = info.get('page', '?')
            layout_path = info.get('layout_image_path')

            img = None
            if layout_path and os.path.exists(layout_path):
                try:
                    img = Image.open(layout_path)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    layout_images.append(img)
                    continue
                except Exception:
                    pass

            # Fallback: render raw PDF page
            try:
                import fitz as _fitz
                _doc = _fitz.open(pdf_path)
                _pno = page_num - 1 if isinstance(page_num, int) else 0
                if 0 <= _pno < len(_doc):
                    _pix = _doc[_pno].get_pixmap(matrix=_fitz.Matrix(2.0, 2.0))
                    img = Image.frombytes("RGB", [_pix.width, _pix.height], _pix.samples)
                    layout_images.append(img)
                _doc.close()
            except Exception as e:
                print(f"Warning: Failed to render PDF page {page_num}: {e}")

        if not layout_images:
            return None, "No layout images available"

        if len(layout_images) == 1:
            layout_images[0].save(str(output_pdf_path), "PDF", resolution=100.0)
        else:
            layout_images[0].save(
                str(output_pdf_path),
                "PDF",
                resolution=100.0,
                save_all=True,
                append_images=layout_images[1:]
            )

        return str(output_pdf_path), None

    except Exception as e:
        return None, f"Error generating layout PDF: {e}"


# Student info extraction 

def extract_student_info_from_text(text: str) -> dict:
    """
    Regex-extract student name and SID from OCR text of a single page.
    Returns {"name": str|None, "sid": str|None}.

    Strategy:
    1. Labelled patterns first  (Name: ..., SID: ...)
    2. Heuristic fallback       (bare ID numbers, bare name lines)
    """
    name, sid = None, None

    # Labelled patterns 
    name_pat = re.search(
        r'(?:Student\s*)?(?:Name|姓名)\s*[:\uff1a]\s*([^\n\r|/\\]{2,50})',
        text, re.IGNORECASE
    )
    if name_pat:
        name = name_pat.group(1).strip().rstrip('_- ')

    sid_pat = re.search(
        r'(?:Student\s*)?(?:ID|SID|Student\s*No\.?|ID\s*No\.?|Number)\s*[:\uff1a]\s*([A-Za-z0-9]{4,20})',
        text, re.IGNORECASE
    )
    if sid_pat:
        sid = sid_pat.group(1).strip()

    # Heuristic fallback (no labels found)
    if not sid:
        sid_h = re.search(r'\b(\d{7,9}[A-Za-z])\b', text)
        if sid_h:
            sid = sid_h.group(1).strip()

    # SID: purely numeric 8-digit IDs
    if not sid:
        sid_h2 = re.search(r'\b(\d{8,10})\b', text)
        if sid_h2:
            sid = sid_h2.group(1).strip()

    # Name: a standalone line of 2–4 capitalised English words
    if not name:
        early = text[:600]
        for line in early.splitlines():
            line = line.strip()
            if not line or len(line) < 3 or len(line) > 60:
                continue
            if re.search(r'\d{4,}', line):
                continue
            if re.search(r'[Qq]\d|Page\s*\d|<!--', line, re.IGNORECASE):
                continue
            clean_line = re.sub(r'[.,;:!?]+$', '', line)
            words = clean_line.split()
            if 2 <= len(words) <= 5 and all(re.match(r'[A-Z][a-zA-Z\-]*$', w) for w in words):
                name = clean_line
                break
        if not name:
            cn = re.search(r'^([\u4e00-\u9fff]{2,4})\s*$', early, re.MULTILINE)
            if cn:
                name = cn.group(1)

    return {"name": name or None, "sid": sid or None}


# Excel export
def save_student_grade_to_excel(excel_path: str, student_filename: str, grading_results: dict):
    try:
        if not excel_path:
            return False, "No Excel path provided"

        student_name = grading_results.get('student_name') or None
        student_id   = grading_results.get('student_id')   or None

        if not student_name:
            name_part = Path(student_filename).stem
            parts = name_part.split('_')
            student_id = student_id or "Unknown"
            student_name = name_part
            if len(parts) > 1 and parts[0].isdigit():
                student_id = parts[0]
                student_name = "_".join(parts[1:])
            elif parts[0].isdigit():
                student_id = parts[0]
        if not student_id:
            student_id = "Unknown"

        # Summary row
        scores = {}
        for r in grading_results.get('results', []):
            q_num = str(r.get('question_number', 'Unknown'))
            scores[q_num] = r.get('score', 0)

        total = grading_results.get('total_score', 0)
        row_data = {"Student ID": student_id, "Student Name": student_name, "Total Score": total}
        row_data.update(scores)

        # Read or create summary dataframe
        file_exists = os.path.exists(excel_path)
        if file_exists:
            try:
                summary_df = pd.read_excel(excel_path, sheet_name="Summary")
            except Exception:
                # Older file without named sheets – fall back to first sheet
                summary_df = pd.read_excel(excel_path, sheet_name=0)
            if "Student ID" in summary_df.columns:
                summary_df["Student ID"] = summary_df["Student ID"].astype(str)
            if student_id != "Unknown":
                match_mask = summary_df["Student ID"] == str(student_id)
            else:
                match_mask = summary_df.get("Student Name", pd.Series(dtype=str)) == student_name
            if any(match_mask):
                idx = summary_df.index[match_mask][0]
                for col, val in row_data.items():
                    summary_df.at[idx, col] = val
            else:
                summary_df = pd.concat(
                    [summary_df, pd.DataFrame([row_data])], ignore_index=True
                )
        else:
            summary_df = pd.DataFrame([row_data])

        # Per-student detail sheet
        detail_rows = [
            {
                "Question":    str(r.get('question_number', 'Unknown')),
                "Marks":       r.get('score', 0),
                "Confidence":  r.get('confidence', ''),
                "AI Feedback": r.get('feedback', ''),
            }
            for r in grading_results.get('results', [])
        ]
        detail_df = pd.DataFrame(detail_rows, columns=["Question", "Marks", "Confidence", "AI Feedback"])

        # Excel sheet names: max 31 chars, no special chars
        _invalid = r'[\/\\\?\*\[\]:]'
        tab_name = re.sub(_invalid, '_', str(student_id))[:31] or "Student"

        # Write both sheets
        mode = 'a' if file_exists else 'w'
        writer_kw = {'if_sheet_exists': 'replace'} if file_exists else {}
        with pd.ExcelWriter(excel_path, engine='openpyxl', mode=mode, **writer_kw) as writer:
            summary_df.to_excel(writer, sheet_name="Summary", index=False)
            detail_df.to_excel(writer, sheet_name=tab_name, index=False)

        return True, "Saved successfully"

    except Exception as e:
        return False, str(e)


# File save helper

def save_uploaded_file(uploaded_file, subfolder="temp"):
    save_dir = Path(subfolder)
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(file_path)


# Clickable image HTML helper

def _pil_to_b64(img_obj: Image.Image) -> str:
    buf = _io.BytesIO()
    img_obj.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def clickable_image(pil_full: Image.Image, caption_text: str, uid: str = "0", max_h: int = 900):
    """Render a thumbnail with click-to-fullscreen using a <dialog>."""
    import streamlit.components.v1 as _components
    import html as _html_mod
    w, h = pil_full.size
    thumb = pil_full.resize((int(w * max_h / h), max_h), Image.LANCZOS) if h > max_h else pil_full
    b64_thumb = _pil_to_b64(thumb)
    b64_full  = _pil_to_b64(pil_full)
    did = f"dlg_{uid}"
    html_str = (
        f"<style>"
        f"#{did}{{display:none;padding:0;border:none;border-radius:10px;"
        f"position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);"
        f"max-width:95vw;max-height:95vh;overflow:auto;"
        f"box-shadow:0 12px 48px rgba(0,0,0,.85);}}"
        f"#{did}[open]{{display:block}}"
        f"#{did}::backdrop{{background:rgba(0,0,0,0.82);}}"
        f"#{did} img{{display:block;max-width:90vw;max-height:90vh;"
        f"cursor:zoom-out;border-radius:6px;}}"
        f"#{did} .close-btn{{position:fixed;top:12px;right:12px;"
        f"width:34px;height:34px;line-height:34px;text-align:center;"
        f"background:rgba(0,0,0,0.6);color:#fff;font-size:18px;"
        f"border-radius:50%;cursor:pointer;z-index:10;user-select:none;}}"
        f"</style>"
        f'<img src="data:image/png;base64,{b64_thumb}" '
        f'onclick="document.getElementById(\'{did}\').showModal();" '
        f'style="max-height:{max_h}px;width:100%;object-fit:contain;'
        f'cursor:zoom-in;border-radius:4px;border:1px solid #444;">'
        f'<p style="font-size:0.78em;color:#888;margin-top:4px;">'
        f'{_html_mod.escape(caption_text)}</p>'
        f'<dialog id="{did}" onclick="if(event.target===this)this.close();">'
        f'<span class="close-btn" onclick="document.getElementById(\'{did}\').close();">✕</span>'
        f'<img src="data:image/png;base64,{b64_full}" '
        f'onclick="document.getElementById(\'{did}\').close();"></dialog>'
    )
    _components.html(html_str, height=max_h + 44, scrolling=False)
