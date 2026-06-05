import streamlit as st
import os
import sys
import json
import asyncio
import threading
import queue
import time
import shutil
import cv2
import pandas as pd
import base64
import io as _io
import contextlib
from collections import deque
import signal
import atexit
from pathlib import Path
from datetime import datetime, timezone, timedelta
from PIL import Image

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Import local DB and visualization utilities
from db_manager import DatabaseManager
from unified_ocr import UnifiedOCR
import re

# ?? Extracted modules (extracted for maintainability) ??????????????????????
from app_utils import (
    _ring_spinner as _ring_spinner_m, format_ocr_text as _format_ocr_text_m,
    generate_layout_pdf as _generate_layout_pdf_m,
    extract_student_info_from_text as _extract_student_info_m,
    save_student_grade_to_excel as _save_grade_excel_m,
    save_uploaded_file as _save_uploaded_file_m,
    clickable_image,
)
from grading_cache import save_grading_cache as _save_grading_cache_m
from grading_cache import load_grading_cache as _load_grading_cache_m
from mcp_worker import (
    MCPWorker as _MCPWorker_m,
    run_mcp_session as _run_mcp_session_m,
    run_mcp_calls_with_worker as _run_mcp_calls_m,
)
import config
from tab_official import render_tab_official
from tab_grading import render_tab_grading
from tab_dashboard import render_tab_dashboard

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


def format_ocr_text(raw_text: str) -> str:
    """
    Format OCR text for better display.
    Convert simple Q/A format to a more readable table format.
    """
    if not raw_text:
        return "No text"
    
    # Remove HTML comments
    text = re.sub(r'<!--.*?-->', '', raw_text, flags=re.DOTALL)
    
    # Check if it's a simple Q&A format (like Q1 T, Q2 F)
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
    
    # If we found Q&A pairs, format as table
    if qa_pairs:
        # Create markdown table
        table_lines = ["| Question | Answer |", "|----------|--------|"]
        for q_num, answer in qa_pairs:
            table_lines.append(f"| **Q{q_num}** | `{answer}` |")
        return '\n'.join(table_lines)
    
    # Otherwise return cleaned text
    return text.strip()

def generate_layout_pdf(page_debug_info, pdf_path, output_folder="output"):
    """
    Generate a PDF containing all layout visualization images from page_debug_info.
    Returns the path to the generated PDF.
    """
    try:
        output_dir = Path(output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get base filename without extension
        pdf_name = Path(pdf_path).stem
        output_pdf_path = output_dir / f"{pdf_name}_layout.pdf"
        
        # Collect all layout images
        layout_images = []
        
        for info in page_debug_info:
            page_num = info.get('page', '?')
            layout_path = info.get('layout_image_path')
            
            # Try to load existing layout image first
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
            
            # If no layout image, render raw PDF page instead (no Paddle)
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
        
        # Save as PDF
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

def extract_student_info_from_text(text: str) -> dict:
    """
    Regex-extract student name and SID from OCR text of page 0.
 Covers common patterns: Name:, Student Name:, ? SID:, Student ID:, ID No.:, No.:
    Returns {"name": str|None, "sid": str|None}
    """
    import re as _re
    name, sid = None, None
    # Name patterns (must come before SID to avoid confusion)
    name_pat = _re.search(
        r'(?:Student\s*)?(?:Name|姓名)\s*[:\uff1a]\s*([^\n\r|/\\]{2,50})',
        text, _re.IGNORECASE
    )
    if name_pat:
        name = name_pat.group(1).strip().rstrip('_- ')
    # SID / ID patterns
    sid_pat = _re.search(
        r'(?:Student\s*)?(?:ID|SID|Student\s*No\.?|ID\s*No\.?|Number)\s*[:\uff1a]\s*([A-Za-z0-9]{4,20})',
        text, _re.IGNORECASE
    )
    if sid_pat:
        sid = sid_pat.group(1).strip()
    return {"name": name or None, "sid": sid or None}


def save_student_grade_to_excel(excel_path: str, student_filename: str, grading_results: dict):
    """
    Saves or appends a single student's grading results to an Excel file.
    Columns: Student ID, Student Name, Total Score, Q1, Q2, ...
    Uses student_name / student_id stored in grading_results (from card edits);
    falls back to filename parsing if not present.
    """
    try:
        if not excel_path:
             return False, "No Excel path provided"

        # 1. Get Student Info ??prefer values stored in grading_results (editable card)
        student_name = grading_results.get('student_name') or None
        student_id   = grading_results.get('student_id')   or None

        # Fallback: parse from filename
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

        # 2. Extract Scores (Q1, Q2...)
        scores = {}
        for r in grading_results.get('results', []):
            q_num = str(r.get('question_number', 'Unknown'))
            score = r.get('score', 0)
            scores[q_num] = score
        
        total = grading_results.get('total_score', 0)

        # 3. Prepare Row Data
        row_data = {
            "Student ID": student_id,
            "Student Name": student_name,
            "Total Score": total
        }
        # Add dynamic Q columns
        for k, v in scores.items():
            row_data[k] = v

        # 4. Load or Create Excel
        if os.path.exists(excel_path):
            existing_df = pd.read_excel(excel_path)
            # Ensure "Student ID" is string to avoid matching issues
            if "Student ID" in existing_df.columns:
                 existing_df["Student ID"] = existing_df["Student ID"].astype(str)
                 
            # Check if student exists (by ID if available, else Name)
            match_mask = [False] * len(existing_df)
            if student_id != "Unknown":
                match_mask = existing_df["Student ID"] == str(student_id)
            elif student_name:
                match_mask = existing_df["Student Name"] == student_name
            
            if any(match_mask):
                # Update existing row
                idx_to_update = existing_df.index[match_mask][0]
                for col, val in row_data.items():
                    existing_df.at[idx_to_update, col] = val
                final_df = existing_df
            else:
                # Append new row
                new_row_df = pd.DataFrame([row_data])
                final_df = pd.concat([existing_df, new_row_df], ignore_index=True)
        else:
            # Create new
            final_df = pd.DataFrame([row_data])

        # 5. Save
        final_df.to_excel(excel_path, index=False)
        return True, "Saved successfully"
        
    except Exception as e:
        return False, str(e)


# ?? Grading results cache (persist across page refreshes) ?????????????????
_GRADING_CACHE_PATH = Path(__file__).parent / "grading_results_cache.json"

def _save_grading_cache(results: list):
    """Save grading_results list to JSON file."""
    try:
        with open(_GRADING_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, default=str)
    except Exception as e:
        pass  # non-critical ??don't crash the UI

def _load_grading_cache() -> list:
    """Load grading_results from JSON cache file. Returns [] on any error."""
    try:
        if _GRADING_CACHE_PATH.exists():
            with open(_GRADING_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []
# ??????????????????????????????????????????????????????????????????????????


def run_mcp_session(server_script: str, calls: list) -> list:
    """Run a sequence of MCP tool calls within one MCP session.

    `calls` is a list of tuples: (tool_name, arguments_dict)
    Returns list of raw text responses (string) in same order.
    """

    async def _session():
        server_path = Path(server_script)
        if not server_path.exists():
            return [json.dumps({"success": False, "error": f"Server script not found: {server_script}"}, ensure_ascii=False)] * len(calls)

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_path)],
            env=os.environ.copy(),
        )

        results = []
        try:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    for tool_name, args in calls:
                        resp = await session.call_tool(tool_name, arguments=args)
                        try:
                            text = resp.content[0].text
                        except Exception:
                            try:
                                text = resp[0].text
                            except Exception:
                                text = str(resp)
                        results.append(text)
        except Exception as e:
            return [json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)] * len(calls)

        return results

    try:
        return asyncio.run(_session())
    except RuntimeError:
        import nest_asyncio
        nest_asyncio.apply()
        return asyncio.run(_session())


class MCPWorker:
    """Background thread that maintains a persistent MCP stdio client and services requests.

    Requests are simple dicts placed onto `self.queue` with the following keys:
      - tool: tool name string (or '__PING__' for ping)
      - args: arguments dict or None
      - event: threading.Event() that will be set when result is ready
      - result: filled by worker with response string
    """

    def __init__(self, server_script: str):
        self.server_script = server_script
        self.queue: "queue.Queue[dict]" = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.log: "deque[str]" = deque(maxlen=1000)
        self._log_lock = threading.Lock()

    def _log(self, msg: str):
        t = datetime.utcnow().isoformat() + "Z"
        entry = f"{t} - {msg}"
        with self._log_lock:
            try:
                self.log.append(entry)
            except Exception:
                pass

    def get_logs(self, n: int = 200) -> list:
        with self._log_lock:
            return list(self.log)[-n:]

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()
        self._log("MCPWorker.start() called")

    def stop(self, timeout: float = 5.0):
        self._stop_event.set()
        # wake the queue
        try:
            self.queue.put_nowait({"tool": "__STOP__", "args": None, "event": threading.Event()})
        except Exception:
            pass
        if self._thread:
            self._thread.join(timeout)
        self._log("MCPWorker.stop() called")

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def call(self, tool: str, args: dict | None, timeout: float = 1000.0) -> str:
        ev = threading.Event()
        req = {"tool": tool, "args": args, "event": ev, "result": None}
        self.queue.put(req)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if ev.wait(timeout=1.0):
                break
            # Worker thread died while we were waiting — fail fast
            if not self.is_alive():
                req["result"] = json.dumps(
                    {"success": False,
                     "error": "MCP worker thread died unexpectedly"},
                    ensure_ascii=False,
                )
                break
        else:
            if req["result"] is None:
                req["result"] = json.dumps(
                    {"success": False,
                     "error": f"MCP tool '{tool}' timed out after {timeout}s"},
                    ensure_ascii=False,
                )
        return req.get("result")

    def _thread_main(self):
        try:
            asyncio.run(self._main_loop())
        except Exception:
            try:
                self._log(f"_thread_main exception: {sys.exc_info()[0]}")
            except Exception:
                pass
            return

    async def _main_loop(self):
        server_path = Path(self.server_script)
        if not server_path.exists():
            # put a sentinel failure for any queued requests
            while not self.queue.empty():
                try:
                    req = self.queue.get_nowait()
                    req["result"] = json.dumps({"success": False, "error": f"Server script not found: {self.server_script}"}, ensure_ascii=False)
                    req["event"].set()
                except queue.Empty:
                    break
            return

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_path)],
            env=os.environ.copy(),
        )

        try:
            self._log(f"Server script found: {self.server_script}")

            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()

                    while not self._stop_event.is_set():
                        # block waiting for next request using a thread-friendly call
                        try:
                            req = await asyncio.to_thread(self.queue.get)
                        except Exception:
                            continue

                        if not isinstance(req, dict):
                            continue

                        tool = req.get("tool")
                        args = req.get("args")

                        if tool == "__STOP__":
                            req["result"] = json.dumps({"success": True, "stopped": True})
                            req["event"].set()
                            break

                        try:
                            if tool == "__PING__":
                                r = await session.send_ping()
                                out = json.dumps({"success": True, "pong": True})
                            else:
                                resp = await session.call_tool(tool, arguments=args)
                                try:
                                    out = resp.content[0].text
                                except Exception:
                                    try:
                                        out = resp[0].text
                                    except Exception:
                                        out = str(resp)
                        except Exception as e:
                            err_str = str(e)
                            if not err_str:
                                # Connection error with empty message (e.g. anyio.EndOfStream)
                                # — server subprocess has died.
                                # Break so the thread actually dies → is_alive() returns False
                                # → auto-restart logic in tab_grading.py triggers.
                                self._log(
                                    "Connection error (empty exception) — "
                                    "server died. Breaking main loop."
                                )
                                req["result"] = json.dumps(
                                    {"success": False,
                                     "error": "MCP server connection lost"},
                                    ensure_ascii=False,
                                )
                                try:
                                    req["event"].set()
                                except Exception:
                                    pass
                                break
                            out = json.dumps(
                                {"success": False, "error": err_str},
                                ensure_ascii=False,
                            )

                        req["result"] = out
                        try:
                            req["event"].set()
                        except Exception:
                            pass

        except Exception:
            # if process failed to start, mark queued requests as failed
            while not self.queue.empty():
                try:
                    req = self.queue.get_nowait()
                    req["result"] = json.dumps({"success": False, "error": "Failed to start MCP server/process"}, ensure_ascii=False)
                    req["event"].set()
                except queue.Empty:
                    break


def run_mcp_calls_with_worker(server_script: str, calls: list) -> list:
    """If a persistent worker exists in session_state, use it to execute calls sequentially."""
    results = []
    worker: MCPWorker | None = st.session_state.get("mcp_worker")
    # ensure a place to store global mcp logs when worker is not available
    if 'mcp_global_log' not in st.session_state:
        st.session_state.mcp_global_log = []

    if not worker or not worker.is_alive():
        msg = f"Fallback to transient MCP session for {len(calls)} calls"
        try:
            st.session_state.mcp_global_log.append(datetime.utcnow().isoformat() + "Z - " + msg)
        except Exception:
            pass
        # fallback to spawning per-action sessions
        results = run_mcp_session(server_script, calls)
        try:
            st.session_state.mcp_global_log.append(datetime.utcnow().isoformat() + "Z - transient session finished")
        except Exception:
            pass
        return results

    for tool_name, args in calls:
        try:
            st.session_state.mcp_global_log.append(datetime.utcnow().isoformat() + "Z - queuing tool: " + str(tool_name))
        except Exception:
            pass
        res = worker.call(tool_name, args)
        try:
            st.session_state.mcp_global_log.append(datetime.utcnow().isoformat() + "Z - result for: " + str(tool_name) + " -> " + (str(res)[:1000]))
        except Exception:
            pass
        results.append(res)

    return results


st.set_page_config(
    page_title="OCR Grading System (MCP)",
    page_icon="🎓",
    layout="wide"
)

# Initialize local visualization OCR (we still use local visualize_ocr)
# Helper to force reload UnifiedOCR module for development
try:
    import unified_ocr
    import importlib
    importlib.reload(unified_ocr)
    from unified_ocr import UnifiedOCR
except ImportError:
    pass

# Initialize output visualizer only once (avoid re-initializing PaddleOCR on every rerun)
if 'ocr_vis' not in st.session_state:
    st.session_state.ocr_vis = UnifiedOCR()

if 'db' not in st.session_state:
    st.session_state.db = DatabaseManager("mcp_grading_system.db")

# Load persisted grading results on every cold start (F5 / new session)
if 'grading_results' not in st.session_state:
    st.session_state.grading_results = _load_grading_cache()


def save_uploaded_file(uploaded_file, subfolder="temp"):
    save_dir = Path(subfolder)
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(file_path)


# ============================================================================
# Custom CSS for Enhanced UI
# ============================================================================
st.markdown("""
<style>
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Header styling */
    h1 {
        color: #1f77b4;
        font-weight: 700;
        padding-bottom: 1rem;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    
    h2 {
        color: #2c3e50;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    
    h3 {
        color: #34495e;
        font-weight: 500;
        margin-top: 1rem;
    }
    
    /* Metric card styling */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    [data-testid="stMetric"] label {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
    }
    
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    [data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #ffffff !important;
        font-weight: 600 !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
    }
    
    /* Ensure all metric content is white */
    [data-testid="stMetric"] * {
        color: #ffffff !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff !important;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        color: #ffffff !important;
    }
    
    /* Disabled button */
    .stButton > button:disabled {
        background: #cccccc;
        color: #666666 !important;
    }
    
    /* Download button specific styling */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff !important;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
    }
    
    .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        color: #ffffff !important;
    }
    
    /* Ensure all button text is white */
    .stButton > button *, .stDownloadButton > button * {
        color: #ffffff !important;
    }
    
    /* File uploader styling */
    [data-testid="stFileUploader"] {
        border: 2px dashed #667eea;
        border-radius: 10px;
        padding: 1.5rem;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        border-radius: 8px;
        font-weight: 600;
        color: #2c3e50;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        padding: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s ease;
        color: #2c3e50;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
    }
    
    /* Data editor styling */
    [data-testid="stDataFrameResizable"] {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    /* Success/Info/Warning/Error message styling */
    .stSuccess, .stInfo, .stWarning, .stError {
        border-radius: 8px;
        padding: 1rem;
        border-left: 4px solid;
        font-weight: 500;
    }
    
    /* Ensure selectbox and input labels are visible */
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stTextInput label {
        font-weight: 600 !important;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: transparent;
    }
    
    [data-testid="stSidebar"] .stSelectbox, 
    [data-testid="stSidebar"] .stTextInput {
        border-radius: 8px;
    }
    
    /* Divider styling */
    hr {
        margin: 2rem 0;
        border: none;
        border-top: 2px solid #e9ecef;
    }
    
    /* Plotly chart containers */
    .js-plotly-plot {
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

st.title("🎓 Auto Grading System")

# Sidebar
st.sidebar.title("⚙️ Configuration")
st.sidebar.markdown("---")

grading_model = st.sidebar.text_input("🤖 Model", value=config.OLLAMA_MODEL, help="Model used for AI grading (e.g. qwen/qwen-2.5-7b-instruct for OpenRouter, qwen2.5:14b for local Ollama)")

# --- Chandra (Colab) URL ---
_COLAB_URL_CONF = Path(__file__).parent / "chandra_url.conf"

def _read_colab_url_conf() -> str:
    try:
        if _COLAB_URL_CONF.exists():
            v = _COLAB_URL_CONF.read_text(encoding="utf-8").strip()
            if v:
                return v
    except Exception:
        pass
    return "https://officer-lasting-round-brush.trycloudflare.com/ocr"

_default_colab_url = _read_colab_url_conf()
chandra_url_input = st.sidebar.text_input(
    "🌐 Chandra Colab URL",
    value=_default_colab_url,
    placeholder="https://xxxx.trycloudflare.com/ocr",
    help="Cloudflare tunnel URL of your Colab OCR server. Update here after every Colab restart — no code change needed."
)
_url_stripped = chandra_url_input.strip()
if _url_stripped and _url_stripped != _default_colab_url:
    try:
        _COLAB_URL_CONF.write_text(_url_stripped, encoding="utf-8")
    except Exception:
        pass
st.sidebar.markdown("")
# ---------------------------

tab1, tab2, tab3 = st.tabs(["📚 Manage Official Answers", "🎓 Grade Student Answers", "📊 Dashboard"])

server_default = Path(__file__).parent / "ocr_mcp_server.py"
server_script = st.sidebar.text_input("MCP Server Script", value=str(server_default))

# Auto-start persistent MCP worker on app load (no manual stop)
if 'mcp_worker' not in st.session_state or not st.session_state.mcp_worker or not st.session_state.mcp_worker.is_alive():
    try:
        w = MCPWorker(server_script)
        w.start()
        # small sleep to allow thread to begin
        time.sleep(0.1)
        st.session_state.mcp_worker = w
        # record if worker failed quickly
        if not w.is_alive():
            st.session_state.mcp_worker_error = "Worker thread did not start"
        else:
            st.session_state.pop('mcp_worker_error', None)
    except Exception as e:
        st.session_state.mcp_worker = None
        st.session_state.mcp_worker_error = str(e)

worker_running = st.session_state.mcp_worker is not None and st.session_state.mcp_worker.is_alive()
check_mark = '✅'
cross_mark = '❌'
st.sidebar.markdown(f"""
<div style='padding: 0.75rem; background-color: {'#d4edda' if worker_running else '#f8d7da'}; 
            border-radius: 8px; border-left: 4px solid {'#28a745' if worker_running else '#dc3545'};
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
    <strong style='color: {'#155724' if worker_running else '#721c24'}; font-size: 1rem;'>🔧 Worker Status:</strong> 
    <span style='color: {'#155724' if worker_running else '#721c24'}; font-weight: 600; font-size: 0.95rem;'>
        {check_mark + ' Running' if worker_running else cross_mark + ' Stopped'}
    </span>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("")

# Ping helper for transient sessions
def run_mcp_ping_once(server_script: str) -> tuple[bool, str]:
    async def _ping():
        server_path = Path(server_script)
        if not server_path.exists():
            return False, f"Server script not found: {server_script}"

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_path)],
            env=os.environ.copy(),
        )
        try:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    await session.send_ping()
                    return True, "pong"
        except Exception as e:
            return False, str(e)

    try:
        res = asyncio.run(_ping())
    except RuntimeError:
        import nest_asyncio
        nest_asyncio.apply()
        res = asyncio.run(_ping())
    return res

# Sidebar Ping test
st.sidebar.markdown("")
if st.sidebar.button("🔌 Test MCP Connection", use_container_width=True):
    w = st.session_state.get('mcp_worker')
    if w and w.is_alive():
        try:
            pong = w.call("__PING__", None)
            st.sidebar.success(f"Worker ping response: {pong}")
        except Exception as e:
            st.sidebar.error(f"Worker ping failed: {e}")
    else:
        ok, msg = run_mcp_ping_once(server_script)
        if ok:
            st.sidebar.success("Transient ping OK")
        else:
            st.sidebar.error(f"Ping failed: {msg}")

# --- Excel Export Settings ---
st.sidebar.divider()
st.sidebar.subheader("📁 Export Settings")
excel_export_path = st.sidebar.text_input(
    "📄 Export File Path", 
    value="grading_summary_export.xlsx",
    help="Path to save the grading summary (will create or append)"
)
# -----------------------------

# --- Clear Grading Results ---
st.sidebar.divider()
_n_cached = len(st.session_state.get('grading_results', []))
if st.sidebar.button(
    f"🗑️ Clear Grading Results ({_n_cached})",
    use_container_width=True,
    disabled=(_n_cached == 0),
    help="Remove all grading results from memory and cache"
):
    st.session_state.grading_results = []
    st.session_state.detail_student_idx = None
    _save_grading_cache([])
    st.rerun()
# -----------------------------

# Sidebar log viewer & diagnostics (last 200 lines)
st.sidebar.markdown("")
try:
    with st.sidebar.expander("📋 Server Logs & Diagnostics"):
        # show any quick worker errors
        werr = st.session_state.get('mcp_worker_error')
        if werr:
            st.error(f"Worker error: {werr}")

        w = st.session_state.get('mcp_worker')
        combined_lines: list[str] = []
        # worker instance logs
        if w:
            try:
                lines = w.get_logs(200)
            except Exception:
                lines = []
            if lines:
                combined_lines.extend(lines)

        # global log messages from run_mcp_calls_with_worker
        try:
            gl = st.session_state.get('mcp_global_log') or []
        except Exception:
            gl = []
        if gl:
            combined_lines.extend(gl)

        # UI controls: prioritize debug, set truncate length
        prioritize_debug = st.checkbox("Prioritize debug messages first", value=False)
        max_chars = st.number_input("Truncate long log entries to (chars)", min_value=100, max_value=5000, value=400, step=100)

        # convert leading UTC ISO timestamps (e.g. 2025-12-29T10:12:55.708116Z - ...) to Hong Kong local time
        from datetime import datetime, timezone, timedelta

        def _convert_utc_iso_to_hk(line: str) -> str:
            try:
                parts = line.split(" - ", 1)
                if len(parts) != 2:
                    return line
                ts, rest = parts[0], parts[1]
                # expect trailing Z for UTC
                if ts.endswith("Z"):
                    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    hk = dt.astimezone(timezone(timedelta(hours=8)))
                    # format with microseconds
                    ts_hk = hk.strftime("%Y-%m-%d %H:%M")
                    return f"{ts_hk} - {rest}"
                else:
                    return line
            except Exception:
                return line

        # classify debug-like lines (simple heuristic)
        def is_debug_line(s: str) -> bool:
            sl = s.lower()
            return "debug" in sl or "trace" in sl or "stack" in sl or "dump" in sl or ("error" in sl and "trace" in sl)

        # convert all timestamps to HKT for display
        try:
            combined_lines = [_convert_utc_iso_to_hk(l) for l in combined_lines]
        except Exception:
            pass

        if combined_lines:
            # optionally reorder to put debug-like lines first
            ordered = combined_lines[::-1]  # most recent first
            if prioritize_debug:
                debug_lines = [l for l in ordered if is_debug_line(l)]
                other_lines = [l for l in ordered if not is_debug_line(l)]
                ordered = debug_lines + other_lines

            # prepare truncated preview and index mapping for expand
            previews = []
            for i, line in enumerate(ordered):
                if len(line) > max_chars:
                    previews.append((i, line[:max_chars] + "..."))
                else:
                    previews.append((i, line))

            # show a compact text area of previews (full-entry select hidden)
            st.text_area("Logs (compact view)", value="\n".join([p[1] for p in previews]), height=240)
        else:
            st.write("No logs available from worker instance or global log")

        # debug dump button
        if st.button("Dump session_state (debug)"):
            safe_keys = [k for k in st.session_state.keys() if len(str(k)) < 200]
            dbg = {k: (str(st.session_state[k])[:1000] + '...' if len(str(st.session_state[k])) > 1000 else str(st.session_state[k])) for k in safe_keys}
            st.json(dbg)
except Exception:
    pass


# Ensure worker is stopped on interpreter exit or SIGINT/SIGTERM
def _shutdown_worker():
    try:
        w = st.session_state.get("mcp_worker")
        if w:
            try:
                w._log("shutdown hook triggered")
            except Exception:
                pass
            try:
                w.stop()
            except Exception:
                pass
            try:
                st.session_state.mcp_worker = None
            except Exception:
                pass
    except Exception:
        pass

def _sig_handler(signum, frame):
    _shutdown_worker()
    try:
        sys.exit(0)
    except Exception:
        pass

try:
    atexit.register(_shutdown_worker)
    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
except Exception:
    # some environments (Streamlit internals) may restrict signal handling
    pass

# Tab 1: Official Answers
with tab1:
    render_tab_official(server_script)
# Tab 2: Student Answers
with tab2:
    render_tab_grading(server_script, grading_model, excel_export_path)
# Tab 3: Dashboard
with tab3:
    render_tab_dashboard()
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='padding: 1.2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            border-radius: 10px; text-align: center; box-shadow: 0 4px 8px rgba(0,0,0,0.2);'>
    <strong style='color: #ffffff; font-size: 1.1rem; text-shadow: 0 2px 4px rgba(0,0,0,0.3);'>ℹ️ System Info</strong><br>
    <small style='color: #ffffff; font-size: 0.9rem; text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
        Persistent background worker active<br>
        for MCP communication
    </small>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("")
st.sidebar.caption("© 2026 Auto Grading System v2.0")
