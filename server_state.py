"""
server_state.py – Shared mutable state for the MCP server handlers.

Imported by server_ocr_tools, server_grading_tools, server_db_tools and
ocr_mcp_server itself.  All modules share the *same* dict/object instances
via Python's normal module import caching.
"""
from typing import Dict, Any
from pathlib import Path

# ── Runtime state ─────────────────────────────────────────────────────────

# In-memory job table  {job_id: job_dict}
jobs: Dict[str, Dict[str, Any]] = {}

# Lazily initialised singletons (set once at server startup)
ocr_instance = None       # UnifiedOCR
answer_parser = None      # UnifiedAnswerParser

# ── Helpers ───────────────────────────────────────────────────────────────

DB_PATH = str(Path(__file__).parent / "mcp_grading_system.db")
