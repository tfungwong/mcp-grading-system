"""
grading_cache.py – Persist grading_results across Streamlit page refreshes.
Uses a JSON sidecar file next to web_app_mcp.py.
"""
import json
from pathlib import Path

_GRADING_CACHE_PATH = Path(__file__).parent / "grading_results_cache.json"


def save_grading_cache(results: list) -> None:
    """Persist the grading_results list to disk."""
    try:
        with open(_GRADING_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, default=str)
    except Exception:
        pass  # non-critical — never crash the UI


def load_grading_cache() -> list:
    """Load grading_results from disk cache. Returns [] on any error."""
    try:
        if _GRADING_CACHE_PATH.exists():
            with open(_GRADING_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []
