# Grading System Configuration

# LLM Settings
# --- Local Ollama ---
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_API_KEY  = ""
OLLAMA_MODEL    = "qwen2.5:14b"

# Available models (based on your installation):
# - qwen2.5:14b (Recommended)
# - deepseek-r1:14b (Strong reasoning)
# - huihui_ai/qwen2.5-1m-abliterated:7b (Fast)

# Grading Settings
GRADING_TEMPERATURE = 0.1  # Low temperature ensures grading consistency
MAX_TOKENS = 1000

# Prompt Mode - Choose grading style
# Options: 'standard', 'strict', 'lenient', 'ocr_tolerant', 'semantic_lenient', 'detailed', 'concept_based'
# 'semantic_lenient': For short answers - meaning over form, highly tolerant of typos/OCR errors ⭐
GRADING_PROMPT_MODE = 'semantic_lenient'  # NEW: Meaning-based grading for short answers

# Database Settings
DATABASE_PATH = "grading_system.db"

# OCR Settings
# Use layout-preserving OCR for better structure retention
# Useful for official answers with complex formatting
USE_LAYOUT_PRESERVING_OCR = True  # Set to True to preserve text layout structure
SEPARATE_SCORES_FROM_CONTENT = True  # Automatically separate score markers from content

# Batch Grading Settings
CONCURRENT_GRADING = 1  # Number of questions graded concurrently (recommended 1-3)
