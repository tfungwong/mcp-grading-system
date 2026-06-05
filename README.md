# PWM5_2025_WongTszFungVictor

## An MCP Server for Handwritten Quizzes/Assignments
- Supervisor: Dr PANG Wai Man Raymond 
- Student: Wong Tsz Fung Victor 24028619d
- PolyU

## Objective
- **Objective**: Reduce grading workload for handwritten answers with consistent and traceable scoring
- **Problem**: Evaluating handwritten answers is time-consuming; collecting feedback is difficult
- **Impact**:
  - Shorter grading time and lower workload
  - Faster exports of grades and feedback
  - AI-powered consistency across multiple graders

## Demo Video
📹 **[Watch System Demo on YouTube](https://youtu.be/ZPRpydO-DcQ)**

A complete walkthrough of the MCP grading system, including OCR processing, AI grading, and result export.

## System Architecture

### Core Components
1. **MCP Server** (`ocr_mcp_server.py`)
   - Provides OCR and grading tools via Model Context Protocol
   - Handles student submission processing and batch grading
   - Manages background job status tracking

2. **Web Interface** (`web_app_mcp.py`)
   - Streamlit-based dashboard with three main tabs:
     - **Dashboard**: System status, statistics, and recent submissions
     - **Grading**: Student answer OCR, AI grading, and feedback generation
     - **Official Answers**: Upload and manage official answer keys with sub-part marking

3. **Database Layer** (`db_manager.py`, `database_schema.sql`)
   - SQLite database for persistent storage
   - Tables: `official_answers`, `questions`, `sub_marks`, `student_submissions`, `student_answers`
   - Full audit trail with timestamps

4. **OCR & Parsing**
   - `unified_answer_parser.py`: Dual-mode parser (Vision LLM or OCR+AI)
   - `parse_answers_with_ai.py`: LLM-based answer extraction

5. **AI Grading Engine**
   - Configurable LLM models via Ollama (Qwen2.5:14b)
   - Sub-part score parsing and aggregation
   - Grading cache for performance optimization

### Key Features
- **Batch Processing**: Concurrent grading with job tracking
- **OCR Error Tolerance**: Semantic-based grading reduces impact of OCR mistakes
- **Excel Export**: Automated grade sheet generation
- **PDF Annotation**: Visual feedback on student submissions

## Technology Stack
- **Python 3.11+**
- **MCP Python SDK** - Model Context Protocol server/client
- **Streamlit** - Web interface
- **Ollama** - Local LLM inference (Qwen2.5:14b recommended)
- **SQLite** - Embedded database
- **OpenCV** - Image preprocessing
- **PyMuPDF (fitz)** - PDF processing
- **pandas** - Data export

## Configuration
Edit `config.py` to customize:
- **LLM Model**: `OLLAMA_MODEL = "qwen2.5:14b"`
- **Temperature**: `GRADING_TEMPERATURE = 0.1` (low for consistency)

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Start Ollama (ensure model is pulled)
ollama pull qwen2.5:14b

# Launch web interface
streamlit run web_app_mcp.py
```

## Workflow
1. Upload official answer PDF → Parse with Vision LLM
2. Upload student submission → OCR text extraction
3. AI grades each question against official answer
4. Review feedback and adjust scores
5. Export to Excel grade sheet

## Update History

### 2026-04-10
- Full MCP grading system implementation
- Three-tab Streamlit web interface
- Dual-mode answer parser (Vision LLM + OCR+AI)
- Multi-model support (Qwen2.5, DeepSeek-R1)
- Database schema for official answers with sub-part marking
- Grading cache and batch processing
- Excel export and PDF annotation

### 2025-11-24
- [OCR preprocessing comparison](./Handwrittern_OCR/comparison_img_pre_processing) - Analysis of 8 candidate methods
- LLM agent: DeepSeek-R1:14b via Ollama
- [First phase sample](./MCP/MCP_first_phase_sample.md) - Complete workflow demonstration
- Official answers stored in SQLite
