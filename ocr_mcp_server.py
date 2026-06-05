#!/usr/bin/env python3
"""
OCR MCP Server
Provides OCR related MCP tools
"""
import asyncio
import json
import uuid
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from mcp.server import Server
from mcp.types import Tool, TextContent
from mcp.server.stdio import stdio_server

# Set MCP Silent Mode Env Var
os.environ["MCP_SILENT_MODE"] = "true"

# Import Unified OCR and Answer Parser
import sys
sys.path.append(str(Path(__file__).parent))
from unified_ocr import UnifiedOCR
from unified_answer_parser import UnifiedAnswerParser
from store_parsed_answers import query_official_answers
from grading_prompts import get_grading_prompt, get_user_prompt
from config import OLLAMA_MODEL, GRADING_TEMPERATURE
from question_number_utils import normalize_question_number, build_normalized_map

# Load .env (optional) for local configuration (AZURE_OPENAI_API_KEY, etc.)
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=False)
except Exception:
    pass
import requests
import httpx

# Global Variables: Job Status Tracking
jobs: Dict[str, Dict[str, Any]] = {}
ocr_instance = UnifiedOCR()
answer_parser = UnifiedAnswerParser()

# Wire shared-state module 
import server_state as _server_state
_server_state.ocr_instance  = ocr_instance
_server_state.answer_parser = answer_parser
# Note: _server_state.jobs is managed exclusively by server_ocr_tools via server_state.jobs

# Create MCP Server
app = Server("ocr-server")

def _print(*args, **kwargs):
    """Print to stderr to avoid interfering with MCP protocol on stdout"""
    print(*args, file=sys.stderr, **kwargs)

# LLM Grading Functions

def _llm_headers() -> dict:
    """Build Authorization header if an API key is configured."""
    from config import OLLAMA_API_KEY
    key = OLLAMA_API_KEY.strip() if OLLAMA_API_KEY else ""
    return {"Authorization": f"Bearer {key}"} if key else {}

async def call_ollama(prompt: str, system_prompt: str = None, 
                     model: str = OLLAMA_MODEL) -> str:

    from config import OLLAMA_BASE_URL
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": GRADING_TEMPERATURE,
        "max_tokens": 1000,
        "stream": False,
    }

    max_retries = 3
    async with httpx.AsyncClient(timeout=120.0) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(url, json=payload, headers=_llm_headers())
                if response.status_code >= 400:
                    body = response.text[:500]
                    _print(f"[ERR] LLM API {response.status_code}: {body}")
                    response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except httpx.TimeoutException:
                if attempt < max_retries - 1:
                    print(f"[WARN] LLM timeout. Retrying ({attempt+1}/{max_retries})...")
                    continue
                return f"Error: LLM response timeout (>120s). The model may be too slow."
            except httpx.HTTPStatusError as e:
                body = e.response.text[:500] if hasattr(e, 'response') else str(e)
                if attempt < max_retries - 1:
                    print(f"[WARN] LLM HTTP error: {body}. Retrying ({attempt+1}/{max_retries})...")
                    continue
                return f"Error calling LLM ({e.response.status_code}): {body}"
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"[WARN] LLM error: {e}. Retrying ({attempt+1}/{max_retries})...")
                    continue
                return f"Error calling LLM: {str(e)}"


async def grade_with_ollama(student_answer: str, official_answer: str, 
                           question_number: str, max_marks: int, 
                           model: str = None, prompt_mode: str = 'ocr_tolerant') -> Dict:
    """
    Grade a student answer using Ollama LLM (from 1123)
    
    Args:
        student_answer: Student's answer
        official_answer: Official answer
        question_number: Question number
        max_marks: Maximum marks
        model: Ollama model name
        prompt_mode: Grading mode ('standard', 'strict', 'lenient', 'ocr_tolerant')
    
    Returns: {score, feedback, reasoning}
    """
    if model is None:
        model = OLLAMA_MODEL
    
    # Use configurable system prompt
    system_prompt = get_grading_prompt(prompt_mode)
    
    # Generate user prompt
    prompt = get_user_prompt(question_number, max_marks, official_answer, student_answer)

    # DEBUG: Print full prompt
    _print(f"\n[DEBUG] --- Grading Prompt for {question_number} ---")
    _print(f"System: {system_prompt[:100]}...")
    _print(f"User Prompt:\n{prompt}")
    _print(f"----------------------------------------------\n")
    
    response = await call_ollama(prompt, system_prompt, model=model)
    
    # Try to parse JSON response
    try:
        # Extract JSON from response (sometimes LLM adds extra text)
        start = response.find('{')
        end = response.rfind('}') + 1
        if start >= 0 and end > start:
            json_str = response[start:end]
            result = json.loads(json_str)
            
            # Validate score is within range
            score = float(result.get('score', 0))
            score = max(0, min(score, max_marks))
            result['score'] = score
            
            return result
        else:
            # No JSON found - return error with first 500 chars of response
            return {
                "score": 0,
                "feedback": f"Error: Could not find JSON in response. Response preview: {response[:500]}",
                "reasoning": response[:2000]  # Show more of the response
            }
    except json.JSONDecodeError as e:
        return {
            "score": 0,
            "feedback": f"Error: Invalid JSON in LLM response - {str(e)}",
            "reasoning": response[:2000]
        }


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List all available OCR tools"""
    return [
        Tool(
            name="ocr_submit",
            description="Upload PDF and start OCR job. Supports 3 modes: official (Azure Vision), official-paddle (PaddleOCR no preprocess), handwritten (PaddleOCR+preprocess)",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to PDF file"
                    },
                    "ocr_type": {
                        "type": "string",
                        "enum": ["official", "official-paddle", "handwritten", "chandra"],
                        "description": "OCR Mode: official (Azure Vision API), official-paddle (PaddleOCR raw), handwritten (PaddleOCR+preprocess), chandra (Qwen2-VL Colab)",
                        "default": "official"
                    },
                    "page_num": {
                        "type": "integer",
                        "description": "Page number to process (0-based)",
                        "default": 0
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Additional metadata (e.g. submission_id, assignment_id)",
                        "additionalProperties": True
                    }
                },
                "required": ["file_path"]
            }
        ),
        Tool(
            name="get_job_status",
            description="Query OCR job status and progress",
            inputSchema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job ID (returned by ocr_submit)"
                    }
                },
                "required": ["job_id"]
            }
        ),
        Tool(
            name="get_ocr_result",
            description="Get completed OCR job result text",
            inputSchema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Job ID"
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "json"],
                        "description": "Return format: text (plain text) or json (structured data)",
                        "default": "text"
                    }
                },
                "required": ["job_id"]
            }
        ),
        Tool(
            name="list_ocr_jobs",
            description="List all OCR jobs and their status",
            inputSchema={
                "type": "object",
                "properties": {
                    "status_filter": {
                        "type": "string",
                        "enum": ["all", "pending", "processing", "completed", "failed"],
                        "description": "Filter job status",
                        "default": "all"
                    }
                }
            }
        ),
        Tool(
            name="batch_ocr_submit",
            description="Batch submit multi-page PDF for OCR processing",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "PDF file path"
                    },
                    "ocr_type": {
                        "type": "string",
                        "enum": ["official", "official-paddle", "handwritten", "chandra"],
                        "default": "official"
                    },
                    "page_range": {
                        "type": "string",
                        "description": "Page range, e.g., '0-5' or 'all'",
                        "default": "all"
                    },
                    "metadata": {
                        "type": "object",
                        "additionalProperties": True
                    }
                },
                "required": ["file_path"]
            }
        ),
        Tool(
            name="parse_answer_sheet",
            description="Parse official answer PDF, using OCR+AI to automatically extract structured answers (including question number, marks, answer content)",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to official answer PDF"
                    },
                    "exam_id": {
                        "type": "string",
                        "description": "Exam unique identifier (e.g., 'COMP3211_2024_Quiz')",
                        "default": "exam"
                    },
                    "method": {
                        "type": "string",
                        "enum": ["vision_llm", "ocr_parser", "vllm_parser", "chandra"],
                        "description": "Parsing method: vision_llm (Azure GPT-4 Vision) / ocr_parser (PaddleOCR + DeepSeek, local) / vllm_parser (PaddleOCR + vLLM endpoint)",
                        "default": "chandra"
                    },
                    "ocr_type": {
                        "type": "string",
                        "enum": ["official-paddle", "handwritten"],
                        "description": "OCR type (for ocr_parser)",
                        "default": "handwritten"
                    }
                },
                "required": ["file_path"]
            }
        ),
        Tool(
            name="parse_answer_sheet_page",
            description="[ASYNC] Parse a single page of answer PDF, using OCR+AI to automatically extract structured answers. Returns a job_id.",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute path to answer PDF"
                    },
                    "page_num": {
                        "type": "integer",
                        "description": "Page number (0-based)",
                        "default": 0
                    },
                    "exam_id": {
                        "type": "string",
                        "description": "Exam unique identifier",
                        "default": "exam"
                    },
                    "method": {
                        "type": "string",
                        "enum": ["vision_llm", "ocr_parser", "vllm_parser", "chandra"],
                        "description": "Parsing method",
                        "default": "chandra"
                    },
                    "ocr_type": {
                        "type": "string",
                        "enum": ["official-paddle", "handwritten", "chandra"],
                        "description": "OCR type",
                        "default": "handwritten"
                    }
                },
                "required": ["file_path", "page_num"]
            }
        ),
        Tool(
            name="get_job_result",
            description="Get the status and result of a job (e.g., from parse_answer_sheet_page).",
            inputSchema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "The job ID to check."
                    }
                },
                "required": ["job_id"]
            }
        ),
        Tool(
            name="grade_student_answer",
            description="Grade a single student answer, comparing with official answer for marks and feedback",
            inputSchema={
                "type": "object",
                "properties": {
                    "exam_id": {
                        "type": "string",
                        "description": "Exam ID (requires official answer in database)"
                    },
                    "question_number": {
                        "type": "string",
                        "description": "Question number (e.g., 'Q1', 'Question 1')"
                    },
                    "student_answer": {
                        "type": "string",
                        "description": "Student answer text"
                    },
                    "grading_mode": {
                        "type": "string",
                        "enum": ["strict", "standard", "lenient", "semantic_lenient"],
                        "description": "Grading mode: strict, standard, lenient, semantic_lenient",
                        "default": "semantic_lenient"
                    },
                    "model": {
                        "type": "string",
                        "description": f"AI model to use (e.g., '{OLLAMA_MODEL}')",
                        "default": OLLAMA_MODEL
                    }
                },
                "required": ["exam_id", "question_number", "student_answer"]
            }
        ),
        Tool(
            name="batch_grade_exam",
            description="[ASYNC] Submit a batch grading job for all questions in an exam. Returns a job_id immediately. Poll get_job_result with the job_id to retrieve results.",
            inputSchema={
                "type": "object",
                "properties": {
                    "exam_id": {
                        "type": "string",
                        "description": "Exam ID"
                    },
                    "student_answers": {
                        "type": "object",
                        "description": "Student answers dictionary, format: {'Q1': {'answer_text': '...', 'sub_answers': [...]}}; sub_answers optional, contains sub-question answers",
                        "additionalProperties": {
                            "oneOf": [
                                {"type": "string"},
                                {
                                    "type": "object",
                                    "properties": {
                                        "answer_text": {"type": "string"},
                                        "sub_answers": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "sub_number": {"type": "string"},
                                                    "answer_text": {"type": "string"}
                                                }
                                            }
                                        }
                                    }
                                }
                            ]
                        }
                    },
                    "grading_mode": {
                        "type": "string",
                        "enum": ["strict", "standard", "lenient", "semantic_lenient", "ocr_tolerant"],
                        "default": "ocr_tolerant"
                    },
                    "model": {
                        "type": "string",
                        "default": OLLAMA_MODEL
                    }
                },
                "required": ["exam_id", "student_answers"]
            }
        ),
        Tool(
            name="get_official_answer",
            description="Query official answer from database",
            inputSchema={
                "type": "object",
                "properties": {
                    "exam_id": {
                        "type": "string",
                        "description": "Exam ID"
                    }
                },
                "required": ["exam_id"]
            }
        ),
        Tool(
            name="update_official_answer",
            description="Modify official answer in database (update answer/marks/sub-marks for a question)",
            inputSchema={
                "type": "object",
                "properties": {
                    "exam_id": {
                        "type": "string",
                        "description": "Exam ID"
                    },
                    "question_number": {
                        "type": "string",
                        "description": "Question number (must match exactly with database, e.g., '1', 'Q1', '1(a)')"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["replace", "append", "prepend", "remove"],
                        "default": "replace",
                        "description": "Update mode: replace=overwrite; append=add to end; prepend=add to start; remove=remove text segment"
                    },
                    "create": {
                        "type": "boolean",
                        "default": False,
                        "description": "Create new question if not exists (requires answer_text)"
                    },
                    "answer_text": {
                        "type": "string",
                        "description": "New official answer text (can include newlines)"
                    },
                    "remove_text": {
                        "type": "string",
                        "description": "Text segment to remove when mode=remove (simple string replacement)"
                    },
                    "total_marks": {
                        "type": "integer",
                        "description": "New total marks (optional)"
                    },
                    "sub_marks": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "New sub-question marks list (optional; overwrites existing sub_marks)"
                    }
                },
                "required": ["exam_id", "question_number"]
            }
        ),
        Tool(
            name="delete_official_question",
            description="Delete a question from official answers in database (including sub_marks)",
            inputSchema={
                "type": "object",
                "properties": {
                    "exam_id": {"type": "string", "description": "Exam ID"},
                    "question_number": {"type": "string", "description": "Question number"}
                },
                "required": ["exam_id", "question_number"]
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Handle tool calls"""
    
    if name == "ocr_submit":
        return await ocr_submit(arguments)
    elif name == "get_job_status":
        return await get_job_status(arguments)
    elif name == "get_ocr_result":
        return await get_ocr_result(arguments)
    elif name == "list_ocr_jobs":
        return await list_ocr_jobs(arguments)
    elif name == "batch_ocr_submit":
        return await batch_ocr_submit(arguments)
    elif name == "parse_answer_sheet":
        return await parse_answer_sheet(arguments)
    elif name == "parse_answer_sheet_page":
        return await parse_answer_sheet_page_start(arguments)
    elif name == "get_job_result":
        return await get_job_result(arguments)
    elif name == "grade_student_answer":
        return await grade_student_answer(arguments)
    elif name == "batch_grade_exam":
        return await batch_grade_exam_start(arguments)
    elif name == "get_official_answer":
        return await get_official_answer(arguments)
    elif name == "update_official_answer":
        return await update_official_answer(arguments)
    elif name == "delete_official_question":
        return await delete_official_question(arguments)
    else:
        raise ValueError(f"Unknown tool: {name}")


async def ocr_submit(args: Dict[str, Any]) -> list[TextContent]:
    """Submit OCR job"""
    file_path = args["file_path"]
    ocr_type = args.get("ocr_type", "official")
    page_num = args.get("page_num", 0)
    metadata = args.get("metadata", {})
    
    # Check if file exists
    if not os.path.exists(file_path):
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"File not found: {file_path}"
            }, indent=2)
        )]
    
    # Generate Job ID
    job_id = str(uuid.uuid4())
    
    # Create job record
    jobs[job_id] = {
        "job_id": job_id,
        "file_path": file_path,
        "ocr_type": ocr_type,
        "page_num": page_num,
        "metadata": metadata,
        "status": "pending",
        "progress": 0,
        "message": "Job submitted, waiting for processing",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "result": None,
        "result_path": None
    }
    
    # Run OCR asynchronously
    asyncio.create_task(process_ocr_job(job_id))
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "success": True,
            "job_id": job_id,
            "status": "pending",
            "message": "OCR job submitted"
        }, indent=2)
    )]


async def process_ocr_job(job_id: str):
    """Process OCR job (async)"""
    job = jobs[job_id]
    
    try:
        # Update status to processing
        job["status"] = "processing"
        job["progress"] = 10
        job["message"] = "Processing OCR..."
        job["updated_at"] = datetime.now().isoformat()
        
        # Execute OCR (run in executor to avoid blocking)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: ocr_instance.process_pdf(
                job["file_path"],
                job["ocr_type"],
                job["page_num"],
                f"ocr_results/{job_id}",
                "both",  # Output both text and json
                silent=True  # MCP mode: disable print output
            )
        )
        
        if result:
            # Success
            job["status"] = "completed"
            job["progress"] = 100
            job["message"] = "OCR completed"
            job["result"] = result.get("text") if isinstance(result, dict) else result
            job["result_json"] = result if isinstance(result, dict) else None
            job["result_path"] = f"ocr_results/{job_id}/{job['ocr_type']}_page{job['page_num']+1}_*"
        else:
            # Failed
            job["status"] = "failed"
            job["message"] = "OCR processing failed"
        
    except Exception as e:
        job["status"] = "failed"
        job["message"] = f"Error: {str(e)}"
    
    job["updated_at"] = datetime.now().isoformat()


async def get_job_status(args: Dict[str, Any]) -> list[TextContent]:
    """Get job status"""
    job_id = args["job_id"]
    
    if job_id not in jobs:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Job not found: {job_id}"
            }, indent=2)
        )]
    
    job = jobs[job_id]
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "success": True,
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "ocr_type": job["ocr_type"],
            "page_num": job["page_num"]
        }, indent=2)
    )]


async def get_ocr_result(args: Dict[str, Any]) -> list[TextContent]:
    """Get OCR result"""
    job_id = args["job_id"]
    format_type = args.get("format", "text")
    
    if job_id not in jobs:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Job not found: {job_id}"
            }, indent=2)
        )]
    
    job = jobs[job_id]
    
    if job["status"] != "completed":
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Job not completed. Current status: {job['status']}"
            }, indent=2)
        )]
    
    if format_type == "text":
        # Plain text format
        result_text = job["result"]
        if isinstance(result_text, dict):
            result_text = result_text.get("text", "")
        return [TextContent(
            type="text",
            text=result_text or ""
        )]
    else:
        # JSON format - return full OCR result object
        result_json = job.get("result_json") or job.get("result")
        if isinstance(result_json, dict):
            return [TextContent(
                type="text",
                text=json.dumps(result_json, indent=2, ensure_ascii=False)
            )]
        else:
            # If no JSON format, build a simple JSON response
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": True,
                    "job_id": job_id,
                    "ocr_result": result_json,
                    "metadata": job["metadata"],
                    "ocr_type": job["ocr_type"],
                    "page_num": job["page_num"],
                    "character_count": len(str(result_json)) if result_json else 0
                }, indent=2, ensure_ascii=False)
            )]


async def list_ocr_jobs(args: Dict[str, Any]) -> list[TextContent]:
    """List all jobs"""
    status_filter = args.get("status_filter", "all")
    
    filtered_jobs = []
    for job_id, job in jobs.items():
        if status_filter == "all" or job["status"] == status_filter:
            filtered_jobs.append({
                "job_id": job["job_id"],
                "status": job["status"],
                "progress": job["progress"],
                "ocr_type": job["ocr_type"],
                "file_path": job["file_path"],
                "page_num": job["page_num"],
                "created_at": job["created_at"],
                "updated_at": job["updated_at"]
            })
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "success": True,
            "total": len(filtered_jobs),
            "jobs": filtered_jobs
        }, indent=2)
    )]


async def batch_ocr_submit(args: Dict[str, Any]) -> list[TextContent]:
    """Batch submit OCR jobs"""
    file_path = args["file_path"]
    ocr_type = args.get("ocr_type", "official")
    page_range = args.get("page_range", "all")
    metadata = args.get("metadata", {})
    
    # Check file
    if not os.path.exists(file_path):
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"File not found: {file_path}"
            }, indent=2)
        )]
    
    # Parse page range
    import fitz
    doc = fitz.open(file_path)
    total_pages = len(doc)
    doc.close()
    
    if page_range == "all":
        pages = list(range(total_pages))
    else:
        # Parse range like "0-5"
        start, end = map(int, page_range.split("-"))
        pages = list(range(start, min(end + 1, total_pages)))
    
    # Submit each page
    job_ids = []
    for page_num in pages:
        result = await ocr_submit({
            "file_path": file_path,
            "ocr_type": ocr_type,
            "page_num": page_num,
            "metadata": {**metadata, "batch": True, "total_pages": len(pages)}
        })
        
        # Extract job_id
        result_data = json.loads(result[0].text)
        if result_data.get("success"):
            job_ids.append(result_data["job_id"])
    
    return [TextContent(
        type="text",
        text=json.dumps({
            "success": True,
            "total_pages": len(pages),
            "job_ids": job_ids,
            "message": f"Submitted {len(job_ids)} OCR jobs"
        }, indent=2)
    )]


async def parse_answer_sheet(args: Dict[str, Any]) -> list[TextContent]:
    """Parse official answer PDF"""
    file_path = args["file_path"]
    exam_id = args.get("exam_id", "exam")
    method = args.get("method", "ocr_parser")
    ocr_type = args.get("ocr_type", "official-paddle")
    output_file = args.get("output_file")
    
    # Check file
    if not os.path.exists(file_path):
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"File not found: {file_path}"
            }, indent=2)
        )]
    
    try:
        # Call answer parser
        result = answer_parser.parse_complete_exam(
            pdf_path=file_path,
            method=method,
            exam_id=exam_id,
            output_file=output_file,
            ocr_type=ocr_type if method in ("ocr_parser", "vllm_parser") else None
        )
        
        if result:
            # Statistics
            total_questions = len(result.get("questions", []))
            total_marks = sum(q.get("total_marks", 0) for q in result.get("questions", []))

            # If no questions parsed, treat as failure for import process
            if total_questions == 0:
                hint = ""
                if method == "vision_llm":
                    hint = (
                        "vision_llm returned 0 questions. Common causes: Azure credentials not set, wrong deployment/model name, or the PDF page contains no parseable answers. "
                        "Set AZURE_OPENAI_API_KEY (and optionally AZURE_OPENAI_BASE_URL / AZURE_OPENAI_API_VERSION / AZURE_OPENAI_MODEL) and retry."
                    )
                elif method == "ocr_parser":
                    hint = (
                        "ocr_parser returned 0 questions. Common causes: OCR produced empty/garbled text or the parser failed. Try a different ocr_type or verify the OCR output first."
                    )
                else:
                    hint = f"Method '{method}' returned 0 questions."

                return [TextContent(
                    type="text",
                    text=json.dumps({
                        "success": False,
                        "exam_id": exam_id,
                        "method": method,
                        "total_questions": 0,
                        "total_marks": 0,
                        "questions": [],
                        "error": hint
                    }, indent=2, ensure_ascii=False)
                )]
            
            response = {
                "success": True,
                "exam_id": result.get("exam_id"),
                "method": result.get("source_method"),
                "total_questions": total_questions,
                "total_marks": total_marks,
                "questions": result.get("questions", [])
            }
            
            if output_file:
                response["output_file"] = output_file
                response["message"] = f"Answers parsed and saved to {output_file}"
            
            return [TextContent(
                type="text",
                text=json.dumps(response, indent=2, ensure_ascii=False)
            )]
        else:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": False,
                    "error": "Parsing failed, no questions extracted"
                }, indent=2)
            )]
            
    except Exception as e:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Error during parsing: {str(e)}"
            }, indent=2)
        )]


async def parse_answer_sheet_page_start(args: Dict[str, Any]) -> list[TextContent]:
    """Starts the job for parsing a single page of an answer PDF."""
    job_id = str(uuid.uuid4())
    
    # Store job arguments and initialize status
    jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "args": args,
        "result": None,
        "created_at": datetime.now().isoformat()
    }
    
    # Start the actual processing in the background
    asyncio.create_task(process_parse_answer_sheet_page_job(job_id))
    
    # Immediately return the job_id
    return [TextContent(
        type="text",
        text=json.dumps({
            "success": True,
            "status": "started",
            "job_id": job_id
        }, indent=2)
    )]

async def process_parse_answer_sheet_page_job(job_id: str):
    """The actual background task that performs the parsing."""
    job = jobs[job_id]
    job["status"] = "processing"
    args = job["args"]

    file_path = args["file_path"]
    page_num = args.get("page_num", 0)
    exam_id = args.get("exam_id", "exam")
    method = args.get("method", "chandra")
    ocr_type = args.get("ocr_type", "handwritten")

    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Determine the actual OCR type to use based on the method
        actual_ocr_type = "chandra" if method == "chandra" else ocr_type

        # Call single page parser in thread pool to avoid blocking the async event loop
        loop = asyncio.get_event_loop()
        if method in ["ocr_parser", "chandra"]:
            result = await loop.run_in_executor(
                None,
                lambda: answer_parser.parse_with_ocr_ai(file_path, page_num, exam_id, actual_ocr_type)
            )
        elif method == "vision_llm":
            result = await loop.run_in_executor(
                None,
                lambda: answer_parser.parse_with_vision_llm(file_path, page_num, exam_id)
            )
        elif method == "vllm_parser":
            result = await loop.run_in_executor(
                None,
                lambda: answer_parser.parse_with_ocr_vllm(file_path, page_num, exam_id, ocr_type)
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        if result and result.get("questions"):
            questions = result.get("questions", [])
            total_marks = sum(q.get("total_marks", 0) for q in questions)
            
            job["status"] = "completed"
            job["result"] = {
                "success": True,
                "exam_id": result.get("exam_id"),
                "page_number": page_num + 1,
                "method": result.get("source_method"),
                "total_questions": len(questions),
                "total_marks": total_marks,
                "questions": questions,
                # Include OCR metadata for UI display
                "raw_ocr_text": result.get("raw_ocr_text", ""),
                "ocr_image_path": result.get("ocr_image_path", ""),
                "ocr_text_path": result.get("ocr_text_path", ""),
                "layout_image_path": result.get("layout_image_path", "")
            }
        else:
            job["status"] = "completed"
            job["result"] = {
                "success": True,
                "exam_id": exam_id,
                "page_number": page_num + 1,
                "method": method,
                "total_questions": 0,
                "total_marks": 0,
                "questions": [],
                "warning": "Parsing returned no questions (possibly blank page or parsing failed)",
                # Include OCR metadata for UI display (even if no questions)
                "raw_ocr_text": result.get("raw_ocr_text", "") if result else "",
                "ocr_image_path": result.get("ocr_image_path", "") if result else "",
                "ocr_text_path": result.get("ocr_text_path", "") if result else "",
                "layout_image_path": result.get("layout_image_path", "") if result else ""
            }
            
    except Exception as e:
        job["status"] = "failed"
        job["result"] = {
            "success": False,
            "page_number": page_num + 1,
            "error": f"Error during parsing: {str(e)}"
        }
    
    job["updated_at"] = datetime.now().isoformat()


async def get_job_result(args: Dict[str, Any]) -> list[TextContent]:
    """Gets the result of a submitted job."""
    job_id = args["job_id"]
    
    if job_id not in jobs:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False, 
                "status": "not_found",
                "error": f"Job not found: {job_id}"
            }, indent=2)
        )]
    
    job = jobs[job_id]
    response = {
        "success": True,
        "job_id": job_id,
        "status": job["status"],
        "result": job.get("result")
    }
    
    return [TextContent(
        type="text",
        text=json.dumps(response, indent=2, ensure_ascii=False)
    )]


async def grade_student_answer(args: Dict[str, Any]) -> list[TextContent]:
    """Grade single student answer (using 1123 grading method)"""
    exam_id = args["exam_id"]
    question_number = args["question_number"]
    student_answer = args["student_answer"]
    grading_mode = args.get("grading_mode", "ocr_tolerant")  # Default to ocr_tolerant
    model = args.get("model", OLLAMA_MODEL)
    db_path = str(Path(__file__).parent / "mcp_grading_system.db")
    
    try:
        # 1. Get official answer from database
        official_data = query_official_answers(exam_id, db_path)
        if not official_data:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": False,
                    "error": f"Official answer for exam {exam_id} not found. Please use parse_answer_sheet tool to import first."
                }, indent=2, ensure_ascii=False)
            )]
        
        # 2. Find corresponding question
        question_data = None

        # Exact match first
        for q in official_data['questions']:
            if str(q.get('question_number', '')) == str(question_number):
                question_data = q
                break

        # Normalized fallback
        if not question_data:
            norm_map = build_normalized_map(official_data.get('questions', []), key='question_number')
            norm_qn = normalize_question_number(question_number)
            if norm_qn and norm_qn in norm_map:
                question_data = norm_map[norm_qn]
                # Use the official canonical number for downstream prompts/logs
                question_number = question_data.get('question_number', question_number)
            
            # Fallback: Try to find parent question (e.g. "1a" -> "1")
            if not question_data and norm_qn:
                import re
                # Extract leading digits
                m = re.match(r"^(\d+)", norm_qn)
                if m:
                    parent_key = m.group(1)
                    if parent_key in norm_map:
                        question_data = norm_map[parent_key]
                        print(f"[INFO] Found parent question {question_data.get('question_number')} for sub-question {question_number}")
                        # We keep the specific question_number ("1a") for the prompt so the LLM knows which part to grade
                        # But we use the parent's official answer and max marks
        
        if not question_data:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": False,
                    "error": f"Question {question_number} not found (normalized={normalize_question_number(question_number)}), available questions: {[q.get('question_number') for q in official_data.get('questions', [])]}"
                }, indent=2, ensure_ascii=False)
            )]
        
        # 3. Prepare grading data
        official_answer = question_data['answer_text']
        max_marks = question_data['total_marks']
        
        # Auto-detect True/False questions
        q_type = str(question_data.get('question_type', '')).lower()
        if 'true' in q_type or 'false' in q_type or 'tf' in q_type:
            grading_mode = 'true_false'
        
        # 4. Use 1123 grade_with_ollama method
        grading_result = await grade_with_ollama(
            student_answer=student_answer,
            official_answer=official_answer,
            question_number=question_number,
            max_marks=max_marks,
            model=model,
            prompt_mode=grading_mode
        )
        
        # 5. Return result
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": True,
                "exam_id": exam_id,
                "question_number": question_number,
                "max_marks": max_marks,
                "score": grading_result.get("score", 0),
                "feedback": grading_result.get("feedback", ""),
                "reasoning": grading_result.get("reasoning", ""),
                "grading_mode": grading_mode,
                "model": model
            }, indent=2, ensure_ascii=False)
        )]
        
    except Exception as e:
        import traceback
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Error during grading: {str(e)}",
                "traceback": traceback.format_exc()
            }, indent=2, ensure_ascii=False)
        )]


async def batch_grade_exam(args: Dict[str, Any]) -> list[TextContent]:
    """Batch grade entire exam"""
    exam_id = args["exam_id"]
    student_answers = args["student_answers"]
    grading_mode = args.get("grading_mode", "ocr_tolerant")
    model = args.get("model", OLLAMA_MODEL)
    full_page_context = args.get("full_page_context", "")
    
    results = []
    total_score = 0
    matched_max_marks = 0
    
    try:
        normalized_student_answers: Dict[str, Any] = {}
        for qn_raw, ans in student_answers.items():
            norm = normalize_question_number(qn_raw)
            key = norm or str(qn_raw)
            
            # Extract text content specifically
            current_text = ""
            if isinstance(ans, dict):
                 current_text = ans.get("answer_text", "")
            else:
                 current_text = str(ans)

            if key in normalized_student_answers:
                # Merge logic: Append instead of overwrite
                prev = normalized_student_answers[key]
                if isinstance(prev, dict):
                    prev["answer_text"] = prev.get("answer_text", "") + f"\n\n[Continuation]:\n{current_text}"
                    normalized_student_answers[key] = prev
                else:
                    normalized_student_answers[key] = str(prev) + f"\n\n[Continuation]:\n{current_text}"
            else:
                normalized_student_answers[key] = ans

        # Compute exam total marks from DB official answers (denominator)
        db_path = str(Path(__file__).parent / "mcp_grading_system.db")
        official_total_max_marks = 0
        official_data = None
        
        try:
            official_data = query_official_answers(exam_id, db_path)
            if isinstance(official_data, dict):
                questions_list = official_data.get("questions", [])
                official_total_max_marks = sum(
                    int(q.get("total_marks", 0) or 0)
                    for q in questions_list
                    if isinstance(q, dict)
                )
                # DEBUG: Show official answers questions and total marks
                import sys
                print(f"[DEBUG] Official answers for '{exam_id}': {len(questions_list)} questions, total={official_total_max_marks} marks", file=sys.stderr)
        except Exception as e:
            import sys
            print(f"[DEBUG] Failed to query official answers: {e}", file=sys.stderr)
            official_total_max_marks = 0

        # Determine questions to grade
        # If we have official questions, we iterate them to ensure we catch MISSING answers
        # If not, we iterate what the student submitted
        questions_to_grade = []
        if official_data and official_data.get("questions"):
             questions_to_grade = [str(q.get("question_number")) for q in official_data.get("questions")]
        else:
             questions_to_grade = list(normalized_student_answers.keys())

        # Grade each question
        for question_number in questions_to_grade:
            # Try to find student answer
            student_answer_data = None
            norm_qn = normalize_question_number(question_number)
            
            # 1. Try match by normalized key
            if norm_qn in normalized_student_answers:
                student_answer_data = normalized_student_answers[norm_qn]
            # 2. Try match by raw key
            elif question_number in normalized_student_answers:
                student_answer_data = normalized_student_answers[question_number]
            
            # Extract text
            answer_text = ""
            if student_answer_data:
                if isinstance(student_answer_data, dict):
                    # Format: {"answer_text": "...", "sub_answers": [...]}
                    answer_text = student_answer_data.get("answer_text", "")
                    # If sub_answers exist, merge them
                    sub_answers = student_answer_data.get("sub_answers", [])
                    if sub_answers:
                        sub_texts = []
                        for sub in sub_answers:
                            sub_num = sub.get("sub_number", "")
                            sub_text = sub.get("answer_text", "")
                            sub_texts.append(f"{sub_num} {sub_text}")
                        answer_text = "\n".join(sub_texts)
                else:
                    # Pure string
                    answer_text = str(student_answer_data)
            
            # Fallback Logic: If answer missing/empty, use Context-Aware Grading
            current_grading_mode = grading_mode
            using_fallback = False
            
            if not answer_text.strip() and full_page_context:
                print(f"[INFO] Q{question_number} answer missing. Using Context-Aware Fallback.", file=sys.stderr)
                answer_text = full_page_context
                current_grading_mode = "context_aware"
                using_fallback = True
            
            grade_args = {
                "exam_id": exam_id,
                "question_number": str(question_number),  # Ensure string
                "student_answer": answer_text,
                "grading_mode": current_grading_mode,
                "model": model
            }
            
            # Call single question grading
            grade_result = await grade_student_answer(grade_args)
            result_data = json.loads(grade_result[0].text)
            
            # Smart Retry Logic: 
            # If we graded with parsed text (not fallback) AND got 0 score, 
            # AND the text was very short or possibly unrelated, 
            # try again with Context Aware Fallback.
            if result_data.get("success") and not using_fallback and full_page_context:
                 score = result_data.get("score", 0)
                 # Condition: Zero score
                 if score == 0:
                     print(f"[INFO] Q{question_number} scored 0 with parsed text. Retrying with Context-Aware Fallback.", file=sys.stderr)
                     
                     retry_args = grade_args.copy()
                     retry_args["student_answer"] = full_page_context
                     retry_args["grading_mode"] = "context_aware"
                     
                     retry_result = await grade_student_answer(retry_args)
                     retry_data = json.loads(retry_result[0].text)
                     
                     if retry_data.get("success"):
                         new_score = retry_data.get("score", 0)
                         # If retry yielded a better score, use it
                         if new_score > score:
                             print(f"[INFO] Retry successful! Score improved from {score} to {new_score}", file=sys.stderr)
                             result_data = retry_data
                             # Mark that we switched to context_aware
                             current_grading_mode = "context_aware"
            
            if result_data.get("success"):
                # Inject mode info for frontend flagging
                result_data["grading_mode_used"] = current_grading_mode

                results.append(result_data)
                total_score += result_data.get("score", 0)
                matched_max_marks += result_data.get("max_marks", 0)
            else:
                results.append({
                    "success": False,
                    "question_number": question_number,
                    "error": result_data.get("error", "Unknown error")
                })

        # Use official total marks as denominator (exam full marks), so even if some questions fail OCR
        # it accurately reflects "actual score / exam full marks" (e.g. 48/50)
        total_max_marks = official_total_max_marks if official_total_max_marks > 0 else matched_max_marks
        
        # Return summary
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": True,
                "exam_id": exam_id,
                "total_questions": len(questions_to_grade),
                "graded_questions": len([r for r in results if r.get("success")]),
                "total_score": total_score,
                "total_max_marks": total_max_marks,
                "percentage": round(total_score / total_max_marks * 100, 1) if total_max_marks > 0 else 0,
                "results": results,
                "grading_mode": grading_mode,
                "model": model
            }, indent=2, ensure_ascii=False)
        )]
        
    except Exception as e:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Error during batch grading: {str(e)}"
            }, indent=2, ensure_ascii=False)
        )]


async def get_official_answer(args: Dict[str, Any]) -> list[TextContent]:
    """Query official answer"""
    exam_id = args["exam_id"]
    db_path = str(Path(__file__).parent / "mcp_grading_system.db")
    
    try:
        official_data = query_official_answers(exam_id, db_path)
        
        if not official_data:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": False,
                    "error": f"Official answer for exam {exam_id} not found"
                }, indent=2, ensure_ascii=False)
            )]
        
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": True,
                "exam_id": exam_id,
                "questions": official_data['questions']
            }, indent=2, ensure_ascii=False)
        )]
        
    except Exception as e:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Error querying official answer: {str(e)}"
            }, indent=2, ensure_ascii=False)
        )]


async def update_official_answer(args: Dict[str, Any]) -> list[TextContent]:
    """Modify official answer (single question)"""
    exam_id = args["exam_id"]
    question_number = args["question_number"]
    new_question_number = args.get("new_question_number", None)
    question_type = args.get("question_type", None)
    mode = (args.get("mode") or "replace").strip().lower()
    create = bool(args.get("create", False))
    answer_text = args.get("answer_text", None)
    remove_text = args.get("remove_text", None)
    total_marks = args.get("total_marks", None)
    total_marks_delta = args.get("total_marks_delta", None)
    sub_marks = args.get("sub_marks", None)
    sub_marks_delta = args.get("sub_marks_delta", None)
    sub_criteria = args.get("sub_criteria", None)

    if (
        answer_text is None
        and remove_text is None
        and total_marks is None
        and total_marks_delta is None
        and sub_marks is None
        and sub_marks_delta is None
        and sub_criteria is None
        and new_question_number is None
        and question_type is None
    ):
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": "No updates provided. Provide at least one update field."
            }, indent=2, ensure_ascii=False)
        )]

    if mode not in {"replace", "append", "prepend", "remove"}:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Invalid mode: {mode}"
            }, indent=2, ensure_ascii=False)
        )]

    if mode == "remove" and not remove_text:
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": "mode=remove requires remove_text"
            }, indent=2, ensure_ascii=False)
        )]

    db_path = str(Path(__file__).parent / "mcp_grading_system.db")

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, answer_text, total_marks FROM questions WHERE exam_id = ? AND question_number = ?",
            (exam_id, question_number),
        )
        row = cursor.fetchone()
        if not row:
            if not create:
                return [TextContent(
                    type="text",
                    text=json.dumps({
                        "success": False,
                        "error": f"Question not found for exam_id={exam_id}, question_number={question_number}. Set create=true to add it."
                    }, indent=2, ensure_ascii=False)
                )]
            if answer_text is None:
                return [TextContent(
                    type="text",
                    text=json.dumps({
                        "success": False,
                        "error": "create=true requires answer_text"
                    }, indent=2, ensure_ascii=False)
                )]

            # Ensure exam exists
            cursor.execute("SELECT 1 FROM official_answers WHERE exam_id = ?", (exam_id,))
            if not cursor.fetchone():
                cursor.execute(
                    "INSERT INTO official_answers (exam_id, type, created_at, updated_at) VALUES (?, 'official_answer', ?, ?)",
                    (exam_id, datetime.now(), datetime.now()),
                )

            cursor.execute(
                "INSERT OR REPLACE INTO questions (exam_id, question_number, answer_text, total_marks, created_at) VALUES (?, ?, ?, ?, ?)",
                (exam_id, question_number, answer_text, int(total_marks) if total_marks is not None else 0, datetime.now()),
            )
            question_id = int(cursor.lastrowid)
        else:
            question_id = int(row["id"])
            existing_text = (row["answer_text"] or "")

            # rename question_number (if requested)
            if new_question_number:
                cursor.execute(
                    "SELECT 1 FROM questions WHERE exam_id = ? AND question_number = ?",
                    (exam_id, new_question_number),
                )
                if cursor.fetchone():
                    return [TextContent(
                        type="text",
                        text=json.dumps({
                            "success": False,
                            "error": f"new_question_number already exists: {new_question_number}"
                        }, indent=2, ensure_ascii=False)
                    )]
                cursor.execute(
                    "UPDATE questions SET question_number = ? WHERE id = ?",
                    (new_question_number, question_id),
                )
                question_number = new_question_number

            if answer_text is not None or remove_text is not None:
                if mode == "replace":
                    new_text = (answer_text or "")
                elif mode == "append":
                    add = (answer_text or "")
                    new_text = (existing_text + ("\n" if existing_text and add else "") + add)
                elif mode == "prepend":
                    add = (answer_text or "")
                    new_text = (add + ("\n" if existing_text and add else "") + existing_text)
                else:  # remove
                    new_text = existing_text.replace(remove_text, "")

                cursor.execute(
                    "UPDATE questions SET answer_text = ? WHERE id = ?",
                    (new_text, question_id),
                )

        if question_type is not None:
            cursor.execute(
                "UPDATE questions SET question_type = ? WHERE id = ?",
                (str(question_type), question_id),
            )

        if total_marks_delta is not None:
            cursor.execute("SELECT total_marks FROM questions WHERE id = ?", (question_id,))
            cur_tm = cursor.fetchone()[0] or 0
            cursor.execute(
                "UPDATE questions SET total_marks = ? WHERE id = ?",
                (int(cur_tm) + int(total_marks_delta), question_id),
            )
        elif total_marks is not None:
            cursor.execute(
                "UPDATE questions SET total_marks = ? WHERE id = ?",
                (int(total_marks), question_id),
            )

        # sub_marks_delta: update existing marks by order
        if sub_marks_delta is not None:
            cursor.execute(
                "SELECT id, mark_value, mark_order FROM sub_marks WHERE question_id = ? ORDER BY mark_order",
                (question_id,),
            )
            existing = cursor.fetchall()
            if len(existing) != len(sub_marks_delta):
                return [TextContent(
                    type="text",
                    text=json.dumps({
                        "success": False,
                        "error": f"sub_marks_delta length mismatch: existing={len(existing)} delta={len(sub_marks_delta)}"
                    }, indent=2, ensure_ascii=False)
                )]
            for row_sm, delta in zip(existing, sub_marks_delta):
                new_val = int(row_sm["mark_value"]) + int(delta)
                cursor.execute(
                    "UPDATE sub_marks SET mark_value = ? WHERE id = ?",
                    (new_val, int(row_sm["id"])),
                )

        # sub_criteria: update criteria by order (does not change marks)
        if sub_criteria is not None:
            cursor.execute(
                "SELECT id, mark_order FROM sub_marks WHERE question_id = ? ORDER BY mark_order",
                (question_id,),
            )
            existing = cursor.fetchall()
            if len(existing) != len(sub_criteria):
                return [TextContent(
                    type="text",
                    text=json.dumps({
                        "success": False,
                        "error": f"sub_criteria length mismatch: existing={len(existing)} criteria={len(sub_criteria)}"
                    }, indent=2, ensure_ascii=False)
                )]
            for row_sm, crit in zip(existing, sub_criteria):
                cursor.execute(
                    "UPDATE sub_marks SET grading_criteria = ? WHERE id = ?",
                    (crit, int(row_sm["id"])),
                )

        if sub_marks is not None:
            cursor.execute("DELETE FROM sub_marks WHERE question_id = ?", (question_id,))
            for idx, item in enumerate(sub_marks, start=1):
                if isinstance(item, dict):
                    mark_val = int(item.get("mark_value", 0))
                    crit = item.get("grading_criteria", None)
                else:
                    mark_val = int(item)
                    crit = None
                cursor.execute(
                    "INSERT INTO sub_marks (question_id, mark_value, mark_order, grading_criteria) VALUES (?, ?, ?, ?)",
                    (question_id, mark_val, idx, crit),
                )

        # Touch exam updated_at (best effort)
        try:
            cursor.execute(
                "UPDATE official_answers SET updated_at = ? WHERE exam_id = ?",
                (datetime.now(), exam_id),
            )
        except Exception:
            pass

        conn.commit()

        # Return updated question snapshot
        cursor.execute(
            "SELECT question_number, answer_text, total_marks FROM questions WHERE id = ?",
            (question_id,),
        )
        q_row = cursor.fetchone()
        cursor.execute(
            "SELECT mark_value, mark_order FROM sub_marks WHERE question_id = ? ORDER BY mark_order",
            (question_id,),
        )
        sub_rows = cursor.fetchall()

        return [TextContent(
            type="text",
            text=json.dumps({
                "success": True,
                "exam_id": exam_id,
                "question": {
                    "question_number": q_row["question_number"],
                    "answer_text": q_row["answer_text"],
                    "total_marks": q_row["total_marks"],
                    "sub_marks": [{"mark_value": r["mark_value"], "mark_order": r["mark_order"]} for r in sub_rows],
                }
            }, indent=2, ensure_ascii=False)
        )]

    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Error updating official answer: {str(e)}"
            }, indent=2, ensure_ascii=False)
        )]
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


async def delete_official_question(args: Dict[str, Any]) -> list[TextContent]:
    """Delete a question (questions + sub_marks)"""
    exam_id = args["exam_id"]
    question_number = args["question_number"]
    db_path = str(Path(__file__).parent / "mcp_grading_system.db")

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id FROM questions WHERE exam_id = ? AND question_number = ?",
            (exam_id, question_number),
        )
        row = cursor.fetchone()
        if not row:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": False,
                    "error": f"Question not found for exam_id={exam_id}, question_number={question_number}"
                }, indent=2, ensure_ascii=False)
            )]

        question_id = int(row["id"])
        cursor.execute("DELETE FROM sub_marks WHERE question_id = ?", (question_id,))
        cursor.execute("DELETE FROM questions WHERE id = ?", (question_id,))

        try:
            cursor.execute(
                "UPDATE official_answers SET updated_at = ? WHERE exam_id = ?",
                (datetime.now(), exam_id),
            )
        except Exception:
            pass

        conn.commit()

        return [TextContent(
            type="text",
            text=json.dumps({
                "success": True,
                "exam_id": exam_id,
                "deleted": {
                    "question_number": question_number
                }
            }, indent=2, ensure_ascii=False)
        )]

    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": False,
                "error": f"Error deleting official answer: {str(e)}"
            }, indent=2, ensure_ascii=False)
        )]
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


async def main():
    """Start MCP Server"""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options()
        )

from server_ocr_tools import (  # noqa: E402
    ocr_submit,
    process_ocr_job,
    get_job_status,
    get_ocr_result,
    list_ocr_jobs,
    batch_ocr_submit,
    parse_answer_sheet,
    parse_answer_sheet_page_start,
    process_parse_answer_sheet_page_job,
    get_job_result,
    batch_grade_exam_start,
    process_batch_grade_job,
)
from server_grading_tools import (  # noqa: E402
    call_ollama,
    grade_with_ollama,
    grade_student_answer,
    batch_grade_exam,
)
from server_db_tools import (  # noqa: E402
    get_official_answer,
    update_official_answer,
    delete_official_question,
)

if __name__ == "__main__":
    asyncio.run(main())
