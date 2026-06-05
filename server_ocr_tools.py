"""
server_ocr_tools.py – OCR job handlers for the MCP server.

Exports:
  ocr_submit
  process_ocr_job
  get_job_status
  get_ocr_result
  list_ocr_jobs
  batch_ocr_submit
  parse_answer_sheet
  parse_answer_sheet_page_start
  process_parse_answer_sheet_page_job
  get_job_result
"""
import asyncio
import json
import os
import uuid
from datetime import datetime
from typing import Dict, Any

from mcp.types import TextContent

import server_state


# Basic OCR jobs 

async def ocr_submit(args: Dict[str, Any]) -> list[TextContent]:
    """Submit an OCR job."""
    file_path = args["file_path"]
    ocr_type  = args.get("ocr_type", "official")
    page_num  = args.get("page_num", 0)
    metadata  = args.get("metadata", {})

    if not os.path.exists(file_path):
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"File not found: {file_path}",
        }, indent=2))]

    job_id = str(uuid.uuid4())
    server_state.jobs[job_id] = {
        "job_id":     job_id,
        "file_path":  file_path,
        "ocr_type":   ocr_type,
        "page_num":   page_num,
        "metadata":   metadata,
        "status":     "pending",
        "progress":   0,
        "message":    "Job submitted, waiting for processing",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "result":     None,
        "result_path": None,
    }

    asyncio.create_task(process_ocr_job(job_id))

    return [TextContent(type="text", text=json.dumps({
        "success": True,
        "job_id":  job_id,
        "status":  "pending",
        "message": "OCR job submitted",
    }, indent=2))]


async def process_ocr_job(job_id: str):
    """Process an OCR job in the background."""
    job = server_state.jobs[job_id]
    try:
        job["status"]     = "processing"
        job["progress"]   = 10
        job["message"]    = "Processing OCR..."
        job["updated_at"] = datetime.now().isoformat()

        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: server_state.ocr_instance.process_pdf(
                job["file_path"],
                job["ocr_type"],
                job["page_num"],
                f"ocr_results/{job_id}",
                "both",
                silent=True,
            ),
        )

        if result:
            job["status"]      = "completed"
            job["progress"]    = 100
            job["message"]     = "OCR completed"
            job["result"]      = result.get("text") if isinstance(result, dict) else result
            job["result_json"] = result if isinstance(result, dict) else None
            job["result_path"] = (
                f"ocr_results/{job_id}/{job['ocr_type']}_page{job['page_num']+1}_*"
            )
        else:
            job["status"]  = "failed"
            job["message"] = "OCR processing failed"

    except Exception as e:
        job["status"]  = "failed"
        job["message"] = f"Error: {str(e)}"

    job["updated_at"] = datetime.now().isoformat()


async def get_job_status(args: Dict[str, Any]) -> list[TextContent]:
    """Return current status of a job."""
    job_id = args["job_id"]

    if job_id not in server_state.jobs:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Job not found: {job_id}",
        }, indent=2))]

    job = server_state.jobs[job_id]
    return [TextContent(type="text", text=json.dumps({
        "success":    True,
        "job_id":     job["job_id"],
        "status":     job["status"],
        "progress":   job["progress"],
        "message":    job["message"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "ocr_type":   job["ocr_type"],
        "page_num":   job["page_num"],
    }, indent=2))]


async def get_ocr_result(args: Dict[str, Any]) -> list[TextContent]:
    """Return OCR result for a completed job."""
    job_id      = args["job_id"]
    format_type = args.get("format", "text")

    if job_id not in server_state.jobs:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Job not found: {job_id}",
        }, indent=2))]

    job = server_state.jobs[job_id]

    if job["status"] != "completed":
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Job not completed. Current status: {job['status']}",
        }, indent=2))]

    if format_type == "text":
        result_text = job["result"]
        if isinstance(result_text, dict):
            result_text = result_text.get("text", "")
        return [TextContent(type="text", text=result_text or "")]

    result_json = job.get("result_json") or job.get("result")
    if isinstance(result_json, dict):
        return [TextContent(type="text", text=json.dumps(result_json, indent=2, ensure_ascii=False))]

    return [TextContent(type="text", text=json.dumps({
        "success":         True,
        "job_id":          job_id,
        "ocr_result":      result_json,
        "metadata":        job["metadata"],
        "ocr_type":        job["ocr_type"],
        "page_num":        job["page_num"],
        "character_count": len(str(result_json)) if result_json else 0,
    }, indent=2, ensure_ascii=False))]


async def list_ocr_jobs(args: Dict[str, Any]) -> list[TextContent]:
    """List all (or filtered) OCR jobs."""
    status_filter = args.get("status_filter", "all")

    filtered = [
        {
            "job_id":     job["job_id"],
            "status":     job["status"],
            "progress":   job["progress"],
            "ocr_type":   job["ocr_type"],
            "file_path":  job["file_path"],
            "page_num":   job["page_num"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
        }
        for job in server_state.jobs.values()
        if status_filter == "all" or job["status"] == status_filter
    ]

    return [TextContent(type="text", text=json.dumps({
        "success": True,
        "total":   len(filtered),
        "jobs":    filtered,
    }, indent=2))]


async def batch_ocr_submit(args: Dict[str, Any]) -> list[TextContent]:
    """Batch-submit OCR jobs for every page in a PDF."""
    file_path  = args["file_path"]
    ocr_type   = args.get("ocr_type", "official")
    page_range = args.get("page_range", "all")
    metadata   = args.get("metadata", {})

    if not os.path.exists(file_path):
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"File not found: {file_path}",
        }, indent=2))]

    import fitz
    doc         = fitz.open(file_path)
    total_pages = len(doc)
    doc.close()

    if page_range == "all":
        pages = list(range(total_pages))
    else:
        start, end = map(int, page_range.split("-"))
        pages = list(range(start, min(end + 1, total_pages)))

    job_ids = []
    for page_num in pages:
        r = await ocr_submit({
            "file_path": file_path,
            "ocr_type":  ocr_type,
            "page_num":  page_num,
            "metadata":  {**metadata, "batch": True, "total_pages": len(pages)},
        })
        d = json.loads(r[0].text)
        if d.get("success"):
            job_ids.append(d["job_id"])

    return [TextContent(type="text", text=json.dumps({
        "success":     True,
        "total_pages": len(pages),
        "job_ids":     job_ids,
        "message":     f"Submitted {len(job_ids)} OCR jobs",
    }, indent=2))]


# Answer-sheet parsing jobs

async def parse_answer_sheet(args: Dict[str, Any]) -> list[TextContent]:
    """Parse an official answer PDF (synchronous, full file)."""
    file_path   = args["file_path"]
    exam_id     = args.get("exam_id", "exam")
    method      = args.get("method", "ocr_parser")
    ocr_type    = args.get("ocr_type", "official-paddle")
    output_file = args.get("output_file")

    if not os.path.exists(file_path):
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"File not found: {file_path}",
        }, indent=2))]

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: server_state.answer_parser.parse_complete_exam(
                pdf_path=file_path,
                method=method,
                exam_id=exam_id,
                output_file=output_file,
                ocr_type=ocr_type if method in ("ocr_parser", "vllm_parser", "chandra") else None,
            )
        )

        if result:
            total_questions = len(result.get("questions", []))
            total_marks     = sum(q.get("total_marks", 0) for q in result.get("questions", []))

            if total_questions == 0:
                if method == "vision_llm":
                    hint = (
                        "vision_llm returned 0 questions. Common causes: Azure credentials "
                        "not set, wrong deployment/model name, or the PDF page contains no "
                        "parseable answers. Set AZURE_OPENAI_API_KEY and retry."
                    )
                elif method == "ocr_parser":
                    hint = (
                        "ocr_parser returned 0 questions. Common causes: OCR produced "
                        "empty/garbled text or the parser failed. "
                        "Try a different ocr_type or verify the OCR output first."
                    )
                elif method == "chandra":
                    hint = (
                        "chandra returned 0 questions. Common causes: Ollama AI parser "
                        "failed to extract structured questions from the OCR text. "
                        "Check that Ollama is running and the OCR text is readable."
                    )
                else:
                    hint = f"Method '{method}' returned 0 questions."

                return [TextContent(type="text", text=json.dumps({
                    "success":         False,
                    "exam_id":         exam_id,
                    "method":          method,
                    "total_questions": 0,
                    "total_marks":     0,
                    "questions":       [],
                    "error":           hint,
                }, indent=2, ensure_ascii=False))]

            response = {
                "success":         True,
                "exam_id":         result.get("exam_id"),
                "method":          result.get("source_method"),
                "total_questions": total_questions,
                "total_marks":     total_marks,
                "questions":       result.get("questions", []),
            }
            if output_file:
                response["output_file"] = output_file
                response["message"]     = f"Answers parsed and saved to {output_file}"

            return [TextContent(type="text", text=json.dumps(response, indent=2, ensure_ascii=False))]

        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error":   "Parsing failed, no questions extracted",
        }, indent=2))]

    except Exception as e:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error":   f"Error during parsing: {str(e)}",
        }, indent=2))]


async def parse_answer_sheet_page_start(args: Dict[str, Any]) -> list[TextContent]:
    """Start a background job to parse a single page of an answer PDF."""
    job_id = str(uuid.uuid4())
    server_state.jobs[job_id] = {
        "job_id":     job_id,
        "status":     "pending",
        "args":       args,
        "result":     None,
        "created_at": datetime.now().isoformat(),
    }

    asyncio.create_task(process_parse_answer_sheet_page_job(job_id))

    return [TextContent(type="text", text=json.dumps({
        "success": True,
        "status":  "started",
        "job_id":  job_id,
    }, indent=2))]


async def process_parse_answer_sheet_page_job(job_id: str):
    """Background task: parse one page of an answer-sheet PDF."""
    job  = server_state.jobs[job_id]
    job["status"] = "processing"
    args = job["args"]

    file_path = args["file_path"]
    page_num  = args.get("page_num", 0)
    exam_id   = args.get("exam_id", "exam")
    method    = args.get("method", "chandra")
    ocr_type  = args.get("ocr_type", "handwritten")

    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        actual_ocr_type = "chandra" if method == "chandra" else ocr_type
        loop = asyncio.get_event_loop()

        if method in ["ocr_parser", "chandra"]:
            result = await loop.run_in_executor(
                None,
                lambda: server_state.answer_parser.parse_with_ocr_ai(
                    file_path, page_num, exam_id, actual_ocr_type
                )
            )
        elif method == "vision_llm":
            result = await loop.run_in_executor(
                None,
                lambda: server_state.answer_parser.parse_with_vision_llm(
                    file_path, page_num, exam_id
                )
            )
        elif method == "vllm_parser":
            result = await loop.run_in_executor(
                None,
                lambda: server_state.answer_parser.parse_with_ocr_vllm(
                    file_path, page_num, exam_id, ocr_type
                )
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        if result and result.get("questions"):
            questions   = result.get("questions", [])
            total_marks = sum(q.get("total_marks", 0) for q in questions)
            job["status"] = "completed"
            job["result"] = {
                "success":          True,
                "exam_id":          result.get("exam_id"),
                "page_number":      page_num + 1,
                "method":           result.get("source_method"),
                "total_questions":  len(questions),
                "total_marks":      total_marks,
                "questions":        questions,
                "raw_ocr_text":     result.get("raw_ocr_text", ""),
                "ocr_image_path":   result.get("ocr_image_path", ""),
                "ocr_text_path":    result.get("ocr_text_path", ""),
                "layout_image_path": result.get("layout_image_path", ""),
            }
        else:
            job["status"] = "completed"
            job["result"] = {
                "success":          True,
                "exam_id":          exam_id,
                "page_number":      page_num + 1,
                "method":           method,
                "total_questions":  0,
                "total_marks":      0,
                "questions":        [],
                "warning":          "Parsing returned no questions",
                "raw_ocr_text":     result.get("raw_ocr_text", "") if result else "",
                "ocr_image_path":   result.get("ocr_image_path", "") if result else "",
                "ocr_text_path":    result.get("ocr_text_path", "") if result else "",
                "layout_image_path": result.get("layout_image_path", "") if result else "",
            }

    except Exception as e:
        job["status"] = "failed"
        job["result"] = {
            "success":     False,
            "page_number": page_num + 1,
            "error":       f"Error during parsing: {str(e)}",
        }

    job["updated_at"] = datetime.now().isoformat()


async def get_job_result(args: Dict[str, Any]) -> list[TextContent]:
    """Return the result of any submitted job."""
    job_id = args["job_id"]

    if job_id not in server_state.jobs:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "status":  "not_found",
            "error":   f"Job not found: {job_id}",
        }, indent=2))]

    job = server_state.jobs[job_id]
    return [TextContent(type="text", text=json.dumps({
        "success": True,
        "job_id":  job_id,
        "status":  job["status"],
        "message": job.get("message", ""),
        "result":  job.get("result"),
    }, indent=2, ensure_ascii=False))]


# Async batch-grading job 

async def batch_grade_exam_start(args: Dict[str, Any]) -> list[TextContent]:
    """Start a background grading job. Returns job_id immediately (non-blocking)."""
    job_id = str(uuid.uuid4())
    server_state.jobs[job_id] = {
        "job_id":     job_id,
        "status":     "pending",
        "args":       args,
        "result":     None,
        "created_at": datetime.now().isoformat(),
    }
    asyncio.create_task(process_batch_grade_job(job_id))
    return [TextContent(type="text", text=json.dumps({
        "success": True,
        "status":  "started",
        "job_id":  job_id,
    }, indent=2))]


async def process_batch_grade_job(job_id: str):
    """Background task: run batch grading and store result in server_state.jobs."""
    from server_grading_tools import _batch_grade_logic

    job = server_state.jobs[job_id]
    job["status"] = "processing"
    try:
        result = await _batch_grade_logic(job["args"], job_id=job_id)
        job["status"] = "completed"
        job["result"] = result
    except Exception as e:
        job["status"] = "failed"
        job["result"] = {"success": False, "error": str(e)}
    job["updated_at"] = datetime.now().isoformat()

