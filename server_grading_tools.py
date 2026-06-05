"""
server_grading_tools.py – AI grading handlers for the MCP server.

Exports:
  call_ollama           – raw Ollama HTTP call
  grade_with_ollama     – grade one answer with Ollama
  grade_student_answer  – MCP tool handler
  batch_grade_exam      – MCP tool handler
"""
import json
import re
import sys
from pathlib import Path
from typing import Dict, Any

import httpx
from mcp.types import TextContent

from config import OLLAMA_MODEL, GRADING_TEMPERATURE
from grading_prompts import get_grading_prompt, get_user_prompt, get_context_aware_user_prompt, VISION_GRADING_PROMPT
from question_number_utils import normalize_question_number, build_normalized_map
from server_state import DB_PATH
import server_state

def _sum_subpart_scores(feedback: str, llm_score: float, max_marks: float) -> float:
    """
    Parse sub-part scores from feedback text and return their sum.
    Patterns matched: '(a): 1.5/2', '(b): 0/0.5', 'a): 1/1', 'A): 0.5/1'
    Falls back to llm_score if no sub-part pattern is found.
    """
    matches = re.findall(r'\([a-zA-Z]\)\s*:\s*(\d+(?:\.\d+)?)\s*/', feedback or '')
    if matches:
        total = sum(float(m) for m in matches)
        return max(0.0, min(total, max_marks))
    return max(0.0, min(llm_score, max_marks))


# Low-level LLM calls (Ollama native /api/generate) 

async def call_ollama(
    prompt: str,
    system_prompt: str = None,
    model: str = OLLAMA_MODEL,
    few_shot_examples: list = None,
) -> str:
    """Call Ollama /api/generate and return the response string."""
    url = "http://localhost:11434/api/generate"

    # Prepend few-shot examples to the prompt if provided
    full_prompt = prompt
    if few_shot_examples:
        examples_text = ""
        for ex in few_shot_examples:
            examples_text += f"Example:\nUser: {ex['user_msg']}\nAssistant: {ex['assistant_msg']}\n\n"
        full_prompt = examples_text + prompt

    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
        "options": {"temperature": GRADING_TEMPERATURE, "num_predict": 1000},
    }
    if system_prompt:
        payload["system"] = system_prompt

    max_retries = 3
    async with httpx.AsyncClient(timeout=120.0) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                return response.json().get("response", "")
            except httpx.TimeoutException:
                if attempt < max_retries - 1:
                    print(f"[WARN] Ollama timeout. Retrying ({attempt+1}/{max_retries})...",
                          file=sys.stderr)
                    continue
                return "Error: Ollama response timeout (>120s). The model may be too slow."
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"[WARN] Ollama error: {e}. Retrying ({attempt+1}/{max_retries})...",
                          file=sys.stderr)
                    continue
                return f"Error calling Ollama: {str(e)}"


async def call_ollama_vision(
    prompt: str,
    images_b64: list,
    system_prompt: str = None,
    model: str = None,
) -> str:
    """Call Ollama with base64 image(s) via /api/generate with images array."""
    if model is None:
        model = OLLAMA_MODEL
    url = "http://localhost:11434/api/generate"
    valid_images = [img for img in (images_b64 or []) if img]

    payload = {
        "model": model,
        "prompt": prompt,
        "images": valid_images,
        "stream": False,
        "options": {"temperature": GRADING_TEMPERATURE, "num_predict": 1000},
    }
    if system_prompt:
        payload["system"] = system_prompt

    max_retries = 3
    async with httpx.AsyncClient(timeout=180.0) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                return response.json().get("response", "")
            except httpx.TimeoutException:
                if attempt < max_retries - 1:
                    print(f"[WARN] Ollama vision timeout. Retrying ({attempt+1}/{max_retries})...",
                          file=sys.stderr)
                    continue
                return "Error: Ollama vision timeout (>180s)."
            except Exception as e:
                if attempt < max_retries - 1:
                    continue
                return f"Error calling Ollama vision: {str(e)}"


async def grade_with_ollama_vision(
    images_b64: list,
    official_answer: str,
    question_number: str,
    max_marks: int,
    model: str = None,
) -> Dict:
    """Grade by passing page images directly to a VLM."""
    if model is None:
        model = OLLAMA_MODEL

    prompt = (
        f"Question Number: {question_number}\n"
        f"Maximum Marks: {max_marks}\n\n"
        f"Official Answer:\n{official_answer}\n\n"
        f"Locate Question {question_number} in the exam paper image(s) above, "
        f"then grade the student's answer against the official answer.\n"
        f"Return JSON only: {{\"score\": ..., \"feedback\": \"...\", \"reasoning\": \"...\"}}"
    )

    print(f"\n[DEBUG] --- Vision Grading for Q{question_number} "
          f"({len(images_b64)} image(s)) ---", file=sys.stderr)

    response = await call_ollama_vision(
        prompt=prompt,
        images_b64=images_b64,
        system_prompt=VISION_GRADING_PROMPT,
        model=model,
    )

    try:
        start = response.find('{')
        end   = response.rfind('}') + 1
        if start >= 0 and end > start:
            result = _safe_json_loads(response[start:end])
            score = float(result.get('score', 0))
            result['score'] = _sum_subpart_scores(result.get('feedback', ''), score, max_marks)
            return result
        return {
            "score": 0,
            "feedback": f"Vision grading: no JSON in response: {response[:300]}",
            "reasoning": response[:2000],
        }
    except json.JSONDecodeError as e:
        return {
            "score": 0,
            "feedback": f"Vision grading: invalid JSON – {e}",
            "reasoning": response[:2000],
        }


def _safe_json_loads(text: str) -> dict:
    import re as _re
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Double every backslash that is NOT already escaping " or \
        fixed = _re.sub(r'\\(?!["\\])', r'\\\\', text)
        return json.loads(fixed)   # let it raise if still broken


async def grade_with_ollama(
    student_answer: str,
    official_answer: str,
    question_number: str,
    max_marks: int,
    model: str = None,
    prompt_mode: str = "ocr_tolerant",
    few_shot_examples: list = None,
) -> Dict:
    """Grade one student answer and return {score, feedback, reasoning}."""
    if model is None:
        model = OLLAMA_MODEL

    system_prompt = get_grading_prompt(prompt_mode)
    if prompt_mode == "context_aware":
        prompt = get_context_aware_user_prompt(
            question_number, max_marks, official_answer, student_answer
        )
    else:
        prompt = get_user_prompt(question_number, max_marks, official_answer, student_answer)

    # Format few-shot examples as user/assistant message pairs (filter to this question)
    formatted_shots = []
    for ex in (few_shot_examples or []):
        if str(ex.get("question_number", "")) != str(question_number):
            continue
        ex_prompt = get_user_prompt(
            str(ex["question_number"]), ex["max_marks"],
            ex["official_answer"], ex["student_answer"]
        )
        ex_response = json.dumps({
            "score": ex["score"],
            "feedback": ex.get("feedback", ""),
            "reasoning": ex.get("reasoning", ""),
        }, ensure_ascii=False)
        formatted_shots.append({"user_msg": ex_prompt, "assistant_msg": ex_response})

    if formatted_shots:
        system_prompt = (
            system_prompt +
            "\n\nIMPORTANT: Graded examples are provided below. "
            "Calibrate your scoring to match the style and strictness level shown."
        )

    print(f"\n[DEBUG] --- Grading Prompt for {question_number} ---", file=sys.stderr)
    print(f"System: {system_prompt[:100]}...", file=sys.stderr)
    print(f"Few-shot examples: {len(formatted_shots)}", file=sys.stderr)
    print(f"User Prompt:\n{prompt}", file=sys.stderr)
    print(f"----------------------------------------------\n", file=sys.stderr)

    response = await call_ollama(prompt, system_prompt, model=model,
                                 few_shot_examples=formatted_shots or None)

    try:
        start = response.find('{')
        end   = response.rfind('}') + 1
        if start >= 0 and end > start:
            result = _safe_json_loads(response[start:end])
            score = float(result.get('score', 0))
            result['score'] = _sum_subpart_scores(result.get('feedback', ''), score, max_marks)
            return result
        return {
            "score": 0,
            "feedback": f"Error: No JSON in response preview: {response[:500]}",
            "reasoning": response[:2000],
        }
    except json.JSONDecodeError as e:
        return {
            "score": 0,
            "feedback": f"Error: Invalid JSON – {e}",
            "reasoning": response[:2000],
        }


# MCP tool handlers 

async def grade_student_answer(args: Dict[str, Any]) -> list[TextContent]:
    """Grade a single student answer (MCP tool handler)."""
    from store_parsed_answers import query_official_answers

    exam_id        = args["exam_id"]
    question_number = args["question_number"]
    student_answer = args["student_answer"]
    grading_mode   = args.get("grading_mode", "ocr_tolerant")
    model          = args.get("model", OLLAMA_MODEL)
    few_shot_examples = args.get("few_shot_examples", None)

    try:
        official_data = query_official_answers(exam_id, DB_PATH)
        if not official_data:
            return [TextContent(type="text", text=json.dumps({
                "success": False,
                "error": (f"Official answer for exam {exam_id} not found. "
                          "Import it first with parse_answer_sheet."),
            }, indent=2, ensure_ascii=False))]

        question_data = None
        for q in official_data['questions']:
            if str(q.get('question_number', '')) == str(question_number):
                question_data = q
                break

        if not question_data:
            norm_map = build_normalized_map(
                official_data.get('questions', []), key='question_number'
            )
            norm_qn = normalize_question_number(question_number)
            if norm_qn and norm_qn in norm_map:
                question_data = norm_map[norm_qn]
                question_number = question_data.get('question_number', question_number)

            if not question_data and norm_qn:
                m = re.match(r"^(\d+)", norm_qn)
                if m and m.group(1) in norm_map:
                    question_data = norm_map[m.group(1)]
                    print(f"[INFO] Found parent Q{question_data.get('question_number')} "
                          f"for sub-question {question_number}", file=sys.stderr)

        if not question_data:
            return [TextContent(type="text", text=json.dumps({
                "success": False,
                "error": (f"Question {question_number} not found "
                          f"(norm={normalize_question_number(question_number)}), "
                          f"available: {[q.get('question_number') for q in official_data.get('questions', [])]}"),
            }, indent=2, ensure_ascii=False))]

        official_answer = question_data['answer_text']
        max_marks       = question_data['total_marks']

        q_type = str(question_data.get('question_type', '')).lower()
        if 'true' in q_type or 'false' in q_type or 'tf' in q_type:
            grading_mode = 'true_false'

        grading_result = await grade_with_ollama(
            student_answer=student_answer,
            official_answer=official_answer,
            question_number=question_number,
            max_marks=max_marks,
            model=model,
            prompt_mode=grading_mode,
            few_shot_examples=few_shot_examples,
        )

        return [TextContent(type="text", text=json.dumps({
            "success":         True,
            "exam_id":         exam_id,
            "question_number": question_number,
            "max_marks":       max_marks,
            "score":           grading_result.get("score", 0),
            "feedback":        grading_result.get("feedback", ""),
            "reasoning":       grading_result.get("reasoning", ""),
            "grading_mode":    grading_mode,
            "model":           model,
            "student_answer":  student_answer,
            "official_answer": official_answer,
        }, indent=2, ensure_ascii=False))]

    except Exception as e:
        import traceback
        return [TextContent(type="text", text=json.dumps({
            "success":   False,
            "error":     f"Error during grading: {e}",
            "traceback": traceback.format_exc(),
        }, indent=2, ensure_ascii=False))]


def _extract_answer_snippet(full_context: str, question_number: str, max_len: int = 500) -> str:
    """
    Extract per-question student answer from full OCR context.

    Handles all common formats:
      • Q-prefix same-line   : "Q1 T"  / "Q1: False" / "Q.1 T" / "Q 1 T"
      • Q-prefix next-line   : "Q1\nTrue"
      • Q-prefix multi-line  : "Q11\nLorem ipsum...\n..."
      • Numbered same-line   : "1) T" / "1. True"  (no Q prefix)
      • Numbered multi-line  : "2.\n(a) f(x)=...\n(b) ..."
    """
    import re
    qn = str(question_number).strip()

    # Stop boundary: next Q-label  OR  next numbered item  OR  page sep
    # Also stop when any line CONTAINS a Q+number (e.g. "Section B. Q11")
    _STOP = (
        r'(?='
        r'\n\s*[Qq]\s*[.\s]?\d'            # line starting with Q-label
        r'|\n[^\n]*\bQ\s*\d+\b'            # any line containing Q11, Q 12 ...
        r'|\n\s*[-*\u2022]?\s*\d+\s*[.)]\s'  # next numbered item  2) / 2. / - 2) / * 2)
        r'|\n\s*(?:---\s*)?[Pp]age\s+\d'    # page separator
        r'|\Z'
        r')'
    )

    # ── Pattern 1: Q-prefix  (Q1 / Q.1 / Q 1 / Q1: / Q1)
    # \b after qn prevents Q1 from matching inside Q11
    _q_label = rf'(?:^|\n)\s*[Qq]\s*[.\s]?{re.escape(qn)}\b\s*[.:)]?\s*'
    m = re.search(_q_label + r'([^\n]*)' + r'(.*?)' + _STOP,
                  full_context, re.DOTALL | re.IGNORECASE)
    if m:
        inline    = m.group(1).strip()
        multiline = m.group(2).strip()
        snippet   = (inline + ('\n' + multiline if multiline else '')).strip()
        if snippet:
            return snippet[:max_len] + ('...' if len(snippet) > max_len else '')

    # ── Pattern 2: plain numbered  "1)" or "1." at start of line (no Q prefix)
    # Allow optional leading chars like $$ (LaTeX math mode marker) or bullet "- "
    _n_label = rf'(?:^|\n)\s*[-*\u2022]?\s*[$]*{re.escape(qn)}\s*[.)]\s*'
    m = re.search(_n_label + r'([^\n]*)' + r'(.*?)' + _STOP,
                  full_context, re.DOTALL | re.IGNORECASE)
    if m:
        inline    = m.group(1).strip()
        multiline = m.group(2).strip()
        snippet   = (inline + ('\n' + multiline if multiline else '')).strip()
        if snippet:
            return snippet[:max_len] + ('...' if len(snippet) > max_len else '')

    # ── Fallback: grab the Q-label line and strip the prefix
    loose = re.search(
        rf'(?:^|\n)([Qq]\s*[.\s]?{re.escape(qn)}\b[^\n]*)', full_context, re.IGNORECASE
    )
    if loose:
        label_stripped = re.sub(
            rf'^[Qq]\s*[.\s]?{re.escape(qn)}\b[.:)]?\s*', '', loose.group(1)
        ).strip()
        if label_stripped:
            return label_stripped[:max_len]

    return ''


async def _batch_grade_logic(args: Dict[str, Any], job_id: str = None) -> dict:
    """Core batch-grading logic. Returns a plain dict (not TextContent).
    Called by batch_grade_exam (sync wrapper) and process_batch_grade_job (async job).
    """
    from store_parsed_answers import query_official_answers

    exam_id           = args["exam_id"]
    student_answers   = args["student_answers"]
    grading_mode      = args.get("grading_mode", "ocr_tolerant")
    model             = args.get("model", OLLAMA_MODEL)
    full_page_context = args.get("full_page_context", "")
    page_images_b64   = [img for img in args.get("page_images_b64", []) if img]
    few_shot_examples = args.get("few_shot_examples", None)

    results           = []
    total_score       = 0
    matched_max_marks = 0

    # Normalise + merge student answer keys
    normalised: Dict[str, Any] = {}
    for qn_raw, ans in student_answers.items():
        norm = normalize_question_number(qn_raw)
        key  = norm or str(qn_raw)
        cur_text = ans.get("answer_text", "") if isinstance(ans, dict) else str(ans)
        if key in normalised:
            prev = normalised[key]
            if isinstance(prev, dict):
                prev["answer_text"] = (
                    prev.get("answer_text", "") + f"\n\n[Continuation]:\n{cur_text}"
                )
            else:
                normalised[key] = str(prev) + f"\n\n[Continuation]:\n{cur_text}"
        else:
            normalised[key] = ans

    # Get official total marks
    official_total_max = 0
    official_data      = None
    try:
        official_data = query_official_answers(exam_id, DB_PATH)
        if isinstance(official_data, dict):
            qs = official_data.get("questions", [])
            official_total_max = sum(
                float(q.get("total_marks", 0) or 0)
                for q in qs if isinstance(q, dict)
            )
            print(f"[DEBUG] Official answers for '{exam_id}': "
                  f"{len(qs)} questions, total={official_total_max} marks",
                  file=sys.stderr)
    except Exception as e:
        print(f"[DEBUG] Failed to query official answers: {e}", file=sys.stderr)

    questions_to_grade = (
        [str(q.get("question_number")) for q in official_data["questions"]]
        if official_data and official_data.get("questions")
        else list(normalised.keys())
    )

    for q_idx, question_number in enumerate(questions_to_grade, 1):
        # Update job progress so the client can show "Grading Q3/10"
        if job_id and job_id in server_state.jobs:
            server_state.jobs[job_id]["message"] = (
                f"Grading Q{question_number} ({q_idx}/{len(questions_to_grade)})"
            )

        norm_qn  = normalize_question_number(question_number)
        stu_data = normalised.get(norm_qn) or normalised.get(question_number)

        answer_text = ""
        question_found_in_parse = stu_data is not None
        if stu_data:
            if isinstance(stu_data, dict):
                answer_text = stu_data.get("answer_text", "")
                for sub in stu_data.get("sub_answers", []):
                    sn  = sub.get("sub_number", "")
                    st_ = sub.get("answer_text", "")
                    answer_text += f"\n{sn} {st_}".rstrip()
            else:
                answer_text = str(stu_data)

        cur_mode     = grading_mode
        use_fallback = False
        if not answer_text.strip():
            if question_found_in_parse:
                # Parser found the Q label but answer is empty → student left blank.
                print(f"[INFO] Q{question_number} label found but answer empty "
                      f"→ grading as blank (no fallback).", file=sys.stderr)
            elif page_images_b64:
                # Parser missed the question AND we have page images → vision grading.
                print(f"[INFO] Q{question_number} not in parsed output "
                      f"→ Vision Fallback ({len(page_images_b64)} pages).", file=sys.stderr)
                cur_mode     = "vision"
                use_fallback = True
            elif full_page_context:
                # Try to extract just the relevant snippet first.
                snippet = _extract_answer_snippet(full_page_context, str(question_number))
                if snippet:
                    print(f"[INFO] Q{question_number} not in parsed output "
                          f"→ Snippet Fallback ({len(snippet)} chars).", file=sys.stderr)
                    answer_text = snippet
                else:
                    # Snippet extraction failed — use a truncated page context (max 800 chars).
                    print(f"[INFO] Q{question_number} not in parsed output "
                          f"→ Context-Aware Fallback (truncated, no snippet found).",
                          file=sys.stderr)
                    answer_text = full_page_context[:2000]
                cur_mode     = "context_aware"
                use_fallback = True

        # Vision path 
        if cur_mode == "vision":
            official_data_q = query_official_answers(exam_id, DB_PATH)
            _qdata = None
            if official_data_q:
                for _q in official_data_q.get("questions", []):
                    if str(_q.get("question_number", "")) == str(question_number):
                        _qdata = _q
                        break
            if _qdata:
                _vision_result = await grade_with_ollama_vision(
                    images_b64=page_images_b64,
                    official_answer=_qdata["answer_text"],
                    question_number=str(question_number),
                    max_marks=int(_qdata["total_marks"]),
                    model=model,
                )
                rdata = {
                    "success":         True,
                    "exam_id":         exam_id,
                    "question_number": str(question_number),
                    "max_marks":       int(_qdata["total_marks"]),
                    "score":           _vision_result.get("score", 0),
                    "feedback":        _vision_result.get("feedback", ""),
                    "reasoning":       _vision_result.get("reasoning", ""),
                    "grading_mode":    "vision",
                    "model":           model,
                    "student_answer":  "[Vision graded – see page image]",
                    "official_answer": _qdata["answer_text"],
                }
            else:
                rdata = {
                    "success": False,
                    "question_number": str(question_number),
                    "error": "Official answer not found for vision grading.",
                }
        else:
            # Normal text path 
            grade_args = {
                "exam_id":            exam_id,
                "question_number":    str(question_number),
                "student_answer":     answer_text,
                "grading_mode":       cur_mode,
                "model":              model,
                "few_shot_examples":  few_shot_examples,
            }
            grade_resp = await grade_student_answer(grade_args)
            rdata      = json.loads(grade_resp[0].text)

        if rdata.get("success"):
            rdata["grading_mode_used"] = cur_mode
            # Confidence: based on OCR data availability
            _orig_answer = answer_text if not use_fallback else ""
            if stu_data and answer_text.strip() and not use_fallback:
                rdata["confidence"] = "high"    # OCR parsed a real answer
            elif full_page_context.strip():
                rdata["confidence"] = "medium"  # fallback to full page context
            else:
                rdata["confidence"] = "low"     # no OCR data at all
            # Always store a clean per-question snippet for display
            _display_ans = rdata.get("student_answer", answer_text)
            if full_page_context and (
                _display_ans == full_page_context or len(_display_ans) > 500
            ):
                _snippet = _extract_answer_snippet(full_page_context, str(question_number))
                if _snippet:
                    rdata["student_answer"] = _snippet
                elif answer_text and answer_text != full_page_context:
                    rdata["student_answer"] = answer_text
                else:
                    _preview = full_page_context.strip()[:300]
                    if len(full_page_context.strip()) > 300:
                        _preview += "..."
                    rdata["student_answer"] = f"[AI used full page context]\n{_preview}"
            elif not _display_ans:
                rdata["student_answer"] = answer_text
            results.append(rdata)
            total_score       += rdata.get("score", 0)
            matched_max_marks += rdata.get("max_marks", 0)
        else:
            results.append({
                "success":         False,
                "question_number": question_number,
                "error":           rdata.get("error", "Unknown error"),
            })

    total_max = official_total_max if official_total_max > 0 else matched_max_marks
    return {
        "success":          True,
        "exam_id":          exam_id,
        "total_questions":  len(questions_to_grade),
        "graded_questions": len([r for r in results if r.get("success")]),
        "total_score":      total_score,
        "total_max_marks":  total_max,
        "percentage":       round(total_score / total_max * 100, 1) if total_max > 0 else 0,
        "results":          results,
        "grading_mode":     grading_mode,
        "model":            model,
    }


async def batch_grade_exam(args: Dict[str, Any]) -> list[TextContent]:
    """Batch-grade all questions in an exam (MCP tool handler — thin wrapper)."""
    try:
        result = await _batch_grade_logic(args)
        return [TextContent(type="text", text=json.dumps(result, indent=2, ensure_ascii=False))]
    except Exception as e:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error":   f"Error during batch grading: {e}",
        }, indent=2, ensure_ascii=False))]
