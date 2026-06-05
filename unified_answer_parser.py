#!/usr/bin/env python3
"""
Unified Official Answer Parser
Supports two methods to output the same structured format:
1. Vision LLM (Azure GPT-4 Vision) - Directly recognize + parse from PDF images
2. OCR + AI Parser (PaddleOCR + DeepSeek) - OCR first, then parse

Output format unified as:
{
  "exam_id": "COMP3211_2024_Quiz",
  "source_method": "vision_llm" or "ocr_parser",
  "questions": [
    {
      "question_number": "Q1",
      "question_type": "multiple_choice",
      "sub_questions": [
        {
          "sub_number": "(a)",
          "marks": 2,
          "answer_text": "...",
          "grading_conditions": "Any two, 2 marks each"
        }
      ],
      "total_marks": 10
    }
  ]
}
"""
import os
import sys
import json
import base64
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Any
from openai import AzureOpenAI
import fitz  # PyMuPDF
import requests

# Import existing modules
from unified_ocr import UnifiedOCR
from parse_answers_with_ai import parse_answers_with_deepseek, fix_common_ocr_errors
# MCP Silent Mode - Controlled by environment variable
MCP_SILENT = os.getenv("MCP_SILENT_MODE", "false").lower() == "true"

def _print(*args, **kwargs):
    """Log to file for debugging"""
    try:
        log_path = Path(__file__).parent / "server_debug.log"
        with open(log_path, "a", encoding="utf-8") as f:
            msg = " ".join(str(arg) for arg in args)
            f.write(msg + "\n")
    except Exception:
        pass
        
    import sys
    print(*args, file=sys.stderr, **kwargs)



class UnifiedAnswerParser:
    """Unified Answer Parser"""
    
    def __init__(self):
        """Initialize parser"""
        # Azure OpenAI Vision Configuration (read from env; do NOT hardcode secrets)
        azure_api_key = (
            os.getenv("AZURE_OPENAI_API_KEY")
            or os.getenv("AZURE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
        azure_base_url = os.getenv(
            "AZURE_OPENAI_BASE_URL",
            "https://comp.azure-api.net/azure/openai/deployments/gpt4o",
        )

        self.vision_client = None
        if azure_api_key:
            self.vision_client = AzureOpenAI(
                api_key=azure_api_key,
                api_version=azure_api_version,
                base_url=azure_base_url,
            )
        
        # OCR Instance
        self.ocr = UnifiedOCR()
    
    def parse_with_vision_llm(self, pdf_path: str, page_num: int = 0, 
                             exam_id: str = None) -> Dict:
        """
        Method 1: Use Azure GPT-4 Vision to directly parse PDF images
        
        Args:
            pdf_path: PDF file path
            page_num: Page number (0-based)
            exam_id: Exam ID (optional, extracted from filename if not provided)
        
        Returns:
            Unified format parsing result
        """
        _print(f"\n[Method 1: Vision LLM]")
        _print(f"Processing: {Path(pdf_path).name}, Page {page_num + 1}")

        if self.vision_client is None:
            _print("[ERR] Azure Vision client not configured. Set AZURE_OPENAI_API_KEY (and optionally AZURE_OPENAI_BASE_URL/AZURE_OPENAI_API_VERSION).")
            return None
        
        # Extract Exam ID
        if not exam_id:
            exam_id = self._extract_exam_id_from_filename(pdf_path)
        
        # Convert PDF page to image
        doc = fitz.open(pdf_path)
        page = doc[page_num]
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))  # 2x zoom
        img_bytes = pix.tobytes("png")
        doc.close()
        
        # Base64 encode
        base64_image = base64.b64encode(img_bytes).decode('utf-8')
        
        # Construct Vision LLM Prompt
        prompt = self._get_vision_parsing_prompt()
        
        _print("Calling Azure GPT-4 Vision API...")
        
        try:
            response = self.vision_client.chat.completions.create(
                model=os.getenv("AZURE_OPENAI_MODEL", "gpt4o"),
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=4000,
                temperature=0.1
            )
            
            result_text = response.choices[0].message.content
            
            # Extract and validate JSON
            parsed_result = self._extract_json_from_response(result_text)
            parsed_result = self._validate_parsed_result(parsed_result, exam_id, "vision_llm", pdf_path, page_num)
            
            if parsed_result:
                _print(f"[OK] Parsed {len(parsed_result.get('questions', []))} questions")
                return parsed_result
            else:
                _print("[ERR] Failed to extract JSON from Vision LLM response (missing required fields)")
                return None
                
        except Exception as e:
            _print(f"[ERR] Vision LLM API error: {e}")
            return None

    def parse_with_ocr_vllm(self, pdf_path: str, page_num: int = 0,
                            exam_id: str = None, ocr_type: str = 'official-paddle',
                            fix_ocr: bool = True) -> Optional[Dict]:
        """
        Method 3: OCR + vLLM Parser (PaddleOCR -> vLLM OpenAI-compatible API)

        Env vars:
          - VLLM_BASE_URL: e.g. http://localhost:8000
          - VLLM_MODEL: model name
          - VLLM_API_KEY: optional bearer token
          - VLLM_MAX_TOKENS: optional (default 4000)
          - VLLM_TEMPERATURE: optional (default 0.1)
        """
        _print(f"\n[Method 3: OCR + vLLM Parser]")
        _print(f"Processing: {Path(pdf_path).name}, Page {page_num + 1}")
        _print(f"OCR Engine: PaddleOCR ({ocr_type})")

        vllm_base_url = os.getenv("VLLM_BASE_URL", "").strip()
        vllm_model = os.getenv("VLLM_MODEL", "").strip()
        vllm_api_key = os.getenv("VLLM_API_KEY", "").strip()
        max_tokens = int(os.getenv("VLLM_MAX_TOKENS", "4000"))
        temperature = float(os.getenv("VLLM_TEMPERATURE", "0.1"))

        if not vllm_base_url or not vllm_model:
            _print("[ERR] vLLM not configured. Set VLLM_BASE_URL and VLLM_MODEL (and optionally VLLM_API_KEY).")
            return None

        if not exam_id:
            exam_id = self._extract_exam_id_from_filename(pdf_path)

        _print("Step 1: PaddleOCR text extraction...")
        ocr_result = self.ocr.process_pdf(
            pdf_path=pdf_path,
            answer_type=ocr_type,
            page_num=page_num,
            output_dir=str(Path("temp_ocr")),
            output_format='text'
        )

        if not ocr_result or not isinstance(ocr_result, dict) or not ocr_result.get('text'):
            _print("[ERR] OCR failed")
            return None

        ocr_text = ocr_result.get('text', '')
        if fix_ocr:
            _print("Fixing common OCR errors...")
            ocr_text = fix_common_ocr_errors(ocr_text)

        _print("Step 2: AI parsing with vLLM...")
        prompt = self._get_text_parsing_prompt()

        url = vllm_base_url.rstrip('/') + "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if vllm_api_key:
            headers["Authorization"] = f"Bearer {vllm_api_key}"

        payload = {
            "model": vllm_model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt + "\n\nOCR Text:\n" + ocr_text,
                }
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=180)
            if resp.status_code != 200:
                _print(f"[ERR] vLLM HTTP {resp.status_code}: {resp.text[:500]}")
                return None
            data = resp.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            parsed = self._extract_json_from_response(content)
            parsed = self._validate_parsed_result(parsed, exam_id, "vllm_parser", pdf_path, page_num)
            if parsed:
                _print(f"[OK] Parsed {len(parsed.get('questions', []))} questions")
            else:
                _print("[ERR] Failed to extract/validate JSON from vLLM response")
            return parsed
        except Exception as e:
            _print(f"[ERR] vLLM parsing error: {e}")
            return None
    
    def parse_with_ocr_ai(self, pdf_path: str, page_num: int = 0,
                         exam_id: str = None, ocr_type: str = 'handwritten',
                         temp_dir: str = "temp_ocr",
                         skip_chandra_shortcut: bool = False) -> Dict:
        """
        Method 2: Pure OCR + AI Parser (PaddleOCR -> DeepSeek)
        
        Args:
            pdf_path: PDF file path
            page_num: Page number
            exam_id: Exam ID
            ocr_type: OCR type (PaddleOCR only)
                     'official-paddle' - PaddleOCR without preprocessing (official answer)
                     'handwritten' - PaddleOCR + preprocessing (student handwritten)
            temp_dir: Temporary directory
        
        Returns:
            Unified format parsing result
        
        Note:
            This method uses pure OCR (PaddleOCR) only, never Vision LLM.
            Requires paddlepaddle: pip install paddlepaddle paddleocr
        """
        _print(f"\n[Method 2: Pure OCR + AI Parser]")
        _print(f"Processing: {Path(pdf_path).name}, Page {page_num + 1}")
        _print(f"OCR Engine: PaddleOCR ({ocr_type})")
        
        # Extract Exam ID
        if not exam_id:
            exam_id = self._extract_exam_id_from_filename(pdf_path)
        
        # Create temp directory
        temp_path = Path(temp_dir)
        temp_path.mkdir(exist_ok=True)
        
        # Step 1: Pure OCR extraction (PaddleOCR only)
        _print(f"Step 1: OCR text extraction (page {page_num + 1})...")
        try:
            ocr_result = self.ocr.process_pdf(
                pdf_path=pdf_path,
                answer_type=ocr_type,
                page_num=page_num,
                output_dir=str(temp_path),
                output_format='text'
            )
        except Exception as e:
            _print(f"[ERR] OCR crashed: {e}")
            return None
        
        if not ocr_result or not ocr_result.get('text'):
            _print(f"[ERR] OCR failed for page {page_num + 1}: no text returned")
            _print(f"[DEBUG] ocr_result type: {type(ocr_result)}")
            if ocr_result:
                _print(f"[DEBUG] ocr_result keys: {list(ocr_result.keys()) if isinstance(ocr_result, dict) else 'not a dict'}")
            return None
        
        # Shortcut for Chandra: If already parsed, return immediately
        if ocr_result.get('parsed_answers') and not skip_chandra_shortcut:
            _print(f"[OK] Chandra returned pre-parsed answers ({len(ocr_result['parsed_answers'])} items)")
            # Wrap in expected format
            result_wrapper = {
                "exam_id": exam_id or "unknown",
                "questions": [],
                "raw_ocr_text": ocr_result.get('text', ""),  # Preserve Markdown
                "ocr_image_path": ocr_result.get('image_path', ""),
                "ocr_text_path": ocr_result.get('text_file_path', ""),
                "layout_image_path": ocr_result.get("layout_image_path", "")
            }
            # Convert simple Chandra format [{'Qn': 1, 'Ans': '...'}] to full schema
            # Use simple string conversion as fallback if utility missing
            try:
                from question_number_utils import extract_question_number
            except ImportError:
                def extract_question_number(s): return str(s)

            for item in ocr_result['parsed_answers']:
                qn_str = str(item.get('Qn', ''))
                qn_num = extract_question_number(qn_str) if qn_str else str(len(result_wrapper['questions']) + 1)
                
                ans_text = item.get('Ans', '').strip()
                
                q_obj = {
                    "question_number": str(qn_num),
                    "question_type": "open_ended",
                    "sub_questions": [
                         {
                            "sub_number": "",
                            "marks": 0,
                            "answer_text": ans_text,
                            "grading_conditions": ""
                        }
                    ],
                    "total_marks": 0
                }
                result_wrapper['questions'].append(q_obj)
            return result_wrapper

        # Save OCR text to temp file
        run_tag = f"{Path(pdf_path).stem}_p{page_num + 1}_{uuid.uuid4().hex[:8]}"
        txt_file = temp_path / f"temp_ocr_{run_tag}.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(ocr_result['text'])
        
        _print(f"OCR text saved: {txt_file}")
        _print(f"Text length: {len(ocr_result['text'])} characters")
        
        # Step 2: AI Parsing
        from config import OLLAMA_MODEL
        _print(f"Step 2: AI parsing with {OLLAMA_MODEL} (page {page_num + 1})...")
        parsed_json_path = temp_path / f"temp_ocr_{run_tag}_parsed.json"
        try:
            parsed_result = parse_answers_with_deepseek(
                text_path=str(txt_file),
                model=OLLAMA_MODEL,
                output_path=str(parsed_json_path),
                fix_ocr=True,
                page_num=page_num + 1
            )
            
            # Check result validity
            if not parsed_result:
                _print(f"[WARN] DeepSeek returned None for page {page_num + 1}, trying to read saved JSON...")
                # Only read the JSON produced in THIS run (avoid stale cross-PDF mixing)
                if parsed_json_path.exists():
                    with open(parsed_json_path, 'r', encoding='utf-8') as f:
                        parsed_result = json.load(f)
                    _print(f"[OK] Loaded from {parsed_json_path}")
                else:
                    _print(f"[ERR] No saved JSON found at {parsed_json_path}")
                    _print(f"[ERR] DeepSeek failed: returned None and no saved JSON file")
                    _print(f"[HINT] Possible reasons:")
                    _print(f"       1. DeepSeek timeout (text too long: {len(ocr_result.get('text', ''))} chars)")
                    _print(f"       2. DeepSeek returned non-JSON content")
                    _print(f"       3. Ollama connection failed")
                    # Do not clean txt_file, keep for debugging
                    # txt_file.unlink(missing_ok=True)
                    return None
            
            # Fault tolerance: DeepSeek might return wrong format
            if parsed_result:
                # Case 1: Correct format {"questions": [...]}
                if 'questions' in parsed_result:
                    pass  # Format correct
                # Case 2: Wrong format {"question": "Q12", "sub_questions": [...]}
                elif 'question' in parsed_result and 'sub_questions' in parsed_result:
                    _print(f"[WARN] DeepSeek returned wrong format (single question object), converting...")
                    # Convert to correct format
                    q_num = parsed_result.get('question', 'Q?')
                    sub_qs = parsed_result.get('sub_questions', [])
                    
                    # Convert sub_questions format
                    converted_subs = []
                    for sq in sub_qs:
                        if isinstance(sq, dict):
                            sub_num = sq.get('number', sq.get('sub_number', ''))
                            ans_text = sq.get('answer_text', '')
                            marks = sq.get('marks', 1)
                            converted_subs.append({
                                "sub_number": str(sub_num),
                                "marks": marks,
                                "answer_text": ans_text
                            })
                    
                    # Reconstruct to correct format
                    parsed_result = {
                        "questions": [{
                            "question_number": q_num,
                            "question_type": "short_answer",
                            "sub_questions": converted_subs,
                            "total_marks": sum(sq.get('marks', 1) for sq in converted_subs)
                        }]
                    }
                    _print(f"[OK] Converted to standard format: {q_num} with {len(converted_subs)} sub-questions")
                else:
                    _print(f"[ERR] Unknown JSON format from DeepSeek for page {page_num + 1}")
                    _print(f"[DEBUG] Keys: {list(parsed_result.keys())}")
                    _print(f"[DEBUG] Parsed result (first 500 chars): {str(parsed_result)[:500]}")
                    # Keep wrong parsed JSON for debugging
                    # txt_file.unlink(missing_ok=True)
                    # parsed_json_path.unlink(missing_ok=True)
                    return None
                
                # Explode True/False table questions (process before returning)
                questions = parsed_result.get("questions", [])
                orig_count = len(questions)
                
                # Attempt to explode T/F table
                questions = self._explode_true_false_table_questions(questions)
                
                # If still 1 question after explosion, but has many sub_questions and looks like T/F
                # Attempt forced explosion
                if len(questions) == 1:
                    q = questions[0]
                    sub_qs = q.get("sub_questions", [])
                    # If more than 5 sub-questions and look like numeric numbering
                    if len(sub_qs) >= 5:
                        _print(f"[INFO] Detected single question with {len(sub_qs)} sub-questions. Attempting forced explosion...")
                        # Force each sub_question to be an independent question
                        new_questions = []
                        for sq in sub_qs:
                            sub_num = sq.get("sub_number", "").strip("()")
                            # If sub_number is digit, treat as question number
                            if sub_num.isdigit():
                                new_questions.append({
                                    "question_number": sub_num,
                                    "question_type": "true_false", # Assume T/F as long lists usually are
                                    "sub_questions": [sq],
                                    "total_marks": sq.get("marks", 1)
                                })
                        
                        if len(new_questions) > 0:
                            questions = new_questions
                            _print(f"[OK] Forced explosion successful: {len(questions)} questions created")

                parsed_result["questions"] = questions
                
                if len(questions) != orig_count:
                    _print(f"[INFO] Exploded T/F table: {orig_count} → {len(questions)} questions")
                
                # Add metadata
                parsed_result["source_method"] = "ocr_parser"
                parsed_result["exam_id"] = exam_id
                parsed_result["source_file"] = Path(pdf_path).name
                parsed_result["page_number"] = page_num + 1
                parsed_result["ocr_type"] = ocr_type
                parsed_result["raw_ocr_text"] = ocr_result.get("text", "")
                parsed_result["ocr_image_path"] = ocr_result.get("image_path", "")
                parsed_result["ocr_text_path"] = ocr_result.get("text_file_path", "")
                
                _print(f"[OK] Parsed {len(parsed_result['questions'])} questions from page {page_num + 1}")
                
                # Clean temp files (success case)
                # txt_file.unlink(missing_ok=True)
                # parsed_json_path.unlink(missing_ok=True)
                
                return parsed_result
            else:
                _print(f"[ERR] AI parsing failed or no questions found for page {page_num + 1}")
                # Clean temp files (failure case)
                # txt_file.unlink(missing_ok=True)
                # parsed_json_path.unlink(missing_ok=True)
                return None
                
        except requests.exceptions.ReadTimeout as e:
            _print(f"[ERR] DeepSeek timeout for page {page_num + 1}: {e}")
            _print(f"[HINT] Text may be too long ({len(ocr_result['text'])} chars). Try vllm_parser or vision_llm.")
            txt_file.unlink(missing_ok=True)
            parsed_json_path.unlink(missing_ok=True)
            return None
        except Exception as e:
            _print(f"[ERR] AI parsing error for page {page_num + 1}: {e}")
            import traceback
            _print(traceback.format_exc())
            txt_file.unlink(missing_ok=True)
            parsed_json_path.unlink(missing_ok=True)
            return None
    
    def parse_complete_exam(self, pdf_path: str, method: str = 'vision_llm',
                           exam_id: str = None, output_file: str = None,
                           ocr_type: str = 'official-paddle') -> Dict:
        """
        Parse complete exam (multi-page)
        
        Args:
            pdf_path: PDF path
            method: 'vision_llm' or 'ocr_parser'
            exam_id: Exam ID
            output_file: Output JSON file path (optional)
            ocr_type: OCR type (only used when method='ocr_parser')
        
        Returns:
            Merged parsing result of all pages
        """
        _print(f"\n{'='*60}")
        _print(f"Parsing Complete Exam: {Path(pdf_path).name}")
        _print(f"Method: {method}")
        _print(f"{'='*60}")
        
        # Get total pages
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        doc.close()
        
        _print(f"Total pages: {total_pages}")
        
        # Extract Exam ID
        if not exam_id:
            exam_id = self._extract_exam_id_from_filename(pdf_path)
        
        # Parse all pages
        all_questions = []
        last_question_num = None
        
        for page_num in range(total_pages):
            _print(f"\n--- Page {page_num + 1}/{total_pages} ---")
            
            if method == 'vision_llm':
                result = self.parse_with_vision_llm(pdf_path, page_num, exam_id)
            elif method == 'ocr_parser':
                result = self.parse_with_ocr_ai(pdf_path, page_num, exam_id, ocr_type)
            elif method == 'chandra':
                result = self.parse_with_ocr_ai(pdf_path, page_num, exam_id, 'chandra',
                                                skip_chandra_shortcut=True)
            elif method == 'vllm_parser':
                result = self.parse_with_ocr_vllm(pdf_path, page_num, exam_id, ocr_type)
            else:
                _print(f"[ERR] Unknown method: {method}")
                continue
            
            if result and 'questions' in result:
                page_qs = result['questions']
                processed_qs = []
                
                for q in page_qs:
                    qn = q.get('question_number', '')
                    if str(qn).upper() == 'CONTINUATION':
                        if last_question_num:
                            # Find target question to merge into
                            target_q = None
                            for existing_q in reversed(all_questions):
                                if existing_q.get('question_number') == last_question_num:
                                    target_q = existing_q
                                    break
                            
                            if target_q:
                                _print(f"  [INFO] Merging CONTINUATION into {last_question_num}")
                                target_q.setdefault('sub_questions', []).extend(q.get('sub_questions', []))
                                target_q['total_marks'] = (target_q.get('total_marks') or 0) + (q.get('total_marks') or 0)
                            else:
                                _print(f"  [WARN] CONTINUATION found but target {last_question_num} not found.")
                        else:
                            _print(f"  [WARN] CONTINUATION found but no last_question_num.")
                    else:
                        processed_qs.append(q)
                        last_question_num = qn
                
                all_questions.extend(processed_qs)
                _print(f"[OK] Page {page_num + 1}: {len(processed_qs)} new questions (merged {len(page_qs)-len(processed_qs)})")
            else:
                _print(f"[WARN] Page {page_num + 1}: No questions extracted")
        
        # Explode True/False table questions (e.g. Q1-Q10 split into Q1, Q2, ..., Q10)
        _print(f"\nExploding True/False tables...")
        all_questions = self._explode_true_false_table_questions(all_questions)
        
        # Merge results
        final_result = {
            "exam_id": exam_id,
            "source_method": method,
            "source_file": Path(pdf_path).name,
            "total_pages": total_pages,
            "questions": all_questions
        }
        
        _print(f"\n{'='*60}")
        _print(f"[DONE] Total questions extracted: {len(all_questions)}")
        _print(f"{'='*60}")
        
        # Save to file
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(final_result, f, ensure_ascii=False, indent=2)
            _print(f"Saved to: {output_file}")
        
        return final_result
    
    def _get_vision_parsing_prompt(self) -> str:
        """Get parsing prompt for Vision LLM"""
        return """You are an expert in parsing exam answer sheets.

Please analyze this exam answer sheet image and extract all questions into structured JSON format.

Extract for each question:
1. question_number (e.g., "Q1", "Q2", "1")
2. question_type ("multiple_choice", "true_false", "short_answer", "sequence")
3. sub_questions (list all sub-parts like (a), (b), (c))
4. total_marks (total marks for the question)
5. sub_marks (marks for each sub-question if specified)
6. answer_text (FULL answer content, do not truncate)
7. grading_conditions (special grading rules like "Any two of the above, 2 marks each")

IMPORTANT:
- Extract COMPLETE answer text for each sub-question
- For True/False questions: include both question text AND T/F answer
- For sequence/ordering questions: include full sequence like "c), a), d), b)"
- Extract grading conditions that appear AFTER each sub-question
- If no grading condition exists, set to empty string ""

Output ONLY valid JSON in this structure:
{
  "exam_id": "<detected exam identifier>",
  "questions": [
    {
      "question_number": "Q1",
      "question_type": "multiple_choice",
      "sub_questions": [
        {
          "sub_number": "(a)",
          "marks": 2,
          "answer_text": "Full answer text here",
          "grading_conditions": "Any two, 2 marks each"
        }
      ],
      "total_marks": 10
    }
  ]
}

Do NOT include any explanations, only output the JSON.
"""

    def _get_text_parsing_prompt(self) -> str:
        """Get parsing prompt for Text LLM (vLLM) (requires JSON output only)"""
        return """You are an expert in parsing exam official answers from OCR text.

Task: Convert the OCR text into VALID JSON with the exact schema below.

Rules:
- Output ONLY JSON. No markdown, no commentary.
- If a question has sub-parts (a),(b),(c), put them in sub_questions.
- IMPORTANT: For True/False TABLE sections like "Questions 1 through 10" with a row of T/F answers,
  DO NOT treat it as one question with 10 sub_questions.
  Instead, output 10 separate question objects with question_number "1".."10", each with total_marks = 1.
  (You may put the single T/F answer in one sub_questions item or directly as the only sub_questions item.)
- If the OCR text is a vertical list like "Q1\\nT\\nQ2\\nF", treat "T" as the answer for Q1, "F" for Q2.
- Ensure "answer_text" is NOT empty. If you see "T" or "F", put it in "answer_text".
- Keep answer_text complete (do not truncate).
- If marks are unknown, set marks to 0 and total_marks to 0.

Required JSON schema:
{
    "exam_id": "<identifier>",
    "questions": [
        {
            "question_number": "1",
            "question_type": "multiple_choice|true_false|short_answer|sequence",
            "sub_questions": [
                {
                    "sub_number": "",
                    "marks": 1,
                    "answer_text": "T",
                    "grading_conditions": ""
                }
            ],
            "total_marks": 1
        }
    ]
}
"""

    def _explode_true_false_table_questions(self, questions: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        """Convert a True/False table represented as one question with many numeric sub_questions into per-number questions."""
        import re

        exploded: list[Dict[str, Any]] = []
        for q in questions:
            qt = str(q.get("question_type", "")).strip().lower()
            sub_qs = q.get("sub_questions") or []

            # Heuristic: a T/F table often appears as many numeric sub-questions.
            is_tf = (
                qt in {"true_false", "true/false", "tf"}
                or ("true" in qt and "false" in qt)
            )
            if not is_tf or not isinstance(sub_qs, list) or not sub_qs:
                exploded.append(q)
                continue

            numeric_subs: list[tuple[int, Dict[str, Any]]] = []
            for sq in sub_qs:
                if not isinstance(sq, dict):
                    continue
                raw = str(sq.get("sub_number", "")).strip()
                m = re.match(r"^\(?\s*(\d{1,3})\s*\)?$", raw)
                if not m:
                    continue
                numeric_subs.append((int(m.group(1)), sq))

            # Only explode when it really looks like a table section (e.g., 5+ numeric items)
            if len(numeric_subs) < 5:
                exploded.append(q)
                continue

            for num, sq in sorted(numeric_subs, key=lambda t: t[0]):
                ans_text = sq.get("answer_text") if isinstance(sq.get("answer_text"), str) else ""
                marks = sq.get("marks") if isinstance(sq.get("marks"), (int, float)) else 0
                if not isinstance(marks, (int, float)):
                    marks = 0
                if marks <= 0:
                    marks = 1

                exploded.append({
                    "question_number": str(num),
                    "question_type": "true_false",
                    "sub_questions": [
                        {
                            "sub_number": "",
                            "marks": marks,
                            "answer_text": ans_text,
                            "grading_conditions": sq.get("grading_conditions", "") if isinstance(sq.get("grading_conditions"), str) else "",
                        }
                    ],
                    "total_marks": marks,
                })

        return exploded

    def _validate_parsed_result(self, result: Optional[Dict], exam_id: str, source_method: str,
                                pdf_path: str, page_num: int) -> Optional[Dict]:
        """Validate and normalize parsed result, ensuring questions structure is complete"""
        if not isinstance(result, dict):
            return None
        questions = result.get("questions")
        if not isinstance(questions, list) or not questions:
            return None
        normalized_questions = []
        for q in questions:
            if not isinstance(q, dict):
                continue
            qn = q.get("question_number") or q.get("id")
            if not qn:
                continue
            sub_qs = q.get("sub_questions")
            if sub_qs is None:
                sub_qs = []
            if not isinstance(sub_qs, list):
                continue
            cleaned_subs = []
            for sq in sub_qs:
                if not isinstance(sq, dict):
                    continue
                sub_num = sq.get("sub_number") or sq.get("id") or ""
                ans_text = sq.get("answer_text") if isinstance(sq.get("answer_text"), str) else ""
                marks = sq.get("marks") if isinstance(sq.get("marks"), (int, float)) else sq.get("mark", 0)
                cleaned_subs.append({
                    "sub_number": sub_num,
                    "marks": marks if isinstance(marks, (int, float)) else 0,
                    "answer_text": ans_text,
                    "grading_conditions": sq.get("grading_conditions", "")
                })
            total_marks = q.get("total_marks")
            if not isinstance(total_marks, (int, float)):
                total_marks = 0
            normalized_questions.append({
                "question_number": str(qn),
                "question_type": q.get("question_type", "short_answer"),
                "sub_questions": cleaned_subs,
                "total_marks": total_marks
            })
        if not normalized_questions:
            return None

        # Normalize T/F table sections: ensure they become 1..N questions (not one Q1 with many sub-questions)
        normalized_questions = self._explode_true_false_table_questions(normalized_questions)

        return {
            "exam_id": exam_id,
            "source_method": source_method,
            "source_file": Path(pdf_path).name,
            "page_number": page_num + 1,
            "questions": normalized_questions
        }
    
    def _extract_json_from_response(self, text: str) -> Optional[Dict]:
        """Extract JSON from LLM response"""
        import re
        
        # Try direct parsing
        try:
            return json.loads(text)
        except:
            pass
        
        # Extract ```json``` code block
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # Extract content wrapped in {}
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except:
                pass
        
        return None
    
    def _extract_exam_id_from_filename(self, pdf_path: str) -> str:
        """Extract Exam ID from filename"""
        filename = Path(pdf_path).stem
        
        # Try extraction pattern: COMP3211_2024_Quiz
        import re
        match = re.search(r'([A-Z]+\d+).*?(\d{4})', filename)
        if match:
            course = match.group(1)
            year = match.group(2)
            # Check if contains Quiz/Exam/Test
            if 'quiz' in filename.lower():
                return f"{course}_{year}_Quiz"
            elif 'exam' in filename.lower():
                return f"{course}_{year}_Exam"
            elif 'test' in filename.lower():
                return f"{course}_{year}_Test"
            else:
                return f"{course}_{year}"
        
        # Default to filename
        return filename


def main():
    """CLI Interface"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Unified Answer Parser - Parse exam answer sheets with Vision LLM or OCR+AI'
    )
    parser.add_argument('pdf_path', help='PDF file path')
    parser.add_argument('--method', choices=['vision_llm', 'ocr_parser', 'vllm_parser'], 
                       default='vision_llm',
                       help='Parsing method (default: vision_llm)')
    parser.add_argument('--exam-id', help='Exam ID (auto-detect if not provided)')
    parser.add_argument('--page', type=int, help='Single page number (0-indexed)')
    parser.add_argument('--output', help='Output JSON file path')
    parser.add_argument('--ocr-type', choices=['official-paddle', 'handwritten'],
                       default='official-paddle',
                       help='OCR type for ocr_parser method: official-paddle (PaddleOCR no preprocessing), handwritten (PaddleOCR + preprocessing). Default: official-paddle')
    
    args = parser.parse_args()
    
    # Check PDF file
    if not Path(args.pdf_path).exists():
        _print(f"[ERR] PDF file not found: {args.pdf_path}")
        sys.exit(1)
    
    # Initialize parser
    parser_instance = UnifiedAnswerParser()
    
    # Process
    if args.page is not None:
        # Single page parsing
        if args.method == 'vision_llm':
            result = parser_instance.parse_with_vision_llm(
                args.pdf_path, args.page, args.exam_id
            )
        elif args.method == 'ocr_parser':
            result = parser_instance.parse_with_ocr_ai(
                args.pdf_path, args.page, args.exam_id, args.ocr_type
            )
        else:
            result = parser_instance.parse_with_ocr_vllm(
                args.pdf_path, args.page, args.exam_id, args.ocr_type
            )
        
        # Save result
        if result and args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            _print(f"\nSaved to: {args.output}")
    else:
        # Complete exam parsing
        result = parser_instance.parse_complete_exam(
            args.pdf_path, args.method, args.exam_id, args.output, args.ocr_type
        )
    
    # Print result preview
    if result:
        _print(f"\n{'='*60}")
        _print("Result Preview:")
        _print(f"Exam ID: {result.get('exam_id')}")
        _print(f"Method: {result.get('source_method')}")
        _print(f"Questions: {len(result.get('questions', []))}")
        
        for q in result.get('questions', [])[:3]:  # Show first 3 questions
            _print(f"\n  {q['question_number']}: {q.get('total_marks')} marks")
            for sq in q.get('sub_questions', [])[:2]:  # Show first 2 sub-questions per question
                _print(f"    {sq['sub_number']}: {sq['answer_text'][:50]}...")
        
        if len(result.get('questions', [])) > 3:
            _print(f"\n  ... and {len(result['questions']) - 3} more questions")


if __name__ == '__main__':
    main()
