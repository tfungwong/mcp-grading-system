#!/usr/bin/env python3
"""
Parse official answers using DeepSeek (Ollama)
Extract questions and marks from OCR text, output as JSON
"""
import json
import requests
import os
from pathlib import Path
try:
    from question_number_utils import normalize_question_number
except ImportError:
    # Fallback if running standalone without the utils module
    def normalize_question_number(s):
        if not s: return ""
        return str(s).strip().lower().replace(" ", "").replace("question", "").replace("q", "")

# MCP Silent Mode Support
MCP_SILENT = os.getenv("MCP_SILENT_MODE", "false").lower() == "true"

def _print(*args, **kwargs):
    """Log to file for debugging"""
    try:
        log_path = Path(__file__).parent / "server_debug.log"
        with open(log_path, "a", encoding="utf-8") as f:
            # Convert all args to string
            msg = " ".join(str(arg) for arg in args)
            f.write(msg + "\n")
    except Exception:
        pass
    
    # Also print to stderr if needed
    import sys
    print(*args, file=sys.stderr, **kwargs)




def fix_common_ocr_errors(text: str) -> str:
    """
    Fix common OCR errors
    
    Safety logic:
    - Only fix when error is explicit
    - Check context to avoid misjudging real (q)
    - Fix sequence answer format: a)d)b) -> a), d), b)
    - Fix missing sub-question letter: ) True. -> b) True. (when preceded by a))
    """
    import re
    
    # 0. Fix missing sub-question letter
    # Pattern: "a) True.\n) True." -> "a) True.\nb) True."
    # Find: After a), find ") " at start (missing letter)
    missing_letter_pattern = r'([a-z]\)[^\n]+\n+)(\)[\s]+)'
    
    # 0.1 Fix Q_{13 format
    text = re.sub(r'Q_\{(\d+)', r'Q\1', text)
    text = re.sub(r'Q_(\d+)', r'Q\1', text)
    
    # Fix specific OCR artifacts for Q1
    text = re.sub(r'\bQIT\b', 'Q1 T', text)  # QIT -> Q1 T
    text = re.sub(r'\bQ\s*l\b', 'Q1', text)  # Q l -> Q1
    text = re.sub(r'\bQi\b', 'Q1', text)     # Qi -> Q1

    # Fix stuck characters (e.g. Q4T -> Q4 T)
    # Look for Q followed by digits, then immediately by T or F (common in True/False)
    text = re.sub(r'(Q\d+)([TF])\b', r'\1 \2', text)

    def fix_missing_letter(match):
        prev_line = match.group(1)
        missing_marker = match.group(2)
        
        # Extract previous sub-question letter
        prev_letter_match = re.search(r'([a-z])\)', prev_line)
        if prev_letter_match:
            prev_letter = prev_letter_match.group(1)
            # Calculate next letter
            next_letter = chr(ord(prev_letter) + 1)
            # Ensure within a-z range
            if next_letter <= 'z':
                fixed = prev_line + next_letter + ') '
                _print(f"  ✓ Fixed missing letter: ') ...' -> '{next_letter}) ...' [after {prev_letter})]")
                return fixed
        
        return match.group(0)
    
    text = re.sub(missing_letter_pattern, fix_missing_letter, text)
    
    # 1. Fix sequence answer format: only fix in explicit sequence context
    # Keywords: From bottom to top, From top to bottom, Order:, Sequence:, etc.
    # Only fix a)d)b) -> a), d), b) near these keywords
    sequence_context_pattern = r'(From bottom to top|From top to bottom|[Oo]rder|[Ss]equence)[:\s]*([a-z]\)[a-z]\)(?:[a-z]\))*)'
    def fix_sequence_in_context(match):
        prefix = match.group(1)
        sequence = match.group(2)
        # Extract letters and add comma space
        letters = re.findall(r'([a-z])\)', sequence)
        formatted = ', '.join(f"{l})" for l in letters)
        return f"{prefix}: {formatted}"
    
    text = re.sub(sequence_context_pattern, fix_sequence_in_context, text)
    
    # 2. Fix common error (q) -> (b)
    
    # Find all sub-question markers positions and content
    pattern = r'\(([a-z])\)'
    matches = list(re.finditer(pattern, text))
    
    # Group by question (via Q1, Q2 markers)
    question_pattern = r'Q\d+'
    question_marks = list(re.finditer(question_pattern, text))
    
    corrections = []
    
    for i, match in enumerate(matches):
        letter = match.group(1)
        
        # Only process suspicious 'q'
        if letter != 'q':
            continue
        
        # Find which question this (q) belongs to
        current_pos = match.start()
        current_question = None
        for j, q_match in enumerate(question_marks):
            if q_match.start() < current_pos:
                if j + 1 < len(question_marks):
                    if question_marks[j + 1].start() > current_pos:
                        current_question = j
                        break
                else:
                    current_question = j
                    break
        
        # Collect all sub-questions within the same question
        if current_question is not None:
            q_start = question_marks[current_question].start()
            q_end = question_marks[current_question + 1].start() if current_question + 1 < len(question_marks) else len(text)
            
            # Find all sub-questions in this question range
            sub_letters = []
            for m in matches:
                if q_start < m.start() < q_end:
                    sub_letters.append(m.group(1))
            
            # Analysis: if only (a) and (q), no (b) to (p), then (q) is likely (b)
            has_intermediate = any(l in sub_letters for l in 'cdefghijklmnop')
            has_b = 'b' in sub_letters
            has_a = 'a' in sub_letters
            
            # Safety rule: only fix if
            # 1. Has (a), no (b), no intermediate letters (c-p), and has (q)
            # 2. This indicates likely (a), (b) case, where (q) is OCR error
            if has_a and not has_b and not has_intermediate:
                # Confirm (q) position: should be after (a)
                a_indices = [idx for idx, m in enumerate(matches) if q_start < m.start() < q_end and m.group(1) == 'a']
                q_indices = [idx for idx, m in enumerate(matches) if q_start < m.start() < q_end and m.group(1) == 'q']
                
                if a_indices and q_indices:
                    # Find first (q) after first (a)
                    first_a_idx = a_indices[0]
                    for q_idx in q_indices:
                        if q_idx > first_a_idx and matches[q_idx] == match:
                            corrections.append((match.start(), match.end(), '(b)'))
                            q_num = question_marks[current_question].group(0)
                            _print(f"  ✓ Fixed: {q_num} (q) -> (b) [only has (a) and (q), no (b)-(p)]")
                            break
    
    # Replace from back to front (avoid position shift)
    for start, end, replacement in reversed(corrections):
        text = text[:start] + replacement + text[end:]
    
    return text


def parse_answers_with_deepseek(text_path: str, 
                                 model: str = None,
                                 output_path: str = None,
                                 fix_ocr: bool = True,
                                 page_num: int = None) -> dict:
    """
    Parse official answers using DeepSeek
    
    Args:
        text_path: OCR text file path
        model: Ollama model name
        output_path: Output JSON path (optional)
        fix_ocr: Whether to auto-fix common OCR errors
        page_num: Page number (1-based)
    
    Returns:
        Parsed JSON structure
    """
    from config import OLLAMA_MODEL
    if model is None:
        model = OLLAMA_MODEL

    # Read text
    with open(text_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check text length to prevent hallucinations
    content_stripped = content.strip()
    if len(content_stripped) < 20:  # Lowered from 50 to 20 to handle sparse T/F pages
        _print(f"[WARN] Text too short ({len(content_stripped)} chars). Likely end marker or empty page.")
        if "end" in content_stripped.lower() or "--" in content_stripped:
            _print("   Detected end marker. Returning empty result.")
            return {
                "exam_id": "unknown",
                "questions": []
            }
    
    # Fix OCR errors
    if fix_ocr:
        _print("Fixing common OCR errors...")
        content = fix_common_ocr_errors(content)
    
    # Construct Prompt
    page_context = ""
    if page_num is not None:
        page_context = f"CONTEXT: This is Page {page_num} of the answer sheet.\\n"

    prompt = f"""You are an expert in parsing exam answer sheets. Extract all questions into structured JSON format.
{page_context}
CORE PRINCIPLES:

1. QUESTION IDENTIFICATION:
   - Questions identified by patterns: "Question N", "QN", Arabic numerals (1. / 1) / (1)), OR Roman numerals (I. / II. / III. / IV. / I) / II) etc.)
   - Header format: "Question N. (Topic, X points)" or "Section X. Type (Y points)"
   - Create new question object ONLY when you see these patterns
   - Look for both regular questions AND table-based questions
   - ROMAN NUMERALS: Treat "I", "II", "III", "IV", "V" etc. as question numbers 1, 2, 3, 4, 5.
     Use the Arabic numeral as question_number (e.g. "I." → question_number "1", "IV." → "4").
   
   HANDLING PAGE CONTINUATIONS (For Page > 1):
   - If the page starts with numbered items (e.g. "2.", "3.", "(b)") WITHOUT a "Question X" header:
     - These are likely sub-questions of the previous page's last question.
     - Use "CONTINUATION" as the question_number.
     - Example: "question_number": "CONTINUATION", "sub_questions": [...]
   - However, if you explicitly see "Question X" or "QX", use that number.

   CRITICAL RULE - Single Question Number = Single Question:
   - If you see "Q2 (a)" followed later by "Q2 (b)", this is ONE question Q2 with two sub-parts
   - DO NOT create separate question objects for "Q2 (a)" and "Q2 (b)"
   - Pattern: "QN (letter)" indicates a sub-question, not a new question
   - Only increment question_number when you see "Q1" → "Q2" → "Q3" etc.
   - Multiple "(a)", "(b)", "(c)" under same "QN" → combine into ONE question with multiple sub_questions

2. TABLE-BASED QUESTIONS:
   When you see tabular data with question numbers and answers:
   - Row 1: Question numbers (1, 2, 3, ..., N)
   - Row 2: Answers (T, F, A, B, etc.)
   - Extract as single question with N sub-questions
   - Common in True/False or Multiple Choice sections
   - Use first question type mentioned in section header
   
   Example pattern:
   - Section header mentions question type
   - Table shows: Question [numbers] / Answers [values]
   - Output: One question with multiple 1-mark sub-questions

3. HIERARCHICAL SUB-QUESTION STRUCTURE:
   
   Recognize THREE levels of subdivision:
   
   Level 1 (PRIMARY): 1), 2), 3), 4) OR (1), (2), (3)
   - These are MAIN parts of a question
   - These become separate sub_question entries
   
   Level 2 (SECONDARY): a), b), c) OR (a), (b), (c) OR i), ii), iii)
   - These belong INSIDE a Level 1 part
   - COMBINE all Level 2 parts within same Level 1 into ONE sub_question
   - Separate with \\n\\n in answer_text
   
   Level 3 (TERTIARY): (i), (ii) OR α), β) OR nested numbers
   - These belong INSIDE Level 2 parts
   - COMBINE with their Level 2 parent
   
   KEY RULE: Level 2 and 3 are NOT separate sub_questions!

4. NESTING PATTERN RECOGNITION:
   
   Pattern: Primary followed by Secondary parts
   ```
   1)
   a) [content]
   b) [content]
   2)
   [content]
   ```
   
   CORRECT parsing:
   - sub_question 1: "1)" with answer_text = "a) [content]\\n\\nb) [content]"
   - sub_question 2: "2)" with answer_text = "[content]"
   
   WRONG parsing:
   - Separate entries for "1a)" and "1b)"
   - Creating "1(a)" as distinct sub_number
   - Splitting nested parts into multiple sub_questions

5. OCR ERROR TOLERANCE:
   
   Common OCR mistakes:
   - Missing closing parenthesis: "3" instead of "3)"
   - Wrong characters: "(q)" instead of "(b)"
   - "Qi" or "Q l" instead of "Q1" (letter i/l instead of digit 1)
   - Missing line breaks between parts
   
   Solutions:
   - If line starts with digit+space followed by text → treat as "N)"
   - If sequence has (a) then (q) → likely should be (a)(b)(c)
   - Treat "Qi" or "Q l" as "Q1"
   - Use context to infer correct numbering patterns

6. MARKS DISTRIBUTION:
   
   SCORE EXTRACTION PRIORITY (highest to lowest):
   
   a) "Total" keyword (HIGHEST PRIORITY):
 - Look for "Total: X" or "Total X marks" or "Total X"
      - This is the DEFINITIVE total_marks for the question
      - Use this value even if sub-marks seem to differ
   
 b) "(X marks each)" or "(X)" patterns:
      - Indicates uniform scoring across sub-questions
      - Calculate: number_of_parts × marks_each = total_marks
      - Example: "3 questions (2 marks each)" → each sub = 2, total = 6
   
   c) Individual sub-question marks:
      - Numbers appearing near sub-question labels
      - Pattern: "a) [answer content] 4" (means 4 marks)
      - Sum these to verify total
   
   d) Question header marks:
      - "(X points)" or "(X marks)" in question title
      - Use as total_marks if no "Total" found
   
   CRITICAL RULES FOR MARKS:
   - Checkmarks (✓, √, ☑) are NOT score indicators - they mark correct answers
   - Numbers after checkmarks may be decorative or sub-part identifiers
   - When you see "✓ 4" followed later by "Total 8", the total is 8 (not 4)
   - ALWAYS prioritize "Total" line over individual numbers
   - If sub_marks don't sum to total_marks, trust the "Total" value
   - Distribute marks evenly among sub-questions if individual marks unclear
   
   VALIDATION:
   - Sum of sub_questions[].marks SHOULD equal total_marks
   - If mismatch: adjust sub-marks proportionally to match total
   - If uncertain, use equal distribution: total_marks ÷ number_of_sub_questions
   - IMPORTANT: If marks are not explicitly stated, infer them from context or set to 0. DO NOT return null.

7. INPUT VALIDATION:
   
   - If text < 50 characters: likely end marker or empty page
 - Check for end indicators: "End", "--", "", "Finish"
   - Return empty questions array if end detected
   - Do NOT generate questions from insufficient data

8. QUESTION TYPES:
   - "true_false": Binary T/F answers
   - "multiple_choice": Single letter/option answers
   - "short_answer": Text explanations, paragraphs
   - "sequence": Ordering questions (e.g., "c), a), d), b)")
   - Infer from section header or answer format

OCR Text ({len(content)} characters):
{content}

REQUIRED OUTPUT FORMAT - Complete JSON structure:
{{
  "exam_id": "<identifier from document header>",
  "questions": [
    {{
      "question_number": "Question N" or "QN" or "Question 1-10",
      "question_type": "true_false|multiple_choice|short_answer|sequence",
      "sub_questions": [
        {{
          "sub_number": "1)" or "1" or "a)",
          "marks": <integer>,
          "answer_text": "<complete text, use \\n\\n between secondary parts>"
        }}
      ],
      "total_marks": <integer sum of all sub marks>
    }}
  ]
}}

CRITICAL OUTPUT RULES:
1. Output MUST start with {{ and end with }}
2. NO comments (// ...) allowed in JSON
3. Include "exam_id" and "questions" at root level
4. Each question MUST have: question_number, question_type, sub_questions, total_marks
5. Each sub_question MUST have: sub_number, marks, answer_text
6. All strings must use double quotes "..."
7. Do NOT add explanations before or after JSON
8. Valid JSON only - test with a JSON validator mentally

STRUCTURE REMINDERS:
- Primary numbering (1), 2), 3)) → separate sub_questions entries
- Secondary (a), b)) → combine in same answer_text with \\n\\n separator
- Tertiary (i), ii)) → combine with secondary parent
- Table with N items → one question with N sub_questions
- If text < 50 chars with "End" → return {{"exam_id": "unknown", "questions": []}}
- Use exact question numbers and answer text from OCR"""

    _print(f"[DEBUG] model parameter received: '{model}' (type: {type(model).__name__})")
    _print(f"Calling Ollama model: {model}")
    _print(f"Text length: {len(content)} characters")
    
    # Text length check: if > 3500 chars, increase timeout and warn
    char_limit = 3500
    if len(content) > char_limit:
        _print(f"[WARN] Text exceeds {char_limit} chars. DeepSeek may timeout or fail.")
        _print(f"[WARN] Consider splitting PDF into smaller sections or using vLLM/Vision methods.")
        timeout_val = 300  # Extend to 5 minutes
    else:
        timeout_val = 180
    
    _print(f"[..] Processing... (timeout={timeout_val}s)")
    
    # Call LLM API (OpenAI-compatible: Ollama / OpenRouter / Together / Groq)
    from config import OLLAMA_BASE_URL, OLLAMA_API_KEY
    llm_url = f"{OLLAMA_BASE_URL.rstrip('/')}/chat/completions"
    llm_headers = {}
    if OLLAMA_API_KEY and OLLAMA_API_KEY.strip():
        llm_headers["Authorization"] = f"Bearer {OLLAMA_API_KEY.strip()}"

    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            if attempt > 0:
                _print(f"[INFO] Retry attempt {attempt+1}/{max_retries}...")
                
            response = requests.post(
                llm_url,
                json={
                    'model': model,
                    'messages': [{"role": "user", "content": prompt}],
                    'stream': False,
                    'temperature': 0.1,
                    'max_tokens': 4000,
                },
                headers=llm_headers,
                timeout=timeout_val
            )
            
            if response.status_code != 200:
                _print(f"[WARN] LLM API returned status {response.status_code}: {response.text[:200]}")
                continue

            # Try to parse JSON
            result = response.json()
            ai_response = result['choices'][0]['message']['content']
            
            _print(f"[OK] AI response received ({len(ai_response)} characters)")
            
            # Remove <think>...</think> blocks from DeepSeek-R1
            import re
            ai_response = re.sub(r'<think>.*?</think>', '', ai_response, flags=re.DOTALL)
            
            def clean_json_string(s):
                # Remove // comments
                s = re.sub(r'//.*', '', s)
                # Remove /* */ comments
                s = re.sub(r'/\*.*?\*/', '', s, flags=re.DOTALL)
                return s

            parsed_data = None

            # Try to extract from Markdown code block
            code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", ai_response, re.DOTALL)
            if code_block_match:
                json_str = code_block_match.group(1)
                try:
                    json_str_clean = clean_json_string(json_str)
                    parsed_data = json.loads(json_str_clean)
                    _print("✓ JSON extracted from Markdown code block")
                except json.JSONDecodeError:
                    _print("[WARN] Found code block but failed to parse JSON, trying raw text search...")
            
            # Extract JSON (DeepSeek might add thinking process before/after)
            if not parsed_data:
                candidates = [m.start() for m in re.finditer(r'\{', ai_response)]
                json_end = ai_response.rfind('}') + 1
                
                if candidates and json_end > 0:
                    for start_idx in candidates:
                        snippet = ai_response[start_idx:min(start_idx+200, len(ai_response))]
                        if '"exam_id"' in snippet or '"questions"' in snippet:
                            try:
                                potential_json = ai_response[start_idx:json_end]
                                potential_json = clean_json_string(potential_json)
                                parsed_data = json.loads(potential_json)
                                _print("✓ JSON parsed successfully (heuristic search)")
                                break
                            except json.JSONDecodeError:
                                continue
            
            # Simple search
            if not parsed_data:
                try:
                    json_start = ai_response.find('{')
                    json_end = ai_response.rfind('}') + 1
                    if json_start != -1:
                        potential_json = ai_response[json_start:json_end]
                        potential_json = clean_json_string(potential_json)
                        parsed_data = json.loads(potential_json)
                        _print("✓ JSON parsed successfully (simple search)")
                except json.JSONDecodeError:
                    pass

            if parsed_data:
                return _process_parsed_data(parsed_data, text_path, output_path)
            else:
                _print("[WARN] No valid JSON found in response")
                if attempt < max_retries - 1:
                    _print("[INFO] Retrying due to JSON parsing failure...")
                    continue
                else:
                    _print(f"[ERROR] Failed to parse JSON after {max_retries} attempts")
                    _print(f"Raw response (first 500 chars): {ai_response[:500]}...")
                    return None
                
        except requests.exceptions.ReadTimeout:
            _print(f"[WARN] DeepSeek timeout after {timeout_val}s. Text too long ({len(content)} chars).")
        except Exception as e:
            _print(f"[WARN] Request failed: {e}")
            
        if attempt == max_retries - 1:
            _print(f"[ERR] Failed after {max_retries} attempts.")
            _print("[HINT] Try: 1) Use fewer pages, 2) Use vllm_parser method, 3) Use vision_llm method")
            return None

def _process_parsed_data(parsed_data, text_path, output_path):
    """Process and save parsed data"""
    
    # --- Post-processing: Merge duplicate question numbers ---
    # Sometimes LLM outputs multiple objects for the same question (e.g. Q11 part 1, Q11 part 2)
    # We need to merge them into a single Question object.
    
    merged_questions_map = {}
    original_order = [] # To preserve order of first appearance
    
    for q in parsed_data.get('questions', []):
        qn = q.get('question_number')
        if not qn:
            continue
            
        # Normalize key for merging using robust utility
        # This handles "Q11", "Question 11", "11" -> "11"
        key = normalize_question_number(qn)
        if not key:
            key = str(qn).strip().lower() # Fallback
        
        if key not in merged_questions_map:
            merged_questions_map[key] = q
            original_order.append(key)
        else:
            # Merge into existing
            existing = merged_questions_map[key]
            
            # 1. Merge sub_questions
            existing_subs = existing.get('sub_questions', [])
            new_subs = q.get('sub_questions', [])
            existing['sub_questions'] = existing_subs + new_subs
            
            # 2. Update total_marks (sum them up, assuming split marks)
            e_marks = existing.get('total_marks') or 0
            n_marks = q.get('total_marks') or 0
            existing['total_marks'] = e_marks + n_marks
            
            # 3. Update type if unknown
            if existing.get('question_type') == 'unknown' and q.get('question_type') != 'unknown':
                existing['question_type'] = q.get('question_type')
                
            _print(f"  [INFO] Merged duplicate entry for {qn} (normalized key: {key})")

    # Reconstruct questions list
    parsed_data['questions'] = [merged_questions_map[k] for k in original_order]
    # ---------------------------------------------------------

    # Show summary
    _print(f"\n{'='*70}")
    _print(f"Extraction Summary:")
    _print(f"{'='*70}")
    _print(f"Exam ID: {parsed_data.get('exam_id', 'N/A')}")
    _print(f"Total Questions: {len(parsed_data.get('questions', []))}")
    
    for q in parsed_data.get('questions', []):
        qn = q.get('question_number')
        total = q.get('total_marks')
        if total is None:
            total = 0
            q['total_marks'] = 0 # Fix None in data
        subs = len(q.get('sub_questions', []))
        _print(f"  {qn}: {subs} sub-questions, {total} marks")
    
    # Save result
    if output_path is None:
        input_file = Path(text_path)
        output_path = input_file.parent / f"{input_file.stem}_parsed.json"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(parsed_data, f, ensure_ascii=False, indent=2)
    
    _print(f"\n✅ Saved to: {output_path}")
    
    return parsed_data



def validate_parsed_data(data: dict) -> bool:
    """Validate parsed data integrity"""
    if not data:
        return False
    
    _print(f"\n{'='*70}")
    _print("Validation:")
    _print(f"{'='*70}")
    
    issues = []
    
    # Check required fields
    if 'exam_id' not in data:
        issues.append("Missing exam_id")
    
    if 'questions' not in data or not data['questions']:
        issues.append("No questions found")
        return False
    
    # Check each question
    for q in data['questions']:
        qn = q.get('question_number', 'Unknown')
        
        if 'total_marks' not in q:
            issues.append(f"{qn}: Missing total_marks")
        
        if 'sub_questions' not in q or not q['sub_questions']:
            issues.append(f"{qn}: No sub-questions")
        else:
            for sub in q['sub_questions']:
                if 'answer_text' not in sub or not sub['answer_text']:
                    sub_num = sub.get('sub_number', '?')
                    issues.append(f"{qn}{sub_num}: Missing answer_text")
    
    if issues:
        _print("[WARN] Issues found:")
        for issue in issues:
            _print(f"  - {issue}")
        return False
    else:
        _print("✓ All validations passed")
        return True


def main():
    import sys
    
    # Default path
    default_txt = "official_answers_ocr/results/all_pages_merged_20251222_133950.txt"
    
    if len(sys.argv) > 1:
        txt_path = sys.argv[1]
    else:
        # Find latest merged txt
        results_dir = Path("official_answers_ocr/results")
        if results_dir.exists():
            merged_files = list(results_dir.glob("all_pages_merged_*.txt"))
            if merged_files:
                txt_path = str(sorted(merged_files)[-1])
                _print(f"Using latest merged file: {txt_path}\n")
            else:
                txt_path = default_txt
        else:
            txt_path = default_txt
    
    if not Path(txt_path).exists():
        _print(f"❌ File not found: {txt_path}")
        _print(f"\nUsage: python parse_answers_with_ai.py <txt_path>")
        return
    
    # Parse
    result = parse_answers_with_deepseek(txt_path)
    
    # Validate
    if result:
        validate_parsed_data(result)


if __name__ == '__main__':
    main()

