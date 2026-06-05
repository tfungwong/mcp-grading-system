import os
import sys
import time
import requests
import io
import re
import fitz  # PyMuPDF
from PIL import Image
import json
import base64

def load_pdf_images_fallback(pdf_path, page_nums=None):
    """
    Fallback implementation using PyMuPDF (fitz)
    """
    images = []
    doc = fitz.open(pdf_path)
    
    # Handle page_nums normalization
    if page_nums is None or (isinstance(page_nums, list) and len(page_nums) == 0):
        target_pages = range(len(doc))
    elif isinstance(page_nums, int):
        target_pages = [page_nums]
    else:
        target_pages = page_nums
        
    for p_idx in target_pages:
        if 0 <= p_idx < len(doc):
            page = doc.load_page(p_idx)
            pix = page.get_pixmap(dpi=200)
            img_data = pix.tobytes("png")
            images.append(Image.open(io.BytesIO(img_data)).convert("RGB"))
        else:
            print(f"Warning: Page {p_idx} out of range for {pdf_path}")
            
    doc.close()
    return images

# Use chandra.input for PDF loading utility if available, else simple fallback
try:
    from chandra.input import load_pdf_images
except ImportError:
    load_pdf_images = load_pdf_images_fallback


_COLAB_API_URL_DEFAULT = "https://officer-lasting-round-brush.trycloudflare.com/ocr"
_COLAB_URL_CONF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chandra_url.conf")

def _get_colab_api_url() -> str:
    """Return the Colab tunnel URL. Priority: conf file > env var > hardcoded default."""
    try:
        if os.path.exists(_COLAB_URL_CONF):
            url = open(_COLAB_URL_CONF, encoding="utf-8").read().strip()
            if url:
                return url
    except Exception:
        pass
    return os.environ.get("CHANDRA_COLAB_URL", "").strip() or _COLAB_API_URL_DEFAULT

# Keep for backward-compat
COLAB_API_URL = _COLAB_API_URL_DEFAULT

def fetch_server_logs(base_url):
    """Fetches remote server logs if available"""
    try:
        log_url = f"{base_url}/get_logs"
        resp = requests.get(log_url, timeout=5)
        if resp.status_code == 200:
            logs = resp.json().get("logs", [])
            print("\n=== REMOTE SERVER LOGS (LAST 50) ===")
            for log in logs:
                print(log)
            print("==================================\n")
            return logs
    except Exception as e:
        print(f"Failed to fetch server logs: {e}")
    return []

def _normalize_html_table_to_markdown(text: str) -> str:
    """
    Convert any <table> HTML in OCR output to plain 'Q#  Answer' lines.
    Handles the case where Chandra outputs structured HTML instead of markdown.
    """
    table_pattern = re.compile(r'<table[^>]*>(.*?)</table>', re.IGNORECASE | re.DOTALL)
    def _replace_table(m):
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', m.group(1), re.IGNORECASE | re.DOTALL)
        lines = []
        for row in rows:
            cells = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row, re.IGNORECASE | re.DOTALL)
            cells = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]
            cells = [c for c in cells if c]  # drop empty cells
            if len(cells) >= 2:
                # Format as: Q1  T
                lines.append('  '.join(cells))
            elif cells:
                lines.append(cells[0])
        return '\n'.join(lines)
    normalized = table_pattern.sub(_replace_table, text)
    if normalized != text:
        print('[INFO] HTML table detected in OCR output — normalized to plain text.')
    return normalized


def run_chandra_ocr(file_path, page_nums=None, image_objects=None):
    """
    Runs Chandra OCR via Colab API on a file and returns the combined markdown.
    Args:
        file_path (str): Path to PDF or image (used for logging/ID even if image_objects provided).
        page_nums (list|int, optional): Page number(s) to process.
        image_objects (list[PIL.Image], optional): Pre-loaded/Pre-processed images. If provided, skips file loading.
    Returns:
        str: Combined markdown output.
    """
    print(f"--- Starting Chandra OCR (Colab 7B) for: {file_path} ---")
    
    # Normalize page_nums for display/logic
    if isinstance(page_nums, int):
        current_page_nums_list = [page_nums]
    elif page_nums is None:
        current_page_nums_list = None # Will be determined after loading
    else:
        current_page_nums_list = page_nums

    # Load Images
    images = []
    if image_objects:
        # Use provided images directly
        images = image_objects
        if current_page_nums_list is None:
             current_page_nums_list = list(range(len(images)))
    elif file_path.lower().endswith('.pdf'):
        try:
            # Use our robust loader (fallback or imported)
            # Ensure we pass the list version (current_page_nums_list) not the raw int
            # Because the imported chandra.input might choke on a non-zero integer
            images = load_pdf_images(file_path, current_page_nums_list)
        except Exception as e:
            return f"Error loading PDF: {e}"
    else:
        # Image file
        try:
            images = [Image.open(file_path).convert("RGB")]
            current_page_nums_list = [0]
        except Exception as e:
            return f"Error loading image: {e}"
    
    combined_markdown = ""
    last_layout_image_path = None
    
    # Pre-calculate base_url (read at call-time so UI changes take effect immediately)
    base_url = _get_colab_api_url().rstrip('/')
    if base_url.endswith('/ocr'):
        base_url = base_url[:-4]
    
    # If we didn't know page nums before (e.g. processed all), generate range
    if current_page_nums_list is None:
        current_page_nums_list = list(range(len(images)))

    for idx, img in enumerate(images):
        # Safely get the real page number
        if idx < len(current_page_nums_list):
            real_page_num = current_page_nums_list[idx] + 1
        else:
            real_page_num = idx + 1
            
        print(f"Processing Page {real_page_num}...")
        
        # Convert image to bytes for upload
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG', quality=95)
        img_byte_arr = img_byte_arr.getvalue()
        
        try:
            # Send POST request to Colab (Polling Mode)
            files = {'file': ('image.jpg', img_byte_arr, 'image/jpeg')}
            headers = {"Bypass-Tunnel-Reminder": "true", "User-Agent": "ChandraClient/1.0"}
            
            submit_url = f"{base_url}/submit_ocr"
            status_url_template = f"{base_url}/check_status/{{}}"
            
            print(f"Submitting job to {submit_url}...")
            response = requests.post(submit_url, files=files, headers=headers, timeout=30)
            
            if response.status_code != 200:
                raise Exception(f"Submission failed: {response.text}")
                
            job_data = response.json()
            job_id = job_data.get("job_id")
            if not job_id:
                 raise Exception(f"No job_id returned. Response: {job_data}")
                 
            print(f"Page {real_page_num} Job ID: {job_id}. Waiting for completion...")
            
            # 2. Poll for Completion
            import time
            markdown_text = ""
            start_wait = time.time()
            TIMEOUT = 6000 # 100 minutes max wait
            
            while True:
                if time.time() - start_wait > TIMEOUT:
                    raise Exception("Timed out waiting for server processing")
                
                time.sleep(5) # Poll every 5 seconds
                
                try:
                    status_resp = requests.get(status_url_template.format(job_id), headers=headers, timeout=30)
                    if status_resp.status_code != 200:
                        print(f"Warning: Status check failed ({status_resp.status_code}), retrying...")
                        continue
                        
                    status_data = status_resp.json()
                    status = status_data.get("status")
                    
                    if status == "completed":
                        markdown_text = status_data.get("markdown", "")
                        print(f"Page {real_page_num} processed successfully. Received {len(markdown_text)} chars.")
                        
                        # --- SAVE LAYOUT IMAGE ---
                        layout_b64 = status_data.get("layout_image_b64")
                        if layout_b64:
                            try:
                                output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
                                os.makedirs(output_dir, exist_ok=True)
                                img_name = f"colab_layout_page_{real_page_num}_{int(time.time())}.jpg"
                                layout_image_path = os.path.join(output_dir, img_name)
                                with open(layout_image_path, "wb") as f:
                                    f.write(base64.b64decode(layout_b64))
                                last_layout_image_path = layout_image_path
                                print(f"Saved layout image to {layout_image_path}")
                            except Exception as e:
                                print(f"Failed to save layout image: {e}")
                        # -------------------------

                        # --- DEBUG: Raw Response for empty/short output ---
                        if len(markdown_text) < 50:
                            print(f"[WARNING] OCR Result is empty or very short!")
                            # Save the image we sent for debugging
                            debug_img_path = f"debug_failed_page_{real_page_num}.jpg"
                            img.save(debug_img_path)
                            print(f"[DEBUG] Saved sent image to {debug_img_path}. Please check if it is blank.")
                            fetch_server_logs(base_url)

                            if len(markdown_text) == 0:
                                markdown_text = "Error: OCR Server returned empty result. Check Colab logs for errors."
                        # --------------------------------------------------

                        # Normalize any HTML table output to plain markdown
                        markdown_text = _normalize_html_table_to_markdown(markdown_text)
                        print(f"--- START DEBUG PREVIEW PAGE {real_page_num} ---\n{markdown_text[:500]}\n--- END DEBUG PREVIEW ---")
                        break
                    elif status == "failed":
                        error_detail = status_data.get("error", "Unknown Error")
                        markdown_text = f"Error from Server Job: {error_detail}"
                        print(markdown_text)
                        
                        # FETCH LOGS ON FAILURE
                        fetch_server_logs(base_url)
                        break
                    elif status == "pending" or status == "processing":
                        # Continue waiting
                        pass
                    elif status == "not_found":
                        # Logic: If job not found, maybe server restarted?
                        raise Exception("Job ID not found on server (Server might have restarted)")
                        
                except requests.RequestException as e:
                    print(f"Network glitch polling status: {e}. Retrying...")
                    time.sleep(5)

            combined_markdown += f"\n\n<!-- Page {real_page_num} -->\n"
            combined_markdown += markdown_text
            
        except Exception as e:
            error_msg = f"Error connecting to Colab API: {e}"
            combined_markdown += f"\n\n<!-- Error on Page {real_page_num}: {error_msg} -->\n"
            print(error_msg)
            fetch_server_logs(base_url)

    # Return Dict for richer info
    return {
        "markdown": combined_markdown,
        "layout_image_path": last_layout_image_path
    }

def parse_chandra_output(markdown_text):
    """
    Parses Chandra Markdown/HTML output into structured Q&A list.
    Supports:
    1. Markdown format: Q1 Answer text
    2. HTML table format: <table><tr><td>Q1</td><td>Answer</td></tr>...</table>
    
    Returns: list of dicts [{'Qn': 1, 'Ans': '...'}, ...]
    """
    answers = []
    
    # First, try to parse HTML table format (highest priority)
    # Pattern: <table>...<tr><td>Q#</td><td>Answer</td></tr>...</table>
    html_table_pattern = re.compile(r'<table[^>]*>(.*?)</table>', re.IGNORECASE | re.DOTALL)
    table_match = html_table_pattern.search(markdown_text)
    
    if table_match:
        # Parse HTML table
        table_content = table_match.group(1)
        # Extract rows: <tr>...</tr>
        row_pattern = re.compile(r'<tr[^>]*>(.*?)</tr>', re.IGNORECASE | re.DOTALL)
        rows = row_pattern.findall(table_content)
        
        for row in rows:
            # Extract cells: <td>...</td>
            cell_pattern = re.compile(r'<td[^>]*>(.*?)</td>', re.IGNORECASE | re.DOTALL)
            cells = cell_pattern.findall(row)
            
            # Process cells - typically: [Q#, Answer, ...] or [Q#, T/F, ...]
            if len(cells) >= 2:
                # First cell is question number
                q_cell = cells[0].strip()
                # Extract question number from Q1, Q01, etc.
                q_match = re.search(r'Q\s*(\d+)', q_cell, re.IGNORECASE)
                if q_match:
                    q_num = int(q_match.group(1))
                    # Second cell is the answer
                    ans_text = cells[1].strip()
                    # If there are more cells, join them (in case answer is split across multiple cells)
                    if len(cells) > 2:
                        ans_text += " " + " ".join(cells[2:])
                    
                    answers.append({
                        'Qn': q_num,
                        'Ans': ans_text
                    })
        
        # If we successfully parsed HTML table, return early
        if answers:
            return answers
    
    # Fallback: Parse Markdown/text format
    # Regex to find Question Headers
    patterns = [
        # Standard Markdown: **Q1** or # Q1 or Q1:
        re.compile(r'^\s*(?:\*\*|#\s*)?Q\s*(\d+)(?:\*\*|:|\.)?\s*$', re.MULTILINE | re.IGNORECASE),
        # HTML style: <p>Q1</p> or <div ...>Q1</div> (Allows attributes)
        re.compile(r'<(?:p|td|div)(?:\s+[^>]*)?>Q\s*(\d+)</(?:p|td|div)>', re.IGNORECASE),
        # Fallback: Q1 followed by text on same line
        re.compile(r'^\s*(?:\*\*|#\s*)?Q\s*(\d+)(?:\*\*|:|\.)?\s+(.*)', re.MULTILINE | re.IGNORECASE),
        # Super Fallback: Just "Q1" at start of line followed by anything (for simple text output)
        re.compile(r'^Q(\d+)\s+(.*)', re.MULTILINE | re.IGNORECASE)
    ]

    matches = []
    # Force add a newline to ensure regex matches start of lines correctly
    if not markdown_text.startswith('\n'):
        markdown_text = "\n" + markdown_text

    matched_pattern_idx = -1
    for idx, p in enumerate(patterns):
        found = list(p.finditer(markdown_text))
        if found:
            # Check if this pattern found reasonable amount of questions (e.g. > 1) to avoid false positives
            # But for page with only 1 question, we accept it.
            matches = found
            matched_pattern_idx = idx
            # print(f"DEBUG: Matched regex pattern: {p.pattern} with {len(matches)} matches")
            break
            
    # If no matches found with standard "Q1", try to look for standalone "1." format IF it looks like a list
    if not matches:
        # Check for "1. Answer", "1) Answer", "1: Answer", "$$1. Answer" format
        # [$]* allows optional $$ prefix that Chandra sometimes emits for math questions
        # [.):] covers dot, closing paren, and colon delimiters
        fallback_pattern = re.compile(r'^\s*[$]*(\d+)[.):]\s+(.*)', re.MULTILINE)
        found = list(fallback_pattern.finditer(markdown_text))
        if found and len(found) >= 1:
             matches = found
             matched_pattern_idx = 999 # Special fallback index
             # print("DEBUG: Using fallback numerical pattern")

    for i, match in enumerate(matches):
        q_num = match.group(1)
        start_pos = match.end()
        end_pos = matches[i+1].start() if i + 1 < len(matches) else len(markdown_text)
        
        # FIX: For patterns that capture text in group 2 (e.g. "Q1 Answer"), 
        # match.end() includes the answer text, so regular slicing misses it.
        # We need to reconstruct it.
        ans_text = ""
        # Indices 2 and 3 in 'patterns' list have group(2) as text
        # Fallback pattern (999) also has group(2) as text
        if (matched_pattern_idx in [2, 3] or matched_pattern_idx == 999) and match.lastindex >= 2:
             initial_text = match.group(2)
             rest_of_text = markdown_text[start_pos:end_pos]
             ans_text = initial_text + rest_of_text
        else:
             ans_text = markdown_text[start_pos:end_pos]
             
        ans_text = ans_text.strip()
        ans_text = re.sub(r'<!--.*?-->', '', ans_text).strip()
        
        answers.append({
            'Qn': int(q_num),
            'Ans': ans_text
        })
    return answers

