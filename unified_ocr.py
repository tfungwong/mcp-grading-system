#!/usr/bin/env python3
"""
Unified OCR Processing System
Supports three modes and can output JSON format for database use
"""
import os
import cv2
import fitz
import base64
import json
import uuid
import numpy as np
from pathlib import Path
from datetime import datetime
from openai import AzureOpenAI
import sys
from bs4 import BeautifulSoup

# PaddleOCR is imported lazily (only when first used) to avoid hang on startup,
# especially on macOS / Apple Silicon where the import is very slow.
PaddleOCR = None
def _get_paddle_ocr_class():
    global PaddleOCR
    if PaddleOCR is None:
        from paddleocr import PaddleOCR as _PaddleOCR
        PaddleOCR = _PaddleOCR
    return PaddleOCR

# Add support for Chandra OCR
try:
    from chandra_interface import run_chandra_ocr, parse_chandra_output
    CHANDRA_AVAILABLE = True
except ImportError:
    CHANDRA_AVAILABLE = False


# MCP Silent Mode Support
MCP_SILENT = os.getenv("MCP_SILENT_MODE", "false").lower() == "true"

def _print(*args, **kwargs):
    """Conditional print - disabled in MCP mode"""
    if not MCP_SILENT:
        print(*args, **kwargs)


class UnifiedOCR:
    def __init__(self):
        # Do NOT hardcode secrets. Configure via env vars:
        # - AZURE_OPENAI_API_KEY (or AZURE_API_KEY)
        # - AZURE_OPENAI_BASE_URL (optional)
        # - AZURE_OPENAI_API_VERSION (optional)
        # - AZURE_OPENAI_MODEL (optional)
        self.azure_api_key = (
            os.getenv("AZURE_OPENAI_API_KEY")
            or os.getenv("AZURE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        self.azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
        self.azure_base_url = os.getenv(
            "AZURE_OPENAI_BASE_URL",
            "https://comp.azure-api.net/azure/openai/deployments/gpt4o",
        )
        self.azure_model = os.getenv("AZURE_OPENAI_MODEL", "gpt4o")
        self.paddle_ocr = None
        self.paddle_ocr_unwarp = None
    
    def render_pdf_to_image(self, pdf_path, page_num=0, zoom=2.0):
        """Convert PDF to image"""
        doc = fitz.open(str(pdf_path))
        page = doc[page_num]
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        doc.close()
        return img
    
    def preprocess_for_handwriting(self, image):
        """Handwriting image preprocessing - Bilateral Filter + CLAHE (fine-tuned)"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Bilateral filter: smaller d value, preserve more details
        # sigmaColor slightly lower: reduce over-smoothing, preserve stroke details
        # sigmaSpace moderate: balance spatial range
        #d = 8; sC = 65; sS = 70
        denoised = cv2.bilateralFilter(gray, d=8, sigmaColor=65, sigmaSpace=70)
        
        # CLAHE: increase clipLimit to enhance faint handwriting, reduce tile size for small text
        #cL = 3.0; tGS = (8, 8)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        return enhanced
    
    def image_to_base64(self, image):
        """Convert image to base64"""
        _, buffer = cv2.imencode('.png', image)
        return base64.b64encode(buffer).decode('utf-8')
    
    def ocr_with_azure(self, image, prompt=None):
        """Use Azure OpenAI Vision API for OCR"""
        if not self.azure_api_key:
            _print("[ERR] Azure OCR not configured. Set AZURE_OPENAI_API_KEY (and optionally AZURE_OPENAI_BASE_URL/AZURE_OPENAI_API_VERSION).")
            return None
        if prompt is None:
            prompt = """Extract ALL text from this image with the following requirements:
1. Preserve the EXACT layout - maintain line breaks and spacing
2. Pay special attention to question numbers like "1)", "1(a)", "1(b)", "2)", "3)", "4)"
3. For sequence answers like "c), a), d), b)", include ALL letters
4. Do NOT skip any text, including small or faint text
5. Output the text exactly as it appears, including any formatting

Please extract the text now:"""
        
        client = AzureOpenAI(
            api_key=self.azure_api_key,
            api_version=self.azure_api_version,
            base_url=self.azure_base_url,
        )
        
        image_base64 = self.image_to_base64(image)
        
        try:
            response = client.chat.completions.create(
                model=self.azure_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=4000,
                temperature=0
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            _print(f"[ERR] Azure OpenAI error: {e}")
            return None
    
    def ocr_with_paddle(self, image, use_preprocessing=True, use_doc_unwarping=False):
        """Use PaddleOCR for OCR"""
        ocr_instance = self.paddle_ocr_unwarp if use_doc_unwarping else self.paddle_ocr
        if ocr_instance is None:
            _print("  Initializing PaddleOCR...")
            _PaddleOCR = _get_paddle_ocr_class()
            ocr_instance = _PaddleOCR(
                use_textline_orientation=True,
                lang='en',
                text_det_thresh=0.15,
                text_det_box_thresh=0.55,
                use_doc_orientation_classify=False,
                use_doc_unwarping=use_doc_unwarping,
            )
            if use_doc_unwarping:
                self.paddle_ocr_unwarp = ocr_instance
            else:
                self.paddle_ocr = ocr_instance
        
        if use_preprocessing:
            _print("  Applying handwriting preprocessing...")
            processed_image = self.preprocess_for_handwriting(image)
        else:
            processed_image = image
        
        # Use UUID to avoid concurrency conflicts
        temp_path = Path(f"temp_ocr_image_{uuid.uuid4().hex[:8]}.png")
        cv2.imwrite(str(temp_path), processed_image)
        
        try:
            result = ocr_instance.predict(str(temp_path))
            
            if not result or not isinstance(result, list) or len(result) == 0:
                _print("[WARN] PaddleOCR returned empty result")
                return None
            
            ocr_data = result[0]
            if not isinstance(ocr_data, dict):
                _print(f"[WARN] PaddleOCR unexpected result type: {type(ocr_data)}")
                return None
            rec_texts = ocr_data.get('rec_texts', [])
            rec_scores = ocr_data.get('rec_scores', [])

            if not rec_texts:
                _print("[WARN] PaddleOCR produced no recognized texts")
                return None
            
            text_lines = []
            min_score = 0.3
            for text, score in zip(rec_texts, rec_scores):
                if score is None:
                    continue
                if score >= min_score:
                    text_lines.append(text)

            # Fallback: if everything was filtered out but Paddle did recognize text,
            # return all recognized strings (even low-confidence) instead of treating
            # this as a hard failure.
            if not text_lines and rec_texts:
                text_lines = [t for t in rec_texts if isinstance(t, str) and t.strip()]

            return '\n'.join(text_lines) if text_lines else None
            
        except Exception as e:
            _print(f"[ERR] PaddleOCR error: {e}")
            return None
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def ocr_with_chandra(self, pdf_path, page_num=0, use_preprocessing=False):
        """Use Chandra (Qwen2-VL) for OCR"""
        if not CHANDRA_AVAILABLE:
            _print("[ERR] Chandra interface not available.")
            return None
        
        _print("  Using Chandra OCR (2B/7B Model)...")
        try:
            image_objects = None
            if use_preprocessing:
                _print("  [INFO] Applying Preprocessing (Contrast/Denoise) for Chandra...")
                # 1. Render independently here to apply same logic as handwritten
                # Use higher zoom (3.0) for better detail
                img_cv = self.render_pdf_to_image(pdf_path, page_num, zoom=3.0)
                # 2. Preprocess 
                img_processed = self.preprocess_for_handwriting(img_cv)
                # 3. Convert to PIL
                from PIL import Image
                img_rgb = cv2.cvtColor(img_processed, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
                image_objects = [pil_img]

            # run_chandra_ocr handles loading if image_objects is None
            raw_result = run_chandra_ocr(str(pdf_path), [page_num], image_objects=image_objects)
            
            # Backward compatibility: Normalize to dict
            if isinstance(raw_result, dict):
                return raw_result
            else:
                return {"markdown": raw_result, "layout_image_path": None}
        except Exception as e:
            _print(f"[ERR] Chandra OCR error: {e}")
            return None

    def visualize_ocr(self, pdf_path, page_num=0, use_preprocessing=True, html_layout=None):
        """
        Visualize OCR results by drawing bounding boxes on the PDF page image.
        If html_layout is provided (Chandra raw output), parse and draw those boxes.
        Otherwise, fall back to running PaddleOCR locally.
        
        Returns the image (numpy array) with bounding boxes drawn.
        """
        # 1. Render PDF to image
        # Use simple 1024 width/height reference if using html_layout (normalized 0-1024)
        image = self.render_pdf_to_image(pdf_path, page_num, zoom=2.0)
        
        # --- CHANDRA LAYOUT VISUALIZATION ---
        if html_layout and isinstance(html_layout, str) and ("data-bbox" in html_layout or "<div" in html_layout):
            _print("  Using Chandra HTML Layout for visualization...")
            try:
                soup = BeautifulSoup(html_layout, "html.parser")
                divs = soup.find_all("div")
                vis_image = image.copy()
                img_h, img_w = vis_image.shape[:2]
                
                # Colors for different types
                colors = {
                    "Text": (0, 0, 255),       # Red (BGR)
                    "Title": (0, 255, 0),      # Green
                    "Table": (255, 0, 0),      # Blue
                    "Figure": (0, 255, 255),   # Yellow
                }
                
                boxes_found = 0
                for div in divs:
                    bbox_str = div.get("data-bbox")
                    label = div.get("data-label", "Text")
                    if bbox_str:
                        try:
                            # Parse json bbox [x0, y0, x1, y1]
                            bbox = json.loads(bbox_str)
                            if len(bbox) == 4:
                                # Normalize 0-1024 to image size
                                x0 = int(bbox[0] * img_w / 1024)
                                y0 = int(bbox[1] * img_h / 1024)
                                x1 = int(bbox[2] * img_w / 1024)
                                y1 = int(bbox[3] * img_h / 1024)
                                
                                color = colors.get(label, (0, 0, 255)) # Default Red
                                
                                cv2.rectangle(vis_image, (x0, y0), (x1, y1), color, 2)
                                
                                # Draw Label
                                cv2.putText(vis_image, label, (x0, y0-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                boxes_found += 1
                        except Exception:
                            pass
                
                if boxes_found > 0:
                    _print(f"  Drawn {boxes_found} Chandra layout boxes.")
                    return vis_image
                else:
                     _print("  [WARN] Chandra HTML provided but no valid boxes found. Fallback to Paddle.")
            
            except Exception as e:
                _print(f"  [ERR] Failed to visualize Chandra HTML: {e}")

        # --- PADDLE OCR VISUALIZATION (FALLBACK) ---
        # 2. Initialize PaddleOCR if needed
        if self.paddle_ocr is None:
            _print("  Initializing PaddleOCR for visualization...")
            _PaddleOCR = _get_paddle_ocr_class()
            self.paddle_ocr = _PaddleOCR(
                use_textline_orientation=True,
                lang='en',
                text_det_thresh=0.15,
                text_det_box_thresh=0.55,
                use_doc_orientation_classify=False
            )
            
        # 3. Preprocess if requested (to match grading behavior)
        if use_preprocessing:
            ocr_image = self.preprocess_for_handwriting(image)
        else:
            ocr_image = image
            
        # 4. Run OCR to get boxes
        temp_path = Path(f"temp_vis_{uuid.uuid4().hex}.png")
        cv2.imwrite(str(temp_path), ocr_image)
        
        try:
            # Use standard .ocr() method which returns boxes
            # Note: PaddleOCR.ocr() takes (img_path, cls=True/False)
            # User reported cls arg causes issues, so we remove it.
            result = self.paddle_ocr.ocr(str(temp_path))
            
            # 5. Draw boxes on the ORIGINAL image
            vis_image = image.copy()
            
            if result and result[0]:
                import re
                for line in result[0]:
                    # line structure normally: [box, [text, score]]
                    box = line[0]

                    # Normalize/validate box coordinates into int pairs
                    cleaned = []
                    for pt in box:
                        # pt may be tuple/list of numbers or strings
                        try:
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                                x = int(float(pt[0]))
                                y = int(float(pt[1]))
                                cleaned.append((x, y))
                                continue
                            # if pt is a string like '123,456' or contains numbers
                            if isinstance(pt, str):
                                nums = re.findall(r"-?\d+\.?\d*", pt)
                                if len(nums) >= 2:
                                    x = int(float(nums[0])); y = int(float(nums[1]))
                                    cleaned.append((x, y))
                                    continue
                        except Exception:
                            _print(f"[WARN] Skipping invalid box point: {pt}")
                            continue

                    if len(cleaned) < 0:
                        # Not a valid polygon, skip
                        _print(f"[WARN] Skipping invalid box (not enough valid points): {box}")
                        continue

                    pts = np.array(cleaned, np.int32).reshape((-1, 1, 2))
                    # Draw Blue Box (BGR: 255, 0, 0) with thickness 2
                    cv2.polylines(vis_image, [pts], True, (255, 0, 0), 2)
            
            return vis_image
            
        except Exception as e:
            _print(f"[ERR] Visualization failed: {e}")
            return image # Return original if failed
        finally:
            if temp_path.exists():
                temp_path.unlink()
    
    def process_pdf(self, pdf_path, answer_type='official', page_num=0, output_dir='ocr_results', output_format='text', silent=False, no_preprocess: bool = False):
        """
        Process PDF file
        
        Args:
            pdf_path: PDF file path
            answer_type: 'official' (Azure), 'official-paddle' (PaddleOCR no preprocessing), 'handwritten' (PaddleOCR + preprocessing)
            page_num: Page number (0-based)
            output_dir: Output directory
            output_format: 'text' (plain text), 'json' (JSON format), 'both' (both)
            silent: Set to True in MCP mode to disable print output
        
        Returns:
            dict: Dictionary containing OCR results and metadata
        """
        if not silent:
            _print("="*70)
            _print("Unified OCR Processing System")
            _print("="*70)

        mode_descriptions = {
            'official': 'Azure OCR (Official Answers)',
            'official-paddle': 'PaddleOCR (Raw Mode)', 
            'handwritten': 'PaddleOCR + Preprocessing',
            'chandra': 'Chandra OCR (Colab 7B - Markdown Output)'
        }
        if not silent:
            _print(f"Mode: {mode_descriptions.get(answer_type, answer_type)}")
            _print()
        
        # Always render PDF for visualization (even Chandra)
        if not silent:
            _print("[..] Rendering PDF...")
        
        # INCREASED ZOOM to 3.0 (approx 216 DPI) for better small text recognition
        # Previously 2.0 (approx 144 DPI)
        render_zoom = 3.0
        image = self.render_pdf_to_image(pdf_path, page_num, zoom=render_zoom)
        if not silent:
            _print(f"[OK] Image size: {image.shape[1]} x {image.shape[0]}")
        
        # Save image for display
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        img_filename = f"{answer_type}_page{page_num+1}_{timestamp}.png"
        img_path = output_path / img_filename
        cv2.imwrite(str(img_path), image)
        if not silent:
            _print(f"[OK] Saved image: {img_path}")
        else:
            # For Chandra, we still want to establish output dir
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            img_filename = "chandra_processed_internal.png" # Placeholder
            img_path = output_path / f"chandra_page{page_num+1}_placeholder.txt" # Not actual image
        
        # Execute OCR
        if not silent:
            _print(f"\n[..] Executing OCR...")
        
        parsed_answers = None
        ocr_engine = "Unknown"
        result = ""
        layout_image_path_from_server = None

        if answer_type == 'chandra':
            if not silent:
                _print("  Mode: Chandra OCR (Colab 7B)")
            if CHANDRA_AVAILABLE:
                try:
                    # Disable preprocessing to test if raw image works better (avoid artifacts/resizing issues)
                    chandra_resp = self.ocr_with_chandra(pdf_path, page_num, use_preprocessing=False)
                    
                    if isinstance(chandra_resp, dict):
                        result = chandra_resp.get("markdown", "")
                        layout_image_path_from_server = chandra_resp.get("layout_image_path")
                    else:
                        result = chandra_resp if chandra_resp else ""
                        
                    ocr_engine = "Chandra 7B (Qwen2-VL)"
                    parsed_answers = parse_chandra_output(result)
                except Exception as e:
                    _print(f"[ERROR] Chandra execution failed: {e}")
                    result = ""
            else:
                _print("[ERROR] Chandra interface not available.")

        elif answer_type == 'official':
            if not silent:
                _print("  Mode: Azure Vision API")
            result = self.ocr_with_azure(image)
            ocr_engine = "Azure OpenAI Vision"
            
        elif answer_type == 'official-paddle':
            if not silent:
                _print("  Mode: PaddleOCR (no preprocessing)")
            result = self.ocr_with_paddle(image, use_preprocessing=False, use_doc_unwarping=False)
            ocr_engine = "PaddleOCR"
            
        else:  # handwritten
            if not silent:
                _print("  Mode: PaddleOCR + handwriting optimization")
            
            use_pre = not no_preprocess
            if no_preprocess and not silent:
                _print("  [INFO] no_preprocess=True: skipping preprocessing")
                
            result = self.ocr_with_paddle(image, use_preprocessing=use_pre, use_doc_unwarping=use_pre)
            
            if not result and use_pre:
                if not silent:
                    _print("[WARN] OCR empty; retrying with doc unwarping...")
                result = self.ocr_with_paddle(image, use_preprocessing=False, use_doc_unwarping=True)
                
            ocr_engine = "PaddleOCR (Handwriting)"
        
        if result:
            if not silent:
                _print(f"[OK] OCR completed ({len(result)} characters)\n")
            
            # Prepare image info safely
            img_w = 0
            img_h = 0
            img_p = ""
            if 'image' in locals() and image is not None:
                img_w = image.shape[1]
                img_h = image.shape[0]
            if 'img_path' in locals():
                img_p = str(img_path)

            # Build result dictionary
            ocr_result = {
                "ocr_id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "source_file": str(Path(pdf_path).name),
                "source_path": str(pdf_path),
                "page_number": page_num + 1,
                "ocr_type": answer_type,
                "ocr_engine": ocr_engine,
                "text": result,
                "parsed_answers": parsed_answers,
                "character_count": len(result),
                "line_count": len(result.split('\n')),
                "image_path": img_p,
                "layout_image_path": layout_image_path_from_server if 'layout_image_path_from_server' in locals() else None,
                "image_size": {
                    "width": img_w,
                    "height": img_h
                },
                "processing_info": {
                    "zoom_factor": 2.0,
                    "preprocessing": answer_type == 'handwritten',
                    "api_version": "2024-02-01" if answer_type == 'official' else None
                }
            }
            
            # Save result
            base_filename = f"{answer_type}_page{page_num+1}_{timestamp}"
            
            if output_format in ['text', 'both']:
                # For Chandra/HTML/Markdown, use .md extension
                ext = ".md" if answer_type == 'chandra' else ".txt"
                txt_path = output_path / f"{base_filename}{ext}"
                txt_path.write_text(result, encoding='utf-8')
                if not silent:
                    _print(f"[OK] Saved text: {txt_path}")
                
                # Update ocr_result to point to the saved file
                ocr_result["text_file_path"] = str(txt_path)
            
            if output_format in ['json', 'both']:
                json_path = output_path / f"{base_filename}.json"
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(ocr_result, f, ensure_ascii=False, indent=2)
                if not silent:
                    _print(f"[OK] Saved JSON: {json_path}")
            
            # Show preview
            _print("\n" + "="*70)
            _print("OCR Result Preview:")
            _print("="*70)
            lines = result.split('\n')
            preview_lines = 20
            for line in lines[:preview_lines]:
                _print(line)
            if len(lines) > preview_lines:
                total_lines = len(lines)
                _print(f"... ({total_lines - preview_lines} more lines)")
            
            return ocr_result
        else:
            _print("[ERR] OCR failed")
            return None


def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Unified OCR Processing System')
    parser.add_argument('pdf_path', help='PDF file path')
    parser.add_argument('--type', choices=['official', 'official-paddle', 'handwritten'], 
                       default='official', help='OCR type')
    parser.add_argument('--page', type=int, default=0, help='Page number (0-based)')
    parser.add_argument('--all-pages', action='store_true', help='OCR all pages in the PDF (ignores --page)')
    parser.add_argument('--no-preprocess', action='store_true', help='Disable preprocessing (handwritten mode only)')
    parser.add_argument('--output', default='ocr_results', help='Output directory')
    parser.add_argument('--format', choices=['text', 'json', 'both'], 
                       default='both', help='Output format: text (text only), json (JSON only), both (both formats)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf_path):
        _print(f"[ERR] Error: File not found: {args.pdf_path}")
        return 1
    
    ocr = UnifiedOCR()
    if args.all_pages:
        # OCR the entire document page-by-page
        doc = fitz.open(str(args.pdf_path))
        try:
            combined_texts = []
            for page_num in range(doc.page_count):
                page_result = ocr.process_pdf(
                    args.pdf_path,
                    answer_type=args.type,
                    page_num=page_num,
                    output_dir=args.output,
                    output_format=args.format,
                    silent=False,
                    no_preprocess=bool(args.no_preprocess),
                )
                if page_result and page_result.get('text'):
                    combined_texts.append(
                        f"\n===== PAGE {page_num + 1} =====\n" + page_result['text'].rstrip() + "\n"
                    )
        finally:
            doc.close()

        if combined_texts and args.format in ['text', 'both']:
            from datetime import datetime
            out_dir = Path(args.output)
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            combined_path = out_dir / f"{args.type}_all_pages_{ts}.txt"
            combined_path.write_text("\n".join(combined_texts), encoding='utf-8')
            _print(f"[OK] Saved combined text: {combined_path}")

        result = {
            "success": True,
            "source_file": str(Path(args.pdf_path).name),
            "page_count": len(combined_texts),
        } if combined_texts else None
    else:
        result = ocr.process_pdf(
            args.pdf_path,
            answer_type=args.type,
            page_num=args.page,
            output_dir=args.output,
            output_format=args.format,
            no_preprocess=bool(args.no_preprocess),
        )
    
    if result:
        _print("\n[OK] Processing completed!")
        return 0
    else:
        _print("\n[ERR] Processing failed!")
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
