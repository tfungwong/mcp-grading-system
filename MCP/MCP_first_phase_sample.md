================================================================================
## This is the output of current MCP
================================================================================
Auto Grading System - Single Processing Mode
================================================================================

Found 1 new PDF files:
   - test_student_c.pdf

================================================================================
Processing file: test_student_c.pdf
================================================================================

[Step 1/3] OCR Text Extraction
    Initializing OCR engine...
資訊: 找不到提供模式的檔案。
C:\Users\tfung\OneDrive\Desktop\FYP\fyp\lib\site-packages\paddle\utils\cpp_extension\extension_utils.py:718: UserWarning: No ccache found. Please be aware that recompiling all source files may be required. You can download and install ccache from: https://github.com/ccache/ccache/blob/master/doc/INSTALL.md
  warnings.warn(warning_message)
Creating model: ('PP-LCNet_x1_0_textline_ori', None)
Model files already exist. Using cached files. To redownload, please delete the directory manually: `C:\Users\tfung\.paddlex\official_models\PP-LCNet_x1_0_textline_ori`.
WARNING: Logging before InitGoogleLogging() is written to STDERR
I1124 03:12:41.210990 26360 onednn_context.cc:81] oneDNN v3.6.2
Creating model: ('PP-OCRv5_server_det', None)
Model files already exist. Using cached files. To redownload, please delete the directory manually: `C:\Users\tfung\.paddlex\official_models\PP-OCRv5_server_det`.
Creating model: ('en_PP-OCRv5_mobile_rec', None)
Model files already exist. Using cached files. To redownload, please delete the directory manually: `C:\Users\tfung\.paddlex\official_models\en_PP-OCRv5_mobile_rec`.

    Processing PDF: test_student_c.pdf
    Student name: test_student
    Total pages: 1

    Processing page 1/1...
   ✓ Detected 29 text regions
   ✓ Identified 2 questions

    OCR completed, saved: test_student_answers_20251124_031242.json
    Extracted 2 answers

[Step 2/3] AI Automatic Grading

 Starting automatic grading...
   Exam: ITP4868_Test_2223_Ans
   Student: test_student
   Model: deepseek-r1:14b
   Prompt mode: ocr_tolerant
   ✓ Loaded 5 official answers
✓ Inserted submission for test_student (ID: 17)
   ✓ Created submission record (ID: 17)

    Preparing to grade each question (2 total)
    Question-by-question mode - Avoid token limits


   ======================================================================
    [1/2] Grading Q1 (max marks: 8.0)
   ======================================================================
   Student answer length: 543 chars
   Official answer length: 661 chars
    Calling AI for grading...
    Grading completed!
    Score: 8/8.0 (100.0%)
    Feedback: The answer correctly identifies all four characteristics of a data warehouse and explains the proces...
    Saved to database
    Running total: 8.0/8.0 (100.0%)

   ======================================================================
    [2/2] Grading Q2 (max marks: 8.0)
   ======================================================================
   Student answer length: 201 chars
   Official answer length: 257 chars
    Calling AI for grading...
    Grading completed!
    Score: 7.0/8.0 (87.5%)
    Feedback: Most concepts are correctly identified with minor omissions.
    Saved to database
    Running total: 15.0/16.0 (93.8%)

   ======================================================================
    All questions graded!
   ======================================================================
    Final total: 15.0/16.0 (93.8%)
    Graded questions: 2/2
    All results saved to database

    Report generated:
      - test_student_grading_report_20251124_031337.txt
      - test_student_grading_report_20251124_031337.json

[Step 3/3] Mark as Processed

 test_student_c.pdf processing completed!

================================================================================
Processing Complete
================================================================================
 Success: 1 files
 Failed: 0 files


================================================================================
Test Complete!
================================================================================