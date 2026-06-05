"""
Store parsed answer JSON to SQLite database.
Handles transformation from flat JSON structure to normalized database schema.
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime
import sys

from question_number_utils import normalize_question_number, question_sort_key

def store_parsed_json_to_db(json_file_or_data, db_path='grading_system.db'):
    """
    Store parsed answer JSON to database.
    
    Args:
        json_file_or_data: Either a file path (str/Path) or parsed dict
        db_path: Path to SQLite database file
    
    Returns:
        dict: {
            'success': bool,
            'exam_id': str,
            'questions_inserted': int,
            'sub_marks_inserted': int,
            'error': str (if failed)
        }
    """
    
    # Load JSON data
    if isinstance(json_file_or_data, (str, Path)):
        with open(json_file_or_data, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = json_file_or_data
    
    exam_id = data.get('exam_id')
    questions = data.get('questions', [])
    
    if not exam_id:
        return {'success': False, 'error': 'Missing exam_id in JSON'}
    
    if not questions:
        return {'success': False, 'error': 'No questions found in JSON'}
    
    conn = None
    try:
        # Connect to database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Start transaction
        cursor.execute('BEGIN TRANSACTION')
        
        # Insert into official_answers table
        cursor.execute('''
            INSERT OR REPLACE INTO official_answers (exam_id, type, created_at, updated_at)
            VALUES (?, 'official_answer', ?, ?)
        ''', (exam_id, datetime.now(), datetime.now()))
        
        questions_inserted = 0
        sub_marks_inserted = 0
        
        # Process each question
        for question in questions:
            question_number = normalize_question_number(question.get('question_number'))
            question_type = question.get('question_type', '')
            total_marks = question.get('total_marks', 0)
            sub_questions = question.get('sub_questions', [])

            if not question_number:
                # Skip malformed entries
                continue
            
            # Build answer_text from sub_questions
            if sub_questions:
                answer_parts = []
                for sub_q in sub_questions:
                    sub_number = sub_q.get('sub_number', '')
                    answer_text = sub_q.get('answer_text', '')
                    if sub_number and answer_text:
                        answer_parts.append(f"{sub_number}: {answer_text}")
                answer_text_combined = '; '.join(answer_parts)
            else:
                answer_text_combined = question.get('answer_text', '')
            
            # Insert into questions table
            cursor.execute('''
                INSERT OR REPLACE INTO questions 
                (exam_id, question_number, answer_text, total_marks, created_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (exam_id, question_number, answer_text_combined, total_marks, datetime.now()))
            
            question_id = cursor.lastrowid
            questions_inserted += 1
            
            # Insert sub_marks
            if sub_questions:
                # Delete existing sub_marks for this question
                cursor.execute('DELETE FROM sub_marks WHERE question_id = ?', (question_id,))
                
                for idx, sub_q in enumerate(sub_questions, start=1):
                    marks = sub_q.get('marks', 0)
                    
                    cursor.execute('''
                        INSERT INTO sub_marks (question_id, mark_value, mark_order)
                        VALUES (?, ?, ?)
                    ''', (question_id, marks, idx))
                    
                    sub_marks_inserted += 1
        
        # Commit transaction
        conn.commit()
        
        return {
            'success': True,
            'exam_id': exam_id,
            'questions_inserted': questions_inserted,
            'sub_marks_inserted': sub_marks_inserted
        }
        
    except sqlite3.Error as e:
        if conn:
            conn.rollback()
        return {
            'success': False,
            'error': f'Database error: {str(e)}'
        }
    
    except Exception as e:
        if conn:
            conn.rollback()
        return {
            'success': False,
            'error': f'Unexpected error: {str(e)}'
        }
    
    finally:
        if conn:
            conn.close()


def query_official_answers(exam_id, db_path='grading_system.db'):
    """
    Query official answers from database.
    
    Args:
        exam_id: Exam identifier
        db_path: Path to SQLite database
    
    Returns:
        dict: {
            'exam_id': str,
            'questions': list of dict with question details and sub_marks
        }
    """
    conn = None
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Get questions
        cursor.execute('''
            SELECT id, question_number, answer_text, total_marks
            FROM questions
            WHERE exam_id = ?
                        ORDER BY
                            CASE
                                WHEN question_number GLOB '[0-9]*' AND question_number NOT GLOB '*[^0-9]*' THEN 0
                                ELSE 1
                            END,
                            CASE
                                WHEN question_number GLOB '[0-9]*' AND question_number NOT GLOB '*[^0-9]*'
                                THEN CAST(question_number AS INTEGER)
                                ELSE NULL
                            END,
                            question_number
        ''', (exam_id,))
        
        questions = []
        for row in cursor.fetchall():
            question_id = row['id']
            question_number = row['question_number']
            answer_text = row['answer_text']
            total_marks = row['total_marks']
            
            # Get sub_marks
            cursor.execute('''
                SELECT mark_value, mark_order
                FROM sub_marks
                WHERE question_id = ?
                ORDER BY mark_order
            ''', (question_id,))
            
            sub_marks = [dict(mark_row) for mark_row in cursor.fetchall()]
            
            questions.append({
                'id': question_id,
                'question_number': question_number,
                'answer_text': answer_text,
                'total_marks': total_marks,
                'sub_marks': sub_marks
            })

        questions.sort(key=lambda q: question_sort_key(q.get('question_number')))
        
        return {
            'exam_id': exam_id,
            'questions': questions
        }
        
    except Exception as e:
        return {
            'error': f'Query error: {str(e)}'
        }
    
    finally:
        if conn:
            conn.close()


def verify_database_insertion(exam_id, expected_questions, db_path='grading_system.db'):
    """
    Verify that database insertion was successful.
    
    Args:
        exam_id: Exam identifier
        expected_questions: Expected number of questions
        db_path: Path to SQLite database
    
    Returns:
        dict: Verification results with success status and details
    """
    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check official_answers
        cursor.execute('SELECT COUNT(*) FROM official_answers WHERE exam_id = ?', (exam_id,))
        official_count = cursor.fetchone()[0]
        
        # Check questions
        cursor.execute('SELECT COUNT(*) FROM questions WHERE exam_id = ?', (exam_id,))
        question_count = cursor.fetchone()[0]
        
        # Check total marks
        cursor.execute('SELECT SUM(total_marks) FROM questions WHERE exam_id = ?', (exam_id,))
        total_marks = cursor.fetchone()[0] or 0
        
        # Check sub_marks
        cursor.execute('''
            SELECT COUNT(*) FROM sub_marks 
            WHERE question_id IN (
                SELECT id FROM questions WHERE exam_id = ?
            )
        ''', (exam_id,))
        sub_marks_count = cursor.fetchone()[0]
        
        success = (official_count == 1 and question_count == expected_questions)
        
        return {
            'success': success,
            'exam_id': exam_id,
            'official_answers_count': official_count,
            'questions_count': question_count,
            'expected_questions': expected_questions,
            'total_marks': total_marks,
            'sub_marks_count': sub_marks_count
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Verification error: {str(e)}'
        }
    
    finally:
        if conn:
            conn.close()


if __name__ == '__main__':
    # Test with COMP3211_2024_Quiz_final.json
    test_json = Path(__file__).parent / 'ANS_OCR' / 'ocr' / 'COMP3211_2024_Quiz_final.json'
    
    if not test_json.exists():
        print(f"[ERROR] Test file not found: {test_json}")
        sys.exit(1)
    
    print(f"[INFO] Testing database insertion with {test_json.name}")
    
    # Store to database
    result = store_parsed_json_to_db(test_json)
    
    if result['success']:
        print(f"[OK] Successfully stored to database:")
        print(f"  - Exam ID: {result['exam_id']}")
        print(f"  - Questions inserted: {result['questions_inserted']}")
        print(f"  - Sub-marks inserted: {result['sub_marks_inserted']}")
        
        # Verify insertion
        print(f"\n[INFO] Verifying database insertion...")
        verify_result = verify_database_insertion(
            result['exam_id'], 
            result['questions_inserted']
        )
        
        if verify_result['success']:
            print(f"[OK] Verification passed:")
            print(f"  - Questions count: {verify_result['questions_count']}")
            print(f"  - Total marks: {verify_result['total_marks']}")
            print(f"  - Sub-marks count: {verify_result['sub_marks_count']}")
        else:
            print(f"[WARN] Verification failed:")
            print(f"  - Expected: {verify_result['expected_questions']}")
            print(f"  - Found: {verify_result['questions_count']}")
            if 'error' in verify_result:
                print(f"  - Error: {verify_result['error']}")
        
        # Query and display
        print(f"\n[INFO] Querying official answers from database...")
        query_result = query_official_answers(result['exam_id'])
        
        if 'error' not in query_result:
            print(f"[OK] Retrieved {len(query_result['questions'])} questions:")
            for q in query_result['questions']:
                print(f"  - {q['question_number']}: {q['total_marks']} marks, {len(q['sub_marks'])} sub-marks")
        else:
            print(f"[ERROR] Query failed: {query_result['error']}")
    else:
        print(f"[ERROR] Database insertion failed:")
        print(f"  {result['error']}")
        sys.exit(1)
