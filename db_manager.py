"""
Database Manager for OCR Grading System
Handles all database operations for official answers and student submissions
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path

from question_number_utils import normalize_question_number, question_sort_key


class DatabaseManager:
    def __init__(self, db_path: str = "grading_system.db"):
        """Initialize database connection and create tables if needed"""
        self.db_path = db_path
        self.connection = None
        self.cursor = None
        self._connect()
        self._initialize_schema()
    
    def _connect(self):
        """Establish database connection"""
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row  # Enable column access by name
        self.cursor = self.connection.cursor()
    
    def _initialize_schema(self):
        """Create tables if they don't exist"""
        schema_path = Path(__file__).parent / "database_schema.sql"
        if schema_path.exists():
            try:
                # Try UTF-8 first
                with open(schema_path, 'r', encoding='utf-8') as f:
                    schema_sql = f.read()
            except UnicodeDecodeError:
                # Fallback to UTF-16 (common on Windows PowerShell output)
                with open(schema_path, 'r', encoding='utf-16') as f:
                    schema_sql = f.read()
            
            self.cursor.executescript(schema_sql)
            self.connection.commit()
    
    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
    
    # ========== Official Answers Management ==========
    
    def insert_official_answers(self, json_data: Dict) -> int:
        """
        Insert official answers from OCR JSON
        Returns the exam record ID
        """
        exam_id = json_data.get('exam_id')
        
        # Check if exam already exists
        self.cursor.execute(
            "SELECT id FROM official_answers WHERE exam_id = ?",
            (exam_id,)
        )
        existing = self.cursor.fetchone()
        
        if existing:
            print(f"⚠️  Exam {exam_id} already exists. Updating...")
            # Delete old data (sub_marks first due to foreign key)
            self.cursor.execute(
                """DELETE FROM sub_marks 
                   WHERE question_id IN (
                       SELECT id FROM questions WHERE exam_id = ?
                   )""",
                (exam_id,)
            )
            self.cursor.execute(
                "DELETE FROM questions WHERE exam_id = ?",
                (exam_id,)
            )
            # Update exam metadata
            self.cursor.execute(
                """UPDATE official_answers 
                   SET pdf_source = ?, total_pages = ?, updated_at = ?
                   WHERE exam_id = ?""",
                (json_data.get('pdf_source'), 
                 json_data.get('total_pages'),
                 datetime.now(),
                 exam_id)
            )
            exam_record_id = existing[0]
        else:
            # Insert new exam
            self.cursor.execute(
                """INSERT INTO official_answers 
                   (exam_id, type, pdf_source, total_pages)
                   VALUES (?, ?, ?, ?)""",
                (exam_id,
                 json_data.get('type', 'official_answer'),
                 json_data.get('pdf_source'),
                 json_data.get('total_pages'))
            )
            exam_record_id = self.cursor.lastrowid
            print(f"✓ Created exam record: {exam_id}")
        
        # Insert questions
        questions = json_data.get('questions', [])
        for q in questions:
            question_number = normalize_question_number(q.get('question_number'))
            question_type = q.get('question_type', 'short_answer')
            if not question_number:
                continue
            
            # Supports two formats:
            # 1. Old format: {answer_text: "...", total_marks: X, sub_marks: []}
            # 2. New format: {sub_questions: [{answer_text: "...", marks: X}], total_marks: X}
            
            if 'sub_questions' in q:
                # New format - extract answer from sub_questions
                sub_questions = q.get('sub_questions', [])
                # Combine answers from all sub-questions
                answer_parts = []
                marks_list = []
                criteria_list = []  # Added: grading criteria list
                for sq in sub_questions:
                    sub_num = sq.get('sub_number', '')
                    sub_ans = sq.get('answer_text', '')
                    sub_mark = sq.get('marks', 0)
                    sub_criteria = sq.get('grading_criteria', '')  # Added
                    answer_parts.append(f"{sub_num}) {sub_ans}" if sub_num else sub_ans)
                    marks_list.append(sub_mark)
                    criteria_list.append(sub_criteria)
                
                answer_text = '\n'.join(answer_parts)
                # Prefer explicit total_marks from parser (some parsers don't provide per-sub marks)
                explicit_total = q.get('total_marks', None)
                try:
                    explicit_total_int = int(explicit_total) if explicit_total is not None else None
                except Exception:
                    explicit_total_int = None

                if explicit_total_int is not None and explicit_total_int > 0:
                    total_marks = explicit_total_int
                else:
                    total_marks = sum(marks_list)
                sub_marks = marks_list
                sub_criteria_items = criteria_list  # Added
            else:
                # Old format
                answer_text = q.get('answer_text')
                total_marks = q.get('total_marks')
                sub_marks = q.get('sub_marks', [])
                sub_criteria_items = []  # Added
            
            # Insert question (add question_type)
            self.cursor.execute(
                """INSERT OR REPLACE INTO questions 
                   (exam_id, question_number, answer_text, total_marks, question_type)
                   VALUES (?, ?, ?, ?, ?)""",
                (exam_id, question_number, answer_text, total_marks, question_type)
            )
            question_id = self.cursor.lastrowid
            
            # Insert sub_marks (add grading_criteria)
            for idx, mark in enumerate(sub_marks):
                criteria = sub_criteria_items[idx] if idx < len(sub_criteria_items) else None
                self.cursor.execute(
                    """INSERT INTO sub_marks 
                       (question_id, mark_value, mark_order, grading_criteria)
                       VALUES (?, ?, ?, ?)""",
                    (question_id, mark, idx, criteria)
                )
        
        self.connection.commit()
        print(f"✓ Inserted {len(questions)} questions for {exam_id}")
        return exam_record_id
    
    def load_official_answers_from_json(self, json_path: str) -> int:
        """Load official answers from JSON file"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return self.insert_official_answers(data)
    
    def get_official_answer(self, exam_id: str, question_number: str) -> Optional[Dict]:
        """Retrieve official answer for a specific question"""
        self.cursor.execute(
            """SELECT q.*, GROUP_CONCAT(sm.mark_value, ',') as sub_marks_str
               FROM questions q
               LEFT JOIN sub_marks sm ON q.id = sm.question_id
               WHERE q.exam_id = ? AND q.question_number = ?
               GROUP BY q.id""",
            (exam_id, question_number)
        )
        row = self.cursor.fetchone()
        if not row:
            # Fallback: normalized match
            norm = normalize_question_number(question_number)
            if norm and norm != question_number:
                self.cursor.execute(
                    """SELECT q.*, GROUP_CONCAT(sm.mark_value, ',') as sub_marks_str
                       FROM questions q
                       LEFT JOIN sub_marks sm ON q.id = sm.question_id
                       WHERE q.exam_id = ?
                       GROUP BY q.id""",
                    (exam_id,)
                )
                for r in self.cursor.fetchall():
                    if normalize_question_number(r["question_number"]) == norm:
                        row = r
                        break
        if row:
            result = dict(row)
            # Parse sub_marks string back to list
            if result['sub_marks_str']:
                result['sub_marks'] = [int(x) for x in result['sub_marks_str'].split(',')]
            else:
                result['sub_marks'] = []
            del result['sub_marks_str']
            return result
        return None

    def get_all_exam_ids(self) -> List[str]:
        """Get list of all available exam IDs"""
        self.cursor.execute("SELECT exam_id FROM official_answers ORDER BY created_at DESC")
        return [row['exam_id'] for row in self.cursor.fetchall()]

    def rename_exam(self, old_id: str, new_id: str) -> None:
        """Rename an exam_id in both official_answers and questions tables."""
        if old_id == new_id:
            return
        # Check new_id doesn't already exist
        self.cursor.execute(
            "SELECT id FROM official_answers WHERE exam_id = ?", (new_id,)
        )
        if self.cursor.fetchone():
            raise ValueError(f"Exam ID '{new_id}' already exists.")
        self.cursor.execute(
            "UPDATE official_answers SET exam_id = ? WHERE exam_id = ?",
            (new_id, old_id)
        )
        self.cursor.execute(
            "UPDATE questions SET exam_id = ? WHERE exam_id = ?",
            (new_id, old_id)
        )
        self.connection.commit()

    def get_all_questions_for_exam(self, exam_id: str) -> List[Dict]:
        """Get all questions for an exam"""
        self.cursor.execute(
            """SELECT q.*, GROUP_CONCAT(sm.mark_value, ',') as sub_marks_str
               FROM questions q
               LEFT JOIN sub_marks sm ON q.id = sm.question_id
               WHERE q.exam_id = ?
               GROUP BY q.id
               ORDER BY q.question_number""",
            (exam_id,)
        )
        results = []
        for row in self.cursor.fetchall():
            result = dict(row)
            if result['sub_marks_str']:
                result['sub_marks'] = [int(x) for x in result['sub_marks_str'].split(',')]
            else:
                result['sub_marks'] = []
            del result['sub_marks_str']
            results.append(result)
        return results
    
    # ========== Question CRUD ==========

    def update_question(self, question_id: int, answer_text: str, total_marks) -> None:
        """Update answer_text and total_marks for an existing question."""
        self.cursor.execute(
            "UPDATE questions SET answer_text = ?, total_marks = ? WHERE id = ?",
            (answer_text, total_marks, int(question_id))
        )
        self.connection.commit()

    def insert_question(self, exam_id: str, question_number: str, answer_text: str, total_marks) -> int:
        """Insert a new question and return its id."""
        self.cursor.execute(
            "INSERT INTO questions (exam_id, question_number, answer_text, total_marks, created_at) VALUES (?, ?, ?, ?, ?)",
            (exam_id, question_number, answer_text, total_marks, datetime.now())
        )
        self.connection.commit()
        return self.cursor.lastrowid

    def delete_question(self, question_id: int) -> None:
        """Delete a question and its sub_marks."""
        self.cursor.execute("DELETE FROM sub_marks WHERE question_id = ?", (int(question_id),))
        self.cursor.execute("DELETE FROM questions WHERE id = ?", (int(question_id),))
        self.connection.commit()

    # ========== Student Submissions Management ==========
    
    def insert_student_submission(self, json_data: Dict, exam_id: str = None) -> int:
        """
        Insert student submission from OCR JSON
        Returns submission ID
        """
        student_name = json_data.get('Name', 'Unknown')
        
        self.cursor.execute(
            """INSERT INTO student_submissions 
               (student_name, exam_id, total_pages)
               VALUES (?, ?, ?)""",
            (student_name, exam_id, len(json_data.get('Answers', [])))
        )
        submission_id = self.cursor.lastrowid
        
        # Insert student answers
        for answer in json_data.get('Answers', []):
            self.cursor.execute(
                """INSERT INTO student_answers 
                   (submission_id, question_number, answer_text)
                   VALUES (?, ?, ?)""",
                (submission_id, normalize_question_number(answer.get('Qn')), answer.get('Ans'))
            )
        
        self.connection.commit()
        print(f"✓ Inserted submission for {student_name} (ID: {submission_id})")
        return submission_id
    
    def load_student_submission_from_json(self, json_path: str, exam_id: str = None) -> int:
        """Load student submission from JSON file"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return self.insert_student_submission(data, exam_id)
    
    def get_student_answer(self, submission_id: int, question_number: str) -> Optional[Dict]:
        """Get student's answer for a specific question"""
        self.cursor.execute(
            """SELECT * FROM student_answers 
               WHERE submission_id = ? AND question_number = ?""",
            (submission_id, question_number)
        )
        row = self.cursor.fetchone()
        return dict(row) if row else None
    
    def update_student_score(self, submission_id: int, question_number: str, 
                           score: float, max_score: int, feedback: str):
        """Update grading for a student's answer"""
        self.cursor.execute(
            """UPDATE student_answers 
               SET score = ?, max_score = ?, feedback = ?, graded_at = ?
               WHERE submission_id = ? AND question_number = ?""",
            (score, max_score, feedback, datetime.now(), submission_id, question_number)
        )
        self.connection.commit()
    
    def get_submission_summary(self, submission_id: int) -> Dict:
        """Get summary of a student submission with scores"""
        # Get submission info
        self.cursor.execute(
            """SELECT * FROM student_submissions WHERE id = ?""",
            (submission_id,)
        )
        submission = dict(self.cursor.fetchone())
        
        # Get all answers with scores
        self.cursor.execute(
            """SELECT * FROM student_answers WHERE submission_id = ?
               ORDER BY question_number""",
            (submission_id,)
        )
        answers = [dict(row) for row in self.cursor.fetchall()]
        answers.sort(key=lambda a: question_sort_key(a.get('question_number')))
        
        submission['answers'] = answers
        submission['total_scored'] = sum(a['score'] for a in answers if a['score'])
        submission['total_possible'] = sum(a['max_score'] for a in answers if a['max_score'])
        
        return submission
    
    # ========== Search & Retrieval ==========
    
    def search_answers(self, query: str, exam_id: str = None, limit: int = 5) -> List[Dict]:
        """Full-text search for answers (for RAG)"""
        if exam_id:
            sql = """SELECT * FROM questions_fts 
                     WHERE questions_fts MATCH ? AND exam_id = ?
                     ORDER BY rank LIMIT ?"""
            self.cursor.execute(sql, (query, exam_id, limit))
        else:
            sql = """SELECT * FROM questions_fts 
                     WHERE questions_fts MATCH ?
                     ORDER BY rank LIMIT ?"""
            self.cursor.execute(sql, (query, limit))
        
        return [dict(row) for row in self.cursor.fetchall()]
    
    # ========== Statistics ==========
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        stats = {}
        
        self.cursor.execute("SELECT COUNT(*) FROM official_answers")
        stats['total_exams'] = self.cursor.fetchone()[0]
        
        self.cursor.execute("SELECT COUNT(*) FROM questions")
        stats['total_questions'] = self.cursor.fetchone()[0]
        
        self.cursor.execute("SELECT COUNT(*) FROM student_submissions")
        stats['total_submissions'] = self.cursor.fetchone()[0]
        
        self.cursor.execute(
            "SELECT COUNT(*) FROM student_submissions WHERE graded = 1"
        )
        stats['graded_submissions'] = self.cursor.fetchone()[0]
        
        return stats


# ========== Usage Example ==========

if __name__ == "__main__":
    # Initialize database
    db = DatabaseManager("grading_system.db")
    
    print("\n" + "="*70)
    print("Database Manager - Official Answers Import")
    print("="*70)
    
    # Example: Load ITP4868 official answers
    json_path = "oans/ITP4868_Test_2223_Ans_answers_20251113_011732.json"
    
    if os.path.exists(json_path):
        print(f"\nLoading official answers from: {json_path}")
        exam_id = db.load_official_answers_from_json(json_path)
        print(f"✓ Successfully loaded exam record ID: {exam_id}")
        
        # Verify by retrieving a question
        print("\nRetrieving Q1 to verify:")
        q1 = db.get_official_answer("ITP4868_Test_2223_Ans", "Q1")
        if q1:
            print(f"  Question: {q1['question_number']}")
            print(f"  Total Marks: {q1['total_marks']}")
            print(f"  Sub Marks: {q1['sub_marks']}")
            print(f"  Answer Preview: {q1['answer_text'][:100]}...")
    
    # Display statistics
    print("\n" + "="*70)
    print("Database Statistics")
    print("="*70)
    stats = db.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    db.close()
    print("\n✓ Database connection closed")
