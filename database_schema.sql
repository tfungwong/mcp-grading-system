CREATE TABLE IF NOT EXISTS official_answers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        exam_id TEXT UNIQUE NOT NULL,
        type TEXT DEFAULT 'official_answer',
        pdf_source TEXT,
        total_pages INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        exam_id TEXT NOT NULL,
        question_number TEXT NOT NULL,
        answer_text TEXT NOT NULL,
        total_marks REAL,
        section TEXT,
        question_num INTEGER,
        question_type TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(exam_id, question_number),
        FOREIGN KEY (exam_id) REFERENCES official_answers(exam_id)
    );
CREATE TABLE IF NOT EXISTS sub_marks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question_id INTEGER NOT NULL,
        mark_value REAL NOT NULL,
        mark_order INTEGER NOT NULL,
        grading_criteria TEXT,
        FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
    );
CREATE TABLE IF NOT EXISTS student_submissions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        exam_id TEXT NOT NULL,
        student_name TEXT NOT NULL,
        submission_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        total_score REAL,
        grading_status TEXT DEFAULT 'pending',
        FOREIGN KEY (exam_id) REFERENCES official_answers(exam_id)
    );
CREATE TABLE IF NOT EXISTS student_answers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        submission_id INTEGER NOT NULL,
        question_id INTEGER NOT NULL,
        answer_text TEXT,
        score REAL,
        feedback TEXT,
        grading_time TIMESTAMP,
        FOREIGN KEY (submission_id) REFERENCES student_submissions(id) ON DELETE CASCADE,
        FOREIGN KEY (question_id) REFERENCES questions(id)
    );
CREATE TABLE IF NOT EXISTS grading_jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        submission_id INTEGER NOT NULL,
        status TEXT DEFAULT 'pending',
        started_at TIMESTAMP,
        completed_at TIMESTAMP,
        error_message TEXT,
        FOREIGN KEY (submission_id) REFERENCES student_submissions(id) ON DELETE CASCADE
    );
