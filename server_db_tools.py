"""
server_db_tools.py – Database MCP tool handlers.

Exports:
  get_official_answer
  update_official_answer
  delete_official_question
"""
import json
import sqlite3
from datetime import datetime
from typing import Dict, Any

from mcp.types import TextContent

from store_parsed_answers import query_official_answers
from server_state import DB_PATH


async def get_official_answer(args: Dict[str, Any]) -> list[TextContent]:
    """Query official answers for an exam."""
    exam_id = args["exam_id"]
    try:
        official_data = query_official_answers(exam_id, DB_PATH)
        if not official_data:
            return [TextContent(type="text", text=json.dumps({
                "success": False,
                "error": f"Official answer for exam {exam_id} not found",
            }, indent=2, ensure_ascii=False))]

        return [TextContent(type="text", text=json.dumps({
            "success":   True,
            "exam_id":   exam_id,
            "questions": official_data["questions"],
        }, indent=2, ensure_ascii=False))]

    except Exception as e:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Error querying official answer: {str(e)}",
        }, indent=2, ensure_ascii=False))]


async def update_official_answer(args: Dict[str, Any]) -> list[TextContent]:
    """Create or update a single question in the official answers DB."""
    exam_id             = args["exam_id"]
    question_number     = args["question_number"]
    new_question_number = args.get("new_question_number")
    question_type       = args.get("question_type")
    mode                = (args.get("mode") or "replace").strip().lower()
    create              = bool(args.get("create", False))
    answer_text         = args.get("answer_text")
    remove_text         = args.get("remove_text")
    total_marks         = args.get("total_marks")
    total_marks_delta   = args.get("total_marks_delta")
    sub_marks           = args.get("sub_marks")
    sub_marks_delta     = args.get("sub_marks_delta")
    sub_criteria        = args.get("sub_criteria")

    # Validate at least one update field
    if all(v is None for v in [
        answer_text, remove_text, total_marks, total_marks_delta,
        sub_marks, sub_marks_delta, sub_criteria,
        new_question_number, question_type,
    ]):
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": "No updates provided. Provide at least one update field.",
        }, indent=2, ensure_ascii=False))]

    if mode not in {"replace", "append", "prepend", "remove"}:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Invalid mode: {mode}",
        }, indent=2, ensure_ascii=False))]

    if mode == "remove" and not remove_text:
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": "mode=remove requires remove_text",
        }, indent=2, ensure_ascii=False))]

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, answer_text, total_marks "
            "FROM questions WHERE exam_id = ? AND question_number = ?",
            (exam_id, question_number),
        )
        row = cursor.fetchone()

        if not row:
            if not create:
                return [TextContent(type="text", text=json.dumps({
                    "success": False,
                    "error": (
                        f"Question not found for exam_id={exam_id}, "
                        f"question_number={question_number}. "
                        "Set create=true to add it."
                    ),
                }, indent=2, ensure_ascii=False))]

            if answer_text is None:
                return [TextContent(type="text", text=json.dumps({
                    "success": False,
                    "error": "create=true requires answer_text",
                }, indent=2, ensure_ascii=False))]

            # Ensure exam record exists
            cursor.execute(
                "SELECT 1 FROM official_answers WHERE exam_id = ?", (exam_id,)
            )
            if not cursor.fetchone():
                cursor.execute(
                    "INSERT INTO official_answers "
                    "(exam_id, type, created_at, updated_at) VALUES (?, 'official_answer', ?, ?)",
                    (exam_id, datetime.now(), datetime.now()),
                )

            cursor.execute(
                "INSERT OR REPLACE INTO questions "
                "(exam_id, question_number, answer_text, total_marks, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    exam_id,
                    question_number,
                    answer_text,
                    int(total_marks) if total_marks is not None else 0,
                    datetime.now(),
                ),
            )
            question_id = int(cursor.lastrowid)

        else:
            question_id    = int(row["id"])
            existing_text  = row["answer_text"] or ""

            # Rename question_number if requested
            if new_question_number:
                cursor.execute(
                    "SELECT 1 FROM questions WHERE exam_id = ? AND question_number = ?",
                    (exam_id, new_question_number),
                )
                if cursor.fetchone():
                    return [TextContent(type="text", text=json.dumps({
                        "success": False,
                        "error": f"new_question_number already exists: {new_question_number}",
                    }, indent=2, ensure_ascii=False))]
                cursor.execute(
                    "UPDATE questions SET question_number = ? WHERE id = ?",
                    (new_question_number, question_id),
                )
                question_number = new_question_number

            # Apply text changes
            if answer_text is not None or remove_text is not None:
                if mode == "replace":
                    new_text = answer_text or ""
                elif mode == "append":
                    add      = answer_text or ""
                    new_text = existing_text + ("\n" if existing_text and add else "") + add
                elif mode == "prepend":
                    add      = answer_text or ""
                    new_text = add + ("\n" if existing_text and add else "") + existing_text
                else:  # remove
                    new_text = existing_text.replace(remove_text, "")

                cursor.execute(
                    "UPDATE questions SET answer_text = ? WHERE id = ?",
                    (new_text, question_id),
                )

        # question_type
        if question_type is not None:
            cursor.execute(
                "UPDATE questions SET question_type = ? WHERE id = ?",
                (str(question_type), question_id),
            )

        # total_marks (absolute or delta)
        if total_marks_delta is not None:
            cursor.execute("SELECT total_marks FROM questions WHERE id = ?", (question_id,))
            cur_tm = cursor.fetchone()[0] or 0
            cursor.execute(
                "UPDATE questions SET total_marks = ? WHERE id = ?",
                (int(cur_tm) + int(total_marks_delta), question_id),
            )
        elif total_marks is not None:
            cursor.execute(
                "UPDATE questions SET total_marks = ? WHERE id = ?",
                (int(total_marks), question_id),
            )

        # sub_marks_delta: adjust existing mark_values by position
        if sub_marks_delta is not None:
            cursor.execute(
                "SELECT id, mark_value, mark_order "
                "FROM sub_marks WHERE question_id = ? ORDER BY mark_order",
                (question_id,),
            )
            existing = cursor.fetchall()
            if len(existing) != len(sub_marks_delta):
                return [TextContent(type="text", text=json.dumps({
                    "success": False,
                    "error": (
                        f"sub_marks_delta length mismatch: "
                        f"existing={len(existing)} delta={len(sub_marks_delta)}"
                    ),
                }, indent=2, ensure_ascii=False))]
            for sm_row, delta in zip(existing, sub_marks_delta):
                new_val = int(sm_row["mark_value"]) + int(delta)
                cursor.execute(
                    "UPDATE sub_marks SET mark_value = ? WHERE id = ?",
                    (new_val, int(sm_row["id"])),
                )

        # sub_criteria: update criteria text by position (marks unchanged)
        if sub_criteria is not None:
            cursor.execute(
                "SELECT id, mark_order "
                "FROM sub_marks WHERE question_id = ? ORDER BY mark_order",
                (question_id,),
            )
            existing = cursor.fetchall()
            if len(existing) != len(sub_criteria):
                return [TextContent(type="text", text=json.dumps({
                    "success": False,
                    "error": (
                        f"sub_criteria length mismatch: "
                        f"existing={len(existing)} criteria={len(sub_criteria)}"
                    ),
                }, indent=2, ensure_ascii=False))]
            for sm_row, crit in zip(existing, sub_criteria):
                cursor.execute(
                    "UPDATE sub_marks SET grading_criteria = ? WHERE id = ?",
                    (crit, int(sm_row["id"])),
                )

        # sub_marks: full replacement
        if sub_marks is not None:
            cursor.execute("DELETE FROM sub_marks WHERE question_id = ?", (question_id,))
            for idx, item in enumerate(sub_marks, start=1):
                if isinstance(item, dict):
                    mark_val = int(item.get("mark_value", 0))
                    crit     = item.get("grading_criteria")
                else:
                    mark_val = int(item)
                    crit     = None
                cursor.execute(
                    "INSERT INTO sub_marks "
                    "(question_id, mark_value, mark_order, grading_criteria) "
                    "VALUES (?, ?, ?, ?)",
                    (question_id, mark_val, idx, crit),
                )

        # Touch exam updated_at
        try:
            cursor.execute(
                "UPDATE official_answers SET updated_at = ? WHERE exam_id = ?",
                (datetime.now(), exam_id),
            )
        except Exception:
            pass

        conn.commit()

        # Return snapshot of updated question
        cursor.execute(
            "SELECT question_number, answer_text, total_marks FROM questions WHERE id = ?",
            (question_id,),
        )
        q_row = cursor.fetchone()
        cursor.execute(
            "SELECT mark_value, mark_order "
            "FROM sub_marks WHERE question_id = ? ORDER BY mark_order",
            (question_id,),
        )
        sub_rows = cursor.fetchall()

        return [TextContent(type="text", text=json.dumps({
            "success": True,
            "exam_id": exam_id,
            "question": {
                "question_number": q_row["question_number"],
                "answer_text":     q_row["answer_text"],
                "total_marks":     q_row["total_marks"],
                "sub_marks": [
                    {"mark_value": r["mark_value"], "mark_order": r["mark_order"]}
                    for r in sub_rows
                ],
            },
        }, indent=2, ensure_ascii=False))]

    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Error updating official answer: {str(e)}",
        }, indent=2, ensure_ascii=False))]
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


async def delete_official_question(args: Dict[str, Any]) -> list[TextContent]:
    """Delete a question and its sub_marks rows."""
    exam_id         = args["exam_id"]
    question_number = args["question_number"]

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id FROM questions WHERE exam_id = ? AND question_number = ?",
            (exam_id, question_number),
        )
        row = cursor.fetchone()
        if not row:
            return [TextContent(type="text", text=json.dumps({
                "success": False,
                "error": (
                    f"Question not found for exam_id={exam_id}, "
                    f"question_number={question_number}"
                ),
            }, indent=2, ensure_ascii=False))]

        question_id = int(row["id"])
        cursor.execute("DELETE FROM sub_marks  WHERE question_id = ?", (question_id,))
        cursor.execute("DELETE FROM questions  WHERE id          = ?", (question_id,))

        try:
            cursor.execute(
                "UPDATE official_answers SET updated_at = ? WHERE exam_id = ?",
                (datetime.now(), exam_id),
            )
        except Exception:
            pass

        conn.commit()

        return [TextContent(type="text", text=json.dumps({
            "success": True,
            "exam_id": exam_id,
            "deleted": {"question_number": question_number},
        }, indent=2, ensure_ascii=False))]

    except Exception as e:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return [TextContent(type="text", text=json.dumps({
            "success": False,
            "error": f"Error deleting official answer: {str(e)}",
        }, indent=2, ensure_ascii=False))]
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass
