import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from google import genai
from pydantic import BaseModel

DB_PATH = os.getenv("SQLITE_PATH", "/tmp/phone_records.db")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

app = FastAPI(title="不明電話番号 検索＆記録アプリ")
templates = Jinja2Templates(directory="templates")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS call_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phone_number TEXT NOT NULL UNIQUE,
                display_number TEXT NOT NULL,
                caller_name TEXT NOT NULL DEFAULT '不明',
                category TEXT NOT NULL DEFAULT '不明・その他',
                spam_level TEXT NOT NULL DEFAULT '判定不可',
                summary TEXT NOT NULL DEFAULT '',
                memo TEXT NOT NULL DEFAULT '',
                callback_needed INTEGER NOT NULL DEFAULT 0,
                call_count INTEGER NOT NULL DEFAULT 1,
                last_checked_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def normalize_phone(raw: str) -> tuple[str, str]:
    # 全角数字を半角へ変換し、数字のみ抽出
    trans = str.maketrans("０１２３４５６７８９＋－ー−‐ ", "0123456789+---- ")
    cleaned = raw.translate(trans)
    if cleaned.startswith("+81"):
        cleaned = "0" + cleaned[3:]
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) < 9 or len(digits) > 12:
        raise ValueError("9〜12桁の電話番号を入力してください。")

    # 簡易フォーマット整形
    if digits.startswith(("090", "080", "070", "050")) and len(digits) == 11:
        display = f"{digits[:3]}-{digits[3:7]}-{digits[7:]}"
    elif digits.startswith(("03", "06")) and len(digits) == 10:
        display = f"{digits[:2]}-{digits[2:6]}-{digits[6:]}"
    else:
        display = digits
    return digits, display


async def analyze_phone_with_gemini(digits: str, display: str, memo: str) -> dict:
    fallback = {
        "caller_name": "要Web確認",
        "category": "不明・その他",
        "spam_level": "判定不可",
        "summary": f"{display} の自動解析には GEMINI_API_KEY の設定が必要です。検索結果を確認してメモを残してください。",
    }
    if not GEMINI_API_KEY:
        return fallback

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = f"""
あなたは日本の電話番号調査アシスタントです。
電話番号「{display}」（数字のみ: {digits}）およびユーザーメモ「{memo or "なし"}」について、
市外局番・番号帯の特徴や一般的な傾向を踏まえ、記録用の初期情報をJSONのみで出力してください。
断定できない場合は推測である旨を summary に含めてください。

出力JSONキー:
- caller_name: 推定される発信元・番号帯の特徴（文字列）
- category: ["宅配・物流", "金融・行政", "営業・勧誘", "迷惑・詐欺注意", "不明・その他"] のいずれか
- spam_level: ["低", "中", "高", "判定不可"] のいずれか
- summary: 120文字以内の簡潔なメモ案
"""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        data = json.loads(response.text or "{}")
        return {
            "caller_name": str(data.get("caller_name") or "要Web確認"),
            "category": str(data.get("category") or "不明・その他"),
            "spam_level": str(data.get("spam_level") or "判定不可"),
            "summary": str(data.get("summary") or ""),
        }
    except Exception as e:
        return {
            "caller_name": "解析エラー",
            "category": "不明・その他",
            "spam_level": "判定不可",
            "summary": f"AI解析中にエラーが発生しました: {str(e)[:80]}",
        }


class LookupRequest(BaseModel):
    phone_number: str
    memo: str = ""
    callback_needed: bool = False


class UpdateRecordRequest(BaseModel):
    caller_name: Optional[str] = None
    category: Optional[str] = None
    spam_level: Optional[str] = None
    summary: Optional[str] = None
    memo: Optional[str] = None
    callback_needed: Optional[bool] = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/lookup")
async def lookup_and_save(payload: LookupRequest) -> dict:
    try:
        digits, display = normalize_phone(payload.phone_number)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    now_iso = datetime.now(timezone.utc).isoformat()
    ai_info = await analyze_phone_with_gemini(digits, display, payload.memo)

    with get_conn() as conn:
        existing = conn.execute(
            "SELECT * FROM call_records WHERE phone_number = ?", (digits,)
        ).fetchone()

        if existing:
            new_count = existing["call_count"] + 1
            new_memo = payload.memo.strip() if payload.memo.strip() else existing["memo"]
            new_callback = 1 if payload.callback_needed else existing["callback_needed"]
            conn.execute(
                """
                UPDATE call_records
                SET call_count = ?, memo = ?, callback_needed = ?, last_checked_at = ?
                WHERE id = ?
                """,
                (new_count, new_memo, new_callback, now_iso, existing["id"]),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM call_records WHERE id = ?", (existing["id"],)
            ).fetchone()
            return {"record": dict(row), "is_existing": True}

        conn.execute(
            """
            INSERT INTO call_records (
                phone_number, display_number, caller_name, category,
                spam_level, summary, memo, callback_needed, call_count, last_checked_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                digits,
                display,
                ai_info["caller_name"],
                ai_info["category"],
                ai_info["spam_level"],
                ai_info["summary"],
                payload.memo.strip(),
                1 if payload.callback_needed else 0,
                now_iso,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM call_records WHERE phone_number = ?", (digits,)
        ).fetchone()
        return {"record": dict(row), "is_existing": False}


@app.get("/api/calls")
def list_calls(
    q: str = Query(default=""),
    category: str = Query(default=""),
) -> dict:
    sql = "SELECT * FROM call_records WHERE 1=1"
    params: list = []

    if q.strip():
        like = f"%{q.strip()}%"
        sql += " AND (phone_number LIKE ? OR display_number LIKE ? OR caller_name LIKE ? OR memo LIKE ? OR summary LIKE ?)"
        params.extend([like, like, like, like, like])

    if category and category != "すべて":
        sql += " AND category = ?"
        params.append(category)

    sql += " ORDER BY last_checked_at DESC"

    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    return {"items": [dict(r) for r in rows]}


@app.patch("/api/calls/{record_id}")
def update_call(record_id: int, payload: UpdateRecordRequest) -> dict:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM call_records WHERE id = ?", (record_id,)
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="記録が見つかりません。")

        caller_name = payload.caller_name if payload.caller_name is not None else row["caller_name"]
        category = payload.category if payload.category is not None else row["category"]
        spam_level = payload.spam_level if payload.spam_level is not None else row["spam_level"]
        summary = payload.summary if payload.summary is not None else row["summary"]
        memo = payload.memo if payload.memo is not None else row["memo"]
        callback_needed = (
            1 if payload.callback_needed else 0
            if payload.callback_needed is not None
            else row["callback_needed"]
        )
        now_iso = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            UPDATE call_records
            SET caller_name = ?, category = ?, spam_level = ?, summary = ?,
                memo = ?, callback_needed = ?, last_checked_at = ?
            WHERE id = ?
            """,
            (caller_name, category, spam_level, summary, memo, callback_needed, now_iso, record_id),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM call_records WHERE id = ?", (record_id,)
        ).fetchone()
    return {"record": dict(updated)}


@app.delete("/api/calls/{record_id}")
def delete_call(record_id: int) -> dict:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM call_records WHERE id = ?", (record_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="記録が見つかりません。")
    return {"deleted": True, "id": record_id}