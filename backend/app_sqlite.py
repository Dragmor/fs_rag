"""
Хранилище приложения: SQLite + threading.RLock (WAL).
Один процесс uvicorn с параллельными запросами — ок.
Несколько реплик на разных машинах — нужна общая БД (не один файл SQLite).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DB_PATH = "./app_data.sqlite3"

_db_lock = threading.RLock()
_db_path = os.environ.get("APP_SQLITE_PATH", DEFAULT_DB_PATH)


def set_db_path(path: str) -> None:
    global _db_path
    _db_path = path


def _connect() -> sqlite3.Connection:
    ab = os.path.abspath(_db_path)
    dname = os.path.dirname(ab)
    if dname:
        os.makedirs(dname, exist_ok=True)
    conn = sqlite3.connect(_db_path, check_same_thread=False, timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    with _db_lock:
        c = _connect()
        try:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS app_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_app_logs_id ON app_logs(id DESC);
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    key_hash TEXT NOT NULL UNIQUE,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rag_db_names (
                    name TEXT PRIMARY KEY
                );
                CREATE TABLE IF NOT EXISTS api_key_rag_dbs (
                    key_id TEXT NOT NULL,
                    rag_db TEXT NOT NULL,
                    PRIMARY KEY (key_id, rag_db),
                    FOREIGN KEY (key_id) REFERENCES api_keys(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_api_key_rag_key ON api_key_rag_dbs(key_id);
                CREATE TABLE IF NOT EXISTS panel_users (
                    id TEXT PRIMARY KEY,
                    login TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    password_plain TEXT,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auto_refresh_sources (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL UNIQUE,
                    rag_db TEXT,
                    parent_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    interval_sec INTEGER NOT NULL DEFAULT 900,
                    last_checked REAL,
                    last_updated REAL,
                    last_error TEXT,
                    created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_auto_refresh_enabled ON auto_refresh_sources(enabled);
                CREATE TABLE IF NOT EXISTS chat_session_state (
                    session_id TEXT PRIMARY KEY,
                    frozen_until REAL,
                    moderation_strikes INTEGER NOT NULL DEFAULT 0,
                    last_violation_at REAL
                );
                CREATE TABLE IF NOT EXISTS chat_feedback (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    helpful INTEGER NOT NULL,
                    created REAL NOT NULL,
                    api_key_name TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_chat_feedback_session ON chat_feedback(session_id, created DESC);
                CREATE TABLE IF NOT EXISTS qa_pending_approval (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    rag_db TEXT,
                    source TEXT NOT NULL,
                    ticket_id TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created REAL NOT NULL,
                    created_by TEXT,
                    reviewed_at REAL,
                    reviewed_by TEXT,
                    job_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_qa_pending_status_created
                    ON qa_pending_approval(status, created DESC);
                """
            )
            cols = [r[1] for r in c.execute("PRAGMA table_info(panel_users)").fetchall()]
            if "password_plain" not in cols:
                c.execute("ALTER TABLE panel_users ADD COLUMN password_plain TEXT")
            c.commit()
        finally:
            c.close()


def kv_get(key: str) -> Optional[str]:
    with _db_lock:
        c = _connect()
        try:
            row = c.execute("SELECT v FROM kv WHERE k = ?", (key,)).fetchone()
            return row[0] if row else None
        finally:
            c.close()


def kv_set(key: str, value: str) -> None:
    with _db_lock:
        c = _connect()
        try:
            c.execute("INSERT OR REPLACE INTO kv(k, v) VALUES(?, ?)", (key, value))
            c.commit()
        finally:
            c.close()


def append_log_row(payload: Dict[str, Any]) -> None:
    with _db_lock:
        c = _connect()
        try:
            created = float(payload.get("time") or time.time())
            c.execute(
                "INSERT INTO app_logs(created, payload) VALUES(?, ?)",
                (created, json.dumps(payload, ensure_ascii=False)),
            )
            c.commit()
        finally:
            c.close()


def list_logs_paginated(
    page: int = 1,
    limit: int = 50,
    kind: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    limit = max(1, min(limit, 200))
    page = max(1, page)
    offset = (page - 1) * limit
    with _db_lock:
        c = _connect()
        try:
            if kind and kind.strip():
                k = kind.strip()
                total = c.execute(
                    "SELECT COUNT(*) FROM app_logs WHERE json_extract(payload, '$.kind') = ?",
                    (k,),
                ).fetchone()[0]
                rows = c.execute(
                    """
                    SELECT id, created, payload FROM app_logs
                    WHERE json_extract(payload, '$.kind') = ?
                    ORDER BY id DESC LIMIT ? OFFSET ?
                    """,
                    (k, limit, offset),
                ).fetchall()
            else:
                total = c.execute("SELECT COUNT(*) FROM app_logs").fetchone()[0]
                rows = c.execute(
                    "SELECT id, created, payload FROM app_logs ORDER BY id DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            items = []
            for r in rows:
                d = json.loads(r[2])
                d["_id"] = r[0]
                d["_created_sort"] = r[1]
                items.append(d)
            return items, int(total)
        finally:
            c.close()


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def api_key_find_by_hash(key_hash: str) -> Optional[Tuple[str, str]]:
    """(id, name) или None."""
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                "SELECT id, name FROM api_keys WHERE key_hash = ?", (key_hash,)
            ).fetchone()
            return (row[0], row[1]) if row else None
        finally:
            c.close()


def _normalize_rag_db_names_list(names: Optional[List[str]]) -> List[str]:
    out: List[str] = []
    if not names:
        return out
    for n in names:
        s = str(n).strip()
        if s:
            out.append(s)
    return sorted(set(out))


def validate_rag_db_names_registered(names: List[str]) -> List[str]:
    """Проверяет, что каждое имя есть в реестре rag_db_names."""
    clean = _normalize_rag_db_names_list(names)
    if not clean:
        return []
    registered = set(rag_db_list())
    for n in clean:
        if n not in registered:
            raise ValueError(
                f"База «{n}» не в реестре. Сначала добавьте имя в RAG → управление базами."
            )
    return clean


def api_key_create(
    name: str, rag_databases: Optional[List[str]] = None
) -> Tuple[str, str]:
    name = (name or "").strip()
    if not name or len(name) > 128:
        raise ValueError("Имя ключа: 1–128 символов")
    rags = validate_rag_db_names_registered(
        rag_databases if rag_databases is not None else []
    )
    kid = str(uuid.uuid4())
    raw = secrets.token_urlsafe(32)
    kh = hash_api_key(raw)
    now = time.time()
    with _db_lock:
        c = _connect()
        try:
            c.execute(
                "INSERT INTO api_keys(id, name, key_hash, created) VALUES(?,?,?,?)",
                (kid, name, kh, now),
            )
            for n in rags:
                c.execute(
                    "INSERT INTO api_key_rag_dbs(key_id, rag_db) VALUES(?,?)",
                    (kid, n),
                )
            c.commit()
        except sqlite3.IntegrityError as e:
            raise ValueError("Имя ключа уже занято") from e
        finally:
            c.close()
    return kid, raw


def api_key_list_meta() -> List[Dict[str, Any]]:
    with _db_lock:
        c = _connect()
        try:
            rows = c.execute(
                "SELECT id, name, created FROM api_keys ORDER BY created DESC"
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                rags = c.execute(
                    "SELECT rag_db FROM api_key_rag_dbs WHERE key_id = ? ORDER BY rag_db",
                    (r[0],),
                ).fetchall()
                out.append(
                    {
                        "id": r[0],
                        "name": r[1],
                        "created_at": r[2],
                        "rag_databases": [x[0] for x in rags],
                    }
                )
            return out
        finally:
            c.close()


def api_key_delete(key_id: str) -> bool:
    with _db_lock:
        c = _connect()
        try:
            c.execute("DELETE FROM api_key_rag_dbs WHERE key_id = ?", (key_id,))
            cur = c.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            c.commit()
            return cur.rowcount > 0
        finally:
            c.close()


def api_key_get_rag_databases(key_id: str) -> List[str]:
    with _db_lock:
        c = _connect()
        try:
            rows = c.execute(
                "SELECT rag_db FROM api_key_rag_dbs WHERE key_id = ? ORDER BY rag_db",
                (key_id,),
            ).fetchall()
            return [r[0] for r in rows]
        finally:
            c.close()


def api_key_set_rag_databases(key_id: str, names: List[str]) -> bool:
    rags = validate_rag_db_names_registered(names)
    with _db_lock:
        c = _connect()
        try:
            row = c.execute("SELECT 1 FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            if not row:
                return False
            c.execute("DELETE FROM api_key_rag_dbs WHERE key_id = ?", (key_id,))
            for n in rags:
                c.execute(
                    "INSERT INTO api_key_rag_dbs(key_id, rag_db) VALUES(?,?)",
                    (key_id, n),
                )
            c.commit()
            return True
        finally:
            c.close()


def rag_db_list() -> List[str]:
    with _db_lock:
        c = _connect()
        try:
            rows = c.execute("SELECT name FROM rag_db_names ORDER BY name").fetchall()
            return [r[0] for r in rows]
        finally:
            c.close()


def rag_db_replace_all(names: List[str]) -> None:
    clean = sorted({str(x).strip() for x in names if str(x).strip()})
    with _db_lock:
        c = _connect()
        try:
            c.execute("DELETE FROM rag_db_names")
            for n in clean:
                c.execute("INSERT INTO rag_db_names(name) VALUES(?)", (n,))
            c.commit()
        finally:
            c.close()


def get_rag_queue_json() -> str:
    raw = kv_get("rag_queue")
    if raw:
        return raw
    return json.dumps({"jobs": []}, ensure_ascii=False)


def set_rag_queue_json(s: str) -> None:
    kv_set("rag_queue", s)


_PANEL_PW_ITER = 310_000


def _panel_pw_hash(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        _PANEL_PW_ITER,
    )
    return f"p310${salt}${dk.hex()}"


def _panel_pw_verify(password: str, stored: str) -> bool:
    try:
        parts = stored.split("$")
        if len(parts) != 3 or parts[0] != "p310":
            return False
        _, salt, hx = parts
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt),
            _PANEL_PW_ITER,
        )
        return secrets.compare_digest(dk.hex(), hx)
    except Exception:
        return False


def panel_user_create(login: str, password: str) -> str:
    login = (login or "").strip()
    if not login or len(login) > 64:
        raise ValueError("Логин: 1–64 символа")
    if len(password) < 6:
        raise ValueError("Пароль минимум 6 символов")
    uid = str(uuid.uuid4())
    ph = _panel_pw_hash(password)
    now = time.time()
    with _db_lock:
        c = _connect()
        try:
            c.execute(
                "INSERT INTO panel_users(id, login, password_hash, password_plain, created) VALUES(?,?,?,?,?)",
                (uid, login, ph, password, now),
            )
            c.commit()
        except sqlite3.IntegrityError as e:
            raise ValueError("Такой логин уже есть") from e
        finally:
            c.close()
    return uid


def panel_user_delete(login: str) -> bool:
    with _db_lock:
        c = _connect()
        try:
            cur = c.execute("DELETE FROM panel_users WHERE login = ?", (login,))
            c.commit()
            return cur.rowcount > 0
        finally:
            c.close()


def panel_user_list() -> List[Dict[str, Any]]:
    with _db_lock:
        c = _connect()
        try:
            rows = c.execute(
                "SELECT id, login, password_plain, created FROM panel_users ORDER BY login"
            ).fetchall()
            return [
                {
                    "id": r[0],
                    "login": r[1],
                    "password": r[2] or "",
                    "created_at": r[3],
                }
                for r in rows
            ]
        finally:
            c.close()


def auto_refresh_upsert(
    url: str,
    rag_db: Optional[str],
    parent_id: str,
    source_type: str,
    content_hash: str,
    interval_sec: int = 900,
    enabled: bool = True,
) -> str:
    sid = str(uuid.uuid4())
    now = time.time()
    interval = max(60, int(interval_sec or 900))
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                "SELECT id FROM auto_refresh_sources WHERE url = ?",
                (url,),
            ).fetchone()
            if row:
                sid = row[0]
                c.execute(
                    """
                    UPDATE auto_refresh_sources
                    SET rag_db = ?, parent_id = ?, source_type = ?, content_hash = ?, interval_sec = ?, enabled = ?, last_error = NULL
                    WHERE id = ?
                    """,
                    (rag_db, parent_id, source_type, content_hash, interval, 1 if enabled else 0, sid),
                )
            else:
                c.execute(
                    """
                    INSERT INTO auto_refresh_sources(
                        id, url, rag_db, parent_id, source_type, content_hash, enabled, interval_sec, created
                    ) VALUES(?,?,?,?,?,?,?,?,?)
                    """,
                    (sid, url, rag_db, parent_id, source_type, content_hash, 1 if enabled else 0, interval, now),
                )
            c.commit()
            return sid
        finally:
            c.close()


def auto_refresh_list() -> List[Dict[str, Any]]:
    with _db_lock:
        c = _connect()
        try:
            rows = c.execute(
                """
                SELECT id, url, rag_db, parent_id, source_type, content_hash, enabled, interval_sec,
                       last_checked, last_updated, last_error, created
                FROM auto_refresh_sources
                ORDER BY created DESC
                """
            ).fetchall()
            return [
                {
                    "id": r[0],
                    "url": r[1],
                    "rag_db": r[2],
                    "parent_id": r[3],
                    "source_type": r[4],
                    "content_hash": r[5],
                    "enabled": bool(r[6]),
                    "interval_sec": int(r[7] or 900),
                    "last_checked": r[8],
                    "last_updated": r[9],
                    "last_error": r[10] or "",
                    "created_at": r[11],
                }
                for r in rows
            ]
        finally:
            c.close()


def auto_refresh_update(source_id: str, enabled: Optional[bool] = None, interval_sec: Optional[int] = None) -> bool:
    parts: List[str] = []
    vals: List[Any] = []
    if enabled is not None:
        parts.append("enabled = ?")
        vals.append(1 if enabled else 0)
    if interval_sec is not None:
        parts.append("interval_sec = ?")
        vals.append(max(60, int(interval_sec)))
    if not parts:
        return False
    vals.append(source_id)
    with _db_lock:
        c = _connect()
        try:
            cur = c.execute(
                f"UPDATE auto_refresh_sources SET {', '.join(parts)} WHERE id = ?",
                tuple(vals),
            )
            c.commit()
            return cur.rowcount > 0
        finally:
            c.close()


def auto_refresh_delete(source_id: str) -> bool:
    with _db_lock:
        c = _connect()
        try:
            cur = c.execute("DELETE FROM auto_refresh_sources WHERE id = ?", (source_id,))
            c.commit()
            return cur.rowcount > 0
        finally:
            c.close()


def auto_refresh_delete_by_parent(parent_id: str) -> None:
    with _db_lock:
        c = _connect()
        try:
            c.execute("DELETE FROM auto_refresh_sources WHERE parent_id = ?", (parent_id,))
            c.commit()
        finally:
            c.close()


def auto_refresh_due(now_ts: Optional[float] = None, limit: int = 3) -> List[Dict[str, Any]]:
    now_ts = float(now_ts or time.time())
    lim = max(1, min(int(limit), 50))
    with _db_lock:
        c = _connect()
        try:
            rows = c.execute(
                """
                SELECT id, url, rag_db, parent_id, source_type, content_hash, enabled, interval_sec,
                       last_checked, last_updated, last_error, created
                FROM auto_refresh_sources
                WHERE enabled = 1
                  AND (last_checked IS NULL OR (last_checked + interval_sec) <= ?)
                ORDER BY COALESCE(last_checked, 0) ASC
                LIMIT ?
                """,
                (now_ts, lim),
            ).fetchall()
            return [
                {
                    "id": r[0],
                    "url": r[1],
                    "rag_db": r[2],
                    "parent_id": r[3],
                    "source_type": r[4],
                    "content_hash": r[5],
                    "enabled": bool(r[6]),
                    "interval_sec": int(r[7] or 900),
                    "last_checked": r[8],
                    "last_updated": r[9],
                    "last_error": r[10] or "",
                    "created_at": r[11],
                }
                for r in rows
            ]
        finally:
            c.close()


def auto_refresh_mark_checked(
    source_id: str,
    content_hash: Optional[str] = None,
    updated: bool = False,
    error: Optional[str] = None,
) -> None:
    now = time.time()
    with _db_lock:
        c = _connect()
        try:
            c.execute(
                """
                UPDATE auto_refresh_sources
                SET last_checked = ?,
                    last_updated = CASE WHEN ? THEN ? ELSE last_updated END,
                    content_hash = COALESCE(?, content_hash),
                    last_error = ?
                WHERE id = ?
                """,
                (now, 1 if updated else 0, now, content_hash, (error or None), source_id),
            )
            c.commit()
        finally:
            c.close()


def chat_session_state_get(session_id: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                """
                SELECT session_id, frozen_until, moderation_strikes, last_violation_at
                FROM chat_session_state WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "session_id": row[0],
                "frozen_until": row[1],
                "moderation_strikes": int(row[2] or 0),
                "last_violation_at": row[3],
            }
        finally:
            c.close()


def chat_session_state_upsert_freeze(
    session_id: str,
    frozen_until: float,
    increment_strikes: bool = True,
) -> None:
    now = time.time()
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                "SELECT moderation_strikes FROM chat_session_state WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            strikes = int(row[0]) + 1 if row and increment_strikes else (int(row[0]) if row else 1)
            c.execute(
                """
                INSERT INTO chat_session_state(session_id, frozen_until, moderation_strikes, last_violation_at)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    frozen_until = excluded.frozen_until,
                    moderation_strikes = excluded.moderation_strikes,
                    last_violation_at = excluded.last_violation_at
                """,
                (session_id, frozen_until, strikes, now),
            )
            c.commit()
        finally:
            c.close()


def chat_feedback_add(session_id: str, helpful: bool, api_key_name: Optional[str] = None) -> str:
    fid = str(uuid.uuid4())
    now = time.time()
    with _db_lock:
        c = _connect()
        try:
            c.execute(
                """
                INSERT INTO chat_feedback(id, session_id, helpful, created, api_key_name)
                VALUES(?, ?, ?, ?, ?)
                """,
                (fid, session_id, 1 if helpful else 0, now, api_key_name),
            )
            c.commit()
            return fid
        finally:
            c.close()


def chat_feedback_get_latest(session_id: str) -> Optional[bool]:
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                """
                SELECT helpful FROM chat_feedback
                WHERE session_id = ?
                ORDER BY created DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return bool(row[0])
        finally:
            c.close()


def session_memory_exists(session_id: str, memory_dir: str) -> bool:
    path = os.path.join(memory_dir, f"{session_id}.json")
    return os.path.isfile(path)


def panel_user_verify_password(login: str, password: str) -> bool:
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                "SELECT password_hash FROM panel_users WHERE login = ?",
                (login,),
            ).fetchone()
            if not row:
                return False
            return _panel_pw_verify(password, row[0])
        finally:
            c.close()


def _qa_pending_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    try:
        meta = json.loads(row["metadata_json"] or "{}")
    except Exception:
        meta = {}
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "metadata": meta,
        "rag_db": row["rag_db"],
        "source": row["source"],
        "ticket_id": row["ticket_id"],
        "status": row["status"],
        "created_at": row["created"],
        "created_by": row["created_by"],
        "reviewed_at": row["reviewed_at"],
        "reviewed_by": row["reviewed_by"],
        "job_id": row["job_id"],
    }


def qa_pending_add(
    question: str,
    answer: str,
    metadata: Optional[Dict[str, Any]] = None,
    rag_db: Optional[str] = None,
    source: str = "api",
    ticket_id: Optional[str] = None,
    created_by: Optional[str] = None,
) -> str:
    pid = str(uuid.uuid4())
    now = time.time()
    meta_json = json.dumps(metadata or {}, ensure_ascii=False)
    with _db_lock:
        c = _connect()
        try:
            c.execute(
                """
                INSERT INTO qa_pending_approval(
                    id, question, answer, metadata_json, rag_db, source, ticket_id,
                    status, created, created_by
                ) VALUES(?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    pid,
                    question,
                    answer,
                    meta_json,
                    rag_db,
                    source,
                    ticket_id,
                    now,
                    created_by,
                ),
            )
            c.commit()
            return pid
        finally:
            c.close()


def qa_pending_count(status: str = "pending") -> int:
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                "SELECT COUNT(*) FROM qa_pending_approval WHERE status = ?",
                (status,),
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            c.close()


def qa_pending_list(
    status: str = "pending",
    page: int = 1,
    limit: int = 20,
) -> Tuple[List[Dict[str, Any]], int]:
    limit = max(1, min(limit, 100))
    page = max(1, page)
    offset = (page - 1) * limit
    with _db_lock:
        c = _connect()
        try:
            total = c.execute(
                "SELECT COUNT(*) FROM qa_pending_approval WHERE status = ?",
                (status,),
            ).fetchone()[0]
            rows = c.execute(
                """
                SELECT * FROM qa_pending_approval
                WHERE status = ?
                ORDER BY created DESC
                LIMIT ? OFFSET ?
                """,
                (status, limit, offset),
            ).fetchall()
            return [_qa_pending_row_to_dict(r) for r in rows], int(total)
        finally:
            c.close()


def qa_pending_get(pending_id: str) -> Optional[Dict[str, Any]]:
    with _db_lock:
        c = _connect()
        try:
            row = c.execute(
                "SELECT * FROM qa_pending_approval WHERE id = ?",
                (pending_id,),
            ).fetchone()
            return _qa_pending_row_to_dict(row) if row else None
        finally:
            c.close()


def qa_pending_set_status(
    pending_id: str,
    status: str,
    reviewed_by: Optional[str] = None,
    job_id: Optional[str] = None,
    question: Optional[str] = None,
    answer: Optional[str] = None,
) -> bool:
    now = time.time()
    with _db_lock:
        c = _connect()
        try:
            if question is not None and answer is not None:
                cur = c.execute(
                    """
                    UPDATE qa_pending_approval
                    SET status = ?, reviewed_at = ?, reviewed_by = ?, job_id = ?,
                        question = ?, answer = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (status, now, reviewed_by, job_id, question, answer, pending_id),
                )
            else:
                cur = c.execute(
                    """
                    UPDATE qa_pending_approval
                    SET status = ?, reviewed_at = ?, reviewed_by = ?, job_id = ?
                    WHERE id = ? AND status = 'pending'
                    """,
                    (status, now, reviewed_by, job_id, pending_id),
                )
            c.commit()
            return cur.rowcount > 0
        finally:
            c.close()


def migrate_from_legacy_files(
    config_file: str,
    prompt_file: str,
    log_file: str,
    queue_file: str,
    rag_db_file: str,
) -> None:
    if kv_get("_migration_v1"):
        return
    with _db_lock:
        if kv_get("_migration_v1"):
            return
        if not kv_get("config_json") and os.path.isfile(config_file):
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    kv_set("config_json", f.read())
            except Exception:
                pass
        if not kv_get("prompt_text") and os.path.isfile(prompt_file):
            try:
                with open(prompt_file, "r", encoding="utf-8") as f:
                    kv_set("prompt_text", f.read())
            except Exception:
                pass
        if os.path.isfile(log_file):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    arr = json.load(f)
                if isinstance(arr, list):
                    c = _connect()
                    try:
                        for row in arr:
                            if isinstance(row, dict):
                                created = float(row.get("time") or time.time())
                                c.execute(
                                    "INSERT INTO app_logs(created, payload) VALUES(?, ?)",
                                    (created, json.dumps(row, ensure_ascii=False)),
                                )
                        c.commit()
                    finally:
                        c.close()
            except Exception:
                pass
        if not kv_get("rag_queue") and os.path.isfile(queue_file):
            try:
                with open(queue_file, "r", encoding="utf-8") as f:
                    kv_set("rag_queue", f.read())
            except Exception:
                pass
        c0 = _connect()
        try:
            cnt = c0.execute("SELECT COUNT(*) FROM rag_db_names").fetchone()[0]
        finally:
            c0.close()
        if cnt == 0 and os.path.isfile(rag_db_file):
            try:
                with open(rag_db_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                names = data.get("databases", [])
                if isinstance(names, list):
                    rag_db_replace_all([str(x).strip() for x in names if str(x).strip()])
            except Exception:
                pass
        kv_set("_migration_v1", "1")
