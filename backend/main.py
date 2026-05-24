# 🚀 PRODUCTION-READY RAG CHATBOT API
# FastAPI + LangChain + DeepSeek + Qdrant
# Includes:
# - Conversational RAG (history-aware)
# - Mongo pagination + sync endpoints
# - Advanced filtering
# - Reranking
# - Auth (API Key)
# - Prompt override
# - Logs
# - Config management

# 🚀 FULL PRODUCTION RAG API (ALL ROUTES RESTORED + FIXED)

import os
import re
import json
import uuid
import time
import inspect
import asyncio
import threading
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
from io import BytesIO
import hashlib
import hmac
from functools import wraps
from contextvars import ContextVar

import app_sqlite

import gspread
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from PyPDF2 import PdfReader
from docx import Document

from fastapi import Request
from fastapi import UploadFile, File, Form
from fastapi import FastAPI, HTTPException, Depends, Header, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse

from fastapi.templating import Jinja2Templates

from pydantic import BaseModel, Field

import jwt as pyjwt

from pymongo import MongoClient

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_qdrant import QdrantVectorStore
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from starlette.concurrency import run_in_threadpool

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, Filter, FieldCondition, MatchValue, MatchText

# ================= CONFIG =================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
ADMIN_LOGIN = (os.getenv("ADMIN_LOGIN") or "").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD") or ""
_JWT_DEV_FALLBACK = "rag-panel-dev-jwt-insecure-change-me"
JWT_SECRET = (os.getenv("JWT_SECRET") or "").strip() or _JWT_DEV_FALLBACK
JWT_ALG = "HS256"
JWT_EXPIRE_DAYS = int(os.getenv("JWT_EXPIRE_DAYS", "7"))
if JWT_SECRET == _JWT_DEV_FALLBACK:
    print(
        "[RAG] ВНИМАНИЕ: задайте переменную окружения JWT_SECRET (сейчас используется небезопасное значение по умолчанию)."
    )

MONGO_URI = os.getenv("MONGO_URI", "")
MONGO_DB = "firestorm_app"
MONGO_COLLECTION = "lk_tasks"

MEMORY_DIR = "./memory"
MODERATION_FREEZE_SEC = int(os.getenv("MODERATION_FREEZE_SEC", "60"))
MODERATION_REPLY_ONCE = os.getenv("MODERATION_REPLY_ONCE", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MODERATION_INSULT_REPLY = (
    "Я не могу отвечать на оскорбления. Пожалуйста, задайте вопрос по делу."
)
LOG_FILE = "./logs.json"
PROMPT_FILE = "./prompt.txt"
RAG_QUEUE_FILE = "./rag_queue.json"
QUEUE_UPLOAD_DIR = "./queue_uploads"
RAG_DATABASES_FILE = "./rag_databases.json"
# Поле metadata.rag_db в Qdrant — разделение наборов (сотрудники / клиенты и т.д.)

QDRANT_PATH = "./qdrant_data"
COLLECTION_NAME = "rag"

GOOGLE_CREDENTIALS_FILE = "./creds/google_service.json"

frontend_dir = (Path(__file__).parent / "../frontend").resolve()
templates = Jinja2Templates(directory=str(frontend_dir))

os.makedirs(MEMORY_DIR, exist_ok=True)

# ================= GOOGLE API CLIENTS =================

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/documents.readonly",
    "https://www.googleapis.com/auth/drive.readonly"
]

try:
    if os.path.isfile(GOOGLE_CREDENTIALS_FILE):
        with open(GOOGLE_CREDENTIALS_FILE, "r", encoding="utf-8") as f:
            creds_json = json.load(f)
        service_email = creds_json["client_email"]
        creds = Credentials.from_service_account_file(
            GOOGLE_CREDENTIALS_FILE, scopes=SCOPES
        )
        gspread_client = gspread.authorize(creds)
        docs_service = build("docs", "v1", credentials=creds)
        sheets_service = build("sheets", "v4", credentials=creds)
        print(f"✅ Google API clients initialized, account={service_email}")
    else:
        gspread_client = None
        docs_service = None
        sheets_service = None
        service_email = None
        print(f"⚠️ Нет файла {GOOGLE_CREDENTIALS_FILE} — Google API отключены")
except Exception as e:
    print(f"⚠️ Не удалось инициализировать Google API: {e}")
    gspread_client = None
    docs_service = None
    sheets_service = None
    service_email = None

# ================= CONFIG STORAGE =================
CONFIG_FILE = "./config.json"

class RAGConfig(BaseModel):
    # === LLM ===
    temperature: float = 0.3
    top_p: float = 0.95
    max_tokens: int = 2048
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    
    # === RETRIEVAL ===
    retrieval_k: int = 40          # сколько документов брать изначально
    retrieval_score_threshold: float = 0.5  # порог косинусной схожести
    rerank_top_n: int = 6          # сколько оставить после reranking
    rerank_score_threshold: float = 0.1    # порог после rerank
    
    # === CHUNKING ===
    chunk_size: int = 500
    chunk_overlap: int = 100
    # CHUNKS OVERLAP
    neighbor_chunks: int = 1
    
    # === MEMORY ===
    max_history_messages: int = 8
    
    # === SYSTEM ===
    enable_reranking: bool = True
    enable_filtering: bool = True

def load_config() -> RAGConfig:
    raw = app_sqlite.kv_get("config_json")
    if raw:
        try:
            return RAGConfig(**json.loads(raw))
        except Exception:
            return RAGConfig()
    if os.path.exists(CONFIG_FILE):
        try:
            data = json.load(open(CONFIG_FILE, "r", encoding="utf-8"))
            return RAGConfig(**data)
        except Exception:
            pass
    return RAGConfig()


def save_config(cfg: RAGConfig):
    app_sqlite.kv_set(
        "config_json",
        json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False),
    )


api_key_label_ctx: ContextVar[Optional[str]] = ContextVar(
    "api_key_label", default=None
)

# None — мастер-ключ, без ограничения по базам; иначе список разрешённых имён (пустой = все базы для API).
api_key_allowed_rags_ctx: ContextVar[Optional[List[str]]] = ContextVar(
    "api_key_allowed_rags", default=None
)
api_key_id_ctx: ContextVar[Optional[str]] = ContextVar("api_key_id", default=None)
# Запрос из веб-панели (заголовок X-RAG-Panel): приоритет у rag_db из UI, без ограничений по привязке ключа.
rag_panel_request_ctx: ContextVar[bool] = ContextVar("rag_panel_request", default=False)


def _truthy_panel_header(v: Optional[str]) -> bool:
    if v is None or not str(v).strip():
        return False
    return str(v).strip().lower() in ("1", "true", "yes", "on")


LOG_COLORS = {
    "ok": "\033[92m",
    "error": "\033[91m",
    "warn": "\033[93m",
    "debug": "\033[94m",
    "info": "\033[96m",
}
LOG_RESET = "\033[0m"


def _detect_caller_path() -> str:
    for frame_info in inspect.stack()[2:]:
        fn = frame_info.function
        if fn in {
            "_detect_caller_path",
            "_console_log",
            "app_log",
            "sync_wrapper",
            "async_wrapper",
        }:
            continue
        mod = inspect.getmodule(frame_info.frame)
        mod_name = (mod.__name__ if mod else "__main__").replace("__main__", "main")
        return f"{mod_name}.{fn}"
    return "main.unknown"


def _console_log(level: str, message: str, caller: Optional[str] = None):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lvl = (level or "info").lower()
    color = LOG_COLORS.get(lvl, LOG_COLORS["info"])
    src = caller or _detect_caller_path()
    print(f"{color}[{ts}] [{lvl.upper():5}] [{src}] {message}{LOG_RESET}")


def log_event(data: dict):
    row = dict(data)
    if "ts_iso" not in row:
        row["ts_iso"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if "time" not in row and "ts" not in row:
        row["time"] = time.time()
    if "kind" not in row and "q" in row:
        row["kind"] = "chat"
    existing = row.get("api_key_name")
    if existing is not None and str(existing).strip():
        row["api_key_name"] = str(existing).strip()
    else:
        lab = api_key_label_ctx.get()
        row["api_key_name"] = (
            str(lab).strip() if lab and str(lab).strip() else "система"
        )
    app_sqlite.append_log_row(row)


def app_log(kind: str, event: str, **kwargs):
    payload_preview = ", ".join(
        [f"{k}={repr(v)[:120]}" for k, v in kwargs.items()]
    )
    msg = f"{kind}.{event}" + (f" | {payload_preview}" if payload_preview else "")
    level = "info"
    if "error" in kind or "fail" in event:
        level = "error"
    elif "warn" in kind or "warn" in event:
        level = "warn"
    elif kind in {"debug", "trace"}:
        level = "debug"
    _console_log(level, msg)
    log_event({"kind": kind, "event": event, **kwargs})


def timed_function(label: Optional[str] = None):
    def deco(fn):
        name = label or fn.__name__
        if asyncio.iscoroutinefunction(fn):
            @wraps(fn)
            async def async_wrapper(*args, **kwargs):
                started = time.perf_counter()
                _console_log("debug", f"start {name}", caller=f"{fn.__module__}.{fn.__name__}")
                try:
                    result = await fn(*args, **kwargs)
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    _console_log("ok", f"done {name} in {elapsed_ms:.1f} ms", caller=f"{fn.__module__}.{fn.__name__}")
                    return result
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    _console_log("error", f"fail {name} in {elapsed_ms:.1f} ms: {exc}", caller=f"{fn.__module__}.{fn.__name__}")
                    raise

            return async_wrapper

        @wraps(fn)
        def sync_wrapper(*args, **kwargs):
            started = time.perf_counter()
            _console_log("debug", f"start {name}", caller=f"{fn.__module__}.{fn.__name__}")
            try:
                result = fn(*args, **kwargs)
                elapsed_ms = (time.perf_counter() - started) * 1000
                _console_log("ok", f"done {name} in {elapsed_ms:.1f} ms", caller=f"{fn.__module__}.{fn.__name__}")
                return result
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000
                _console_log("error", f"fail {name} in {elapsed_ms:.1f} ms: {exc}", caller=f"{fn.__module__}.{fn.__name__}")
                raise

        return sync_wrapper

    return deco


app_sqlite.init_db()
app_sqlite.migrate_from_legacy_files(
    CONFIG_FILE,
    PROMPT_FILE,
    LOG_FILE,
    RAG_QUEUE_FILE,
    RAG_DATABASES_FILE,
)

app_config = load_config()


# Mongo optional
mongo = None
collection = None

def get_mongo():
    global mongo, collection
    if not MONGO_URI:
        raise HTTPException(400, "Mongo disabled")
    if mongo is None:
        mongo = MongoClient(MONGO_URI)
        collection = mongo[MONGO_DB][MONGO_COLLECTION]
    return collection

# Qdrant
qdrant_client = QdrantClient(path=QDRANT_PATH)

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large-instruct",
    encode_kwargs={
        "normalize_embeddings": True
    }
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=app_config.chunk_size,
    chunk_overlap=app_config.chunk_overlap
)

reranker_model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-large")
compressor = CrossEncoderReranker(
    model=reranker_model, 
    top_n=app_config.rerank_top_n
)

llm = ChatOpenAI(
    openai_api_key=DEEPSEEK_API_KEY,
    openai_api_base=DEEPSEEK_BASE_URL,
    model="deepseek-chat",
    temperature=app_config.temperature,
    max_tokens=app_config.max_tokens,
    top_p=app_config.top_p,
    frequency_penalty=app_config.frequency_penalty,
    presence_penalty=app_config.presence_penalty
)

# create collection
collections = qdrant_client.get_collections().collections
if not any(c.name == COLLECTION_NAME for c in collections):
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

vectorstore = QdrantVectorStore(
    client=qdrant_client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)

# ================= APP + CORS (после vectorstore — для фоновой очереди RAG) =================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= RAG PERSISTENT QUEUE =================
rag_queue_lock = threading.Lock()


def _queue_load() -> Dict[str, Any]:
    try:
        return json.loads(app_sqlite.get_rag_queue_json())
    except Exception:
        return {"jobs": []}


def _queue_save(data: Dict[str, Any]) -> None:
    app_sqlite.set_rag_queue_json(json.dumps(data, ensure_ascii=False))


def _queue_payload_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not payload:
        return {}
    if "url" in payload:
        u = str(payload.get("url") or "")
        return {"url_preview": u[:160], "url_len": len(u)}
    if "path" in payload:
        return {"filename": payload.get("filename"), "stored": True}
    if "text" in payload:
        t = str(payload.get("text") or "")
        return {"text_chars": len(t)}
    return {k: type(v).__name__ for k, v in list(payload.items())[:12]}


def recover_stale_processing_jobs() -> None:
    with rag_queue_lock:
        data = _queue_load()
        changed = False
        for j in data.get("jobs", []):
            if j.get("status") == "processing":
                j["status"] = "pending"
                j["started_at"] = None
                j["progress"] = "восстановлено после перезапуска"
                changed = True
        if changed:
            _queue_save(data)


def enqueue_rag_job(job_type: str, payload: Dict[str, Any], job_id: Optional[str] = None) -> str:
    job_id = job_id or str(uuid.uuid4())
    job = {
        "id": job_id,
        "type": job_type,
        "status": "pending",
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "progress": None,
        "payload": payload,
        "result": None,
        "error": None,
        "enqueued_api_key_name": api_key_label_ctx.get(),
    }
    with rag_queue_lock:
        data = _queue_load()
        data.setdefault("jobs", []).append(job)
        _queue_save(data)
    app_log(
        "queue",
        "enqueued",
        job_id=job_id,
        job_type=job_type,
        payload_summary=_queue_payload_summary(payload),
    )
    return job_id


def update_rag_job(job_id: str, **fields) -> None:
    with rag_queue_lock:
        data = _queue_load()
        for j in data.get("jobs", []):
            if j.get("id") == job_id:
                for k, v in fields.items():
                    j[k] = v
                break
        _queue_save(data)


def claim_next_pending_job() -> Optional[Dict[str, Any]]:
    with rag_queue_lock:
        data = _queue_load()
        for j in data.get("jobs", []):
            if j.get("status") == "pending":
                j["status"] = "processing"
                j["started_at"] = time.time()
                j["progress"] = "обработка"
                _queue_save(data)
                return dict(j)
        return None


def get_rag_jobs_list() -> List[Dict[str, Any]]:
    data = _queue_load()
    jobs = list(data.get("jobs", []))
    jobs.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
    return jobs


def cancel_rag_job(job_id: str) -> bool:
    with rag_queue_lock:
        data = _queue_load()
        for j in data.get("jobs", []):
            if j.get("id") == job_id and j.get("status") == "pending":
                j["status"] = "cancelled"
                j["finished_at"] = time.time()
                j["error"] = "отменено пользователем"
                _queue_save(data)
                app_log("queue", "cancelled", job_id=job_id)
                return True
        return False


def _requires_qa_panel_approval(request: Request) -> bool:
    """Интеграции (API-ключ без X-RAG-Panel) — на модерацию; панель — сразу в очередь."""
    return not _is_rag_panel_request(request)


def _parse_qa_text(text: str) -> Tuple[str, str]:
    t = (text or "").strip()
    if re.match(r"^Q:\s*", t, re.I):
        parts = re.split(r"\nA:\s*", t, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            q = re.sub(r"^Q:\s*", "", parts[0], flags=re.I).strip()
            return q, parts[1].strip()
    return t, ""


def _queue_qa_pending_or_direct(
    request: Request,
    question: str,
    answer: str,
    metadata: Dict[str, Any],
    rag_db: Optional[str],
    source: str,
    ticket_id: Optional[str] = None,
) -> Dict[str, Any]:
    if _requires_qa_panel_approval(request):
        lab = api_key_label_ctx.get()
        pid = app_sqlite.qa_pending_add(
            question=question,
            answer=answer,
            metadata=metadata,
            rag_db=rag_db,
            source=source,
            ticket_id=ticket_id,
            created_by=str(lab).strip() if lab else None,
        )
        app_log("qa_pending", "created", pending_id=pid, source=source, ticket_id=ticket_id)
        return {
            "status": "pending_review",
            "pending_id": pid,
            "message": "Пара Q/A ожидает подтверждения в панели (вкладка «На проверке»)",
        }
    text = f"Q: {question}\nA: {answer}"
    job_id = enqueue_rag_job(
        "rag_add_qa",
        {"text": text, "metadata": metadata, "rag_db": rag_db},
    )
    return {
        "status": "queued",
        "job_id": job_id,
        "message": "Пара Q/A поставлена в очередь на индексацию в RAG",
    }


def _require_panel_for_qa_moderation(request: Request) -> None:
    if not _is_rag_panel_request(request):
        raise HTTPException(
            403,
            "Модерация Q/A доступна только из веб-панели (JWT + X-RAG-Panel)",
        )


def retry_rag_job(job_id: str) -> bool:
    with rag_queue_lock:
        data = _queue_load()
        for j in data.get("jobs", []):
            if j.get("id") == job_id and j.get("status") == "failed":
                j["status"] = "pending"
                j["error"] = None
                j["result"] = None
                j["started_at"] = None
                j["finished_at"] = None
                j["progress"] = "повтор в очереди"
                _queue_save(data)
                app_log("queue", "retry", job_id=job_id)
                return True
        return False


def _read_uploaded_file_text(path: str, filename: str) -> str:
    fn = (filename or "").lower()
    if fn.endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    if fn.endswith(".pdf"):
        with open(path, "rb") as f:
            reader = PdfReader(f)
            content = ""
            for page in reader.pages:
                content += page.extract_text() or ""
            return content
    if fn.endswith(".docx"):
        with open(path, "rb") as f:
            doc = Document(f)
            return "\n".join([p.text for p in doc.paragraphs])
    raise ValueError(f"Неподдерживаемый тип файла: {filename}")


def _read_xlsx_qa_pairs(path: str) -> List[Tuple[str, str]]:
    """Первый лист: колонки A и B как в Google Sheets (строка 1 — заголовок, пропускается)."""
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise RuntimeError("Для .xlsx установите: pip install openpyxl") from e
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = list(ws.iter_rows(min_col=1, max_col=2, values_only=True))
    finally:
        wb.close()
    qa_pairs: List[Tuple[str, str]] = []
    for row in rows[1:]:
        if not row:
            continue
        a = row[0] if len(row) > 0 else None
        b = row[1] if len(row) > 1 else None
        q = str(a).strip() if a is not None else ""
        ans = str(b).strip() if b is not None else ""
        if q and ans:
            qa_pairs.append((q, ans))
    return qa_pairs


def _sync_xlsx_qa_file(path: str, filename: str, rag_db: Optional[str]) -> Dict[str, Any]:
    """Индексация .xlsx как Q/A (две колонки), по той же схеме, что Google Sheets."""
    qa_pairs = _read_xlsx_qa_pairs(path)
    if not qa_pairs:
        return {"error": "Не найдено пар Q/A в первых двух колонках", "added": 0, "type": "xlsx"}
    doc_id = str(uuid.uuid4())
    t0 = time.time()
    BATCH_SIZE = 64
    total = len(qa_pairs)
    added = 0
    for i in range(0, total, BATCH_SIZE):
        batch = qa_pairs[i : i + BATCH_SIZE]
        texts, ids, metas = [], [], []
        for j, (q, a) in enumerate(batch):
            chunk_id = str(uuid.uuid4())
            texts.append(embed_doc(f"Q: {q}\nA: {a}"))
            ids.append(chunk_id)
            metas.append(
                _inject_rag_db(
                    {
                        "id": chunk_id,
                        "parent_id": doc_id,
                        "chunk_index": i + j,
                        "total_chunks": total,
                        "type": "qa",
                        "source": filename,
                    },
                    rag_db,
                )
            )
        vectorstore.add_texts(texts, metadatas=metas, ids=ids)
        added += len(batch)
    elapsed = round(time.time() - t0, 3)
    return {
        "added": added,
        "type": "xlsx",
        "pairs": total,
        "time_sec": elapsed,
        "filename": filename,
    }


def _sync_rag_add_body(
    text: str,
    metadata: Dict[str, Any],
    doc_id: Optional[str],
    rag_db: Optional[str] = None,
) -> Dict[str, Any]:
    doc_id = doc_id or str(uuid.uuid4())
    chunks = text_splitter.split_text(text)
    texts = []
    ids = []
    metas = []
    for i, chunk in enumerate(chunks):
        chunk_id = str(uuid.uuid4())
        texts.append(embed_doc(chunk))
        ids.append(chunk_id)
        metas.append(
            _inject_rag_db(
                {
                    "id": chunk_id,
                    "parent_id": doc_id,
                    "chunk_index": i + 1,
                    "total_chunks": len(chunks),
                    **metadata,
                },
                rag_db,
            )
        )
    vectorstore.add_texts(texts, metadatas=metas, ids=ids)
    return {"id": doc_id, "chunks": len(chunks)}


def _sync_rag_add_qa_body(
    text: str,
    metadata: Dict[str, Any],
    doc_id: Optional[str],
    rag_db: Optional[str] = None,
) -> Dict[str, Any]:
    doc_id = doc_id or str(uuid.uuid4())
    embedding = embed_doc(text)
    meta = _inject_rag_db(
        {
            "id": doc_id,
            "parent_id": doc_id,
            "type": "qa",
            **metadata,
        },
        rag_db,
    )
    vectorstore.add_texts([embedding], metadatas=[meta], ids=[doc_id])
    return {"id": doc_id, "chunks": 1}


@timed_function("sync_google_url")
def _google_source_snapshot(url: str) -> Dict[str, Any]:
    if not url:
        raise ValueError("url is required")
    if "spreadsheets" in url.lower():
        if not gspread_client:
            raise RuntimeError("Google Sheets API not configured")
        sh = gspread_client.open_by_url(url)
        gid_match = re.search(r"gid=(\d+)", url)
        worksheet = None
        if gid_match:
            gid = int(gid_match.group(1))
            for ws in sh.worksheets():
                if ws.id == gid:
                    worksheet = ws
                    break
        if worksheet is None:
            worksheet = sh.sheet1
        values = worksheet.get("A:B")
        qa_pairs = []
        for row in values[1:]:
            if len(row) >= 2 and row[0].strip() and row[1].strip():
                qa_pairs.append((row[0].strip(), row[1].strip()))
        if not qa_pairs:
            return {"error": "Не найдено пар Q/A в таблице", "added": 0, "type": "sheet"}
        hsrc = "\n".join([f"{q}\t{a}" for q, a in qa_pairs])
        return {
            "type": "sheet",
            "sheet": worksheet.title,
            "qa_pairs": qa_pairs,
            "content_hash": hashlib.sha256(hsrc.encode("utf-8")).hexdigest(),
        }

    if not docs_service:
        raise RuntimeError("Google Docs API not configured")
    doc_id_match = re.search(r"/document/d/([a-zA-Z0-9-_]+)", url)
    if not doc_id_match:
        raise ValueError("Не удалось извлечь ID документа")
    document_id = doc_id_match.group(1)
    document = docs_service.documents().get(documentId=document_id).execute()
    content = document.get("body", {}).get("content", [])
    full_text_parts = []
    for element in content:
        if "paragraph" in element:
            for para_element in element["paragraph"].get("elements", []):
                if "textRun" in para_element:
                    full_text_parts.append(para_element["textRun"].get("content", ""))
    full_text = "".join(full_text_parts).strip()
    if len(full_text) < 50:
        return {"error": "Документ слишком короткий или пустой", "added": 0, "type": "doc"}
    return {
        "type": "doc",
        "title": document.get("title", "Untitled"),
        "full_text": full_text,
        "content_hash": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
    }


@timed_function("sync_google_url")
def _sync_google_url(url: str, rag_db: Optional[str] = None, parent_id: Optional[str] = None) -> Dict[str, Any]:
    if not url:
        raise ValueError("url is required")
    doc_id = parent_id or str(uuid.uuid4())
    t0 = time.time()
    snap = _google_source_snapshot(url)
    if isinstance(snap, dict) and snap.get("error"):
        return snap

    if snap["type"] == "sheet":
        qa_pairs = snap["qa_pairs"]
        BATCH_SIZE = 64
        total = len(qa_pairs)
        added = 0
        for i in range(0, total, BATCH_SIZE):
            batch = qa_pairs[i : i + BATCH_SIZE]
            texts, ids, metas = [], [], []
            for j, (q, a) in enumerate(batch):
                chunk_id = str(uuid.uuid4())
                texts.append(embed_doc(f"Q: {q}\nA: {a}"))
                ids.append(chunk_id)
                metas.append(
                    _inject_rag_db(
                        {
                            "id": chunk_id,
                            "parent_id": doc_id,
                            "chunk_index": i + j,
                            "total_chunks": total,
                            "type": "qa",
                            "source": url,
                            "sheet_name": snap.get("sheet", ""),
                        },
                        rag_db,
                    )
                )
            vectorstore.add_texts(texts, metadatas=metas, ids=ids)
            added += len(batch)
        elapsed = round(time.time() - t0, 3)
        return {
            "added": added,
            "type": "sheet",
            "pairs": total,
            "time_sec": elapsed,
            "url": url,
            "sheet": snap.get("sheet", ""),
            "doc_id": doc_id,
            "content_hash": snap["content_hash"],
        }

    full_text = snap["full_text"]
    chunks = text_splitter.split_text(full_text)
    BATCH_SIZE = 32
    total = len(chunks)
    added = 0
    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts, ids, metas = [], [], []
        for j, chunk in enumerate(batch):
            chunk_id = str(uuid.uuid4())
            texts.append(embed_doc(chunk))
            ids.append(chunk_id)
            metas.append(
                _inject_rag_db(
                    {
                        "id": chunk_id,
                        "parent_id": doc_id,
                        "chunk_index": i + j,
                        "total_chunks": total,
                        "type": "doc",
                        "source": url,
                        "title": snap.get("title", "Untitled"),
                    },
                    rag_db,
                )
            )
        vectorstore.add_texts(texts, metadatas=metas, ids=ids)
        added += len(batch)
    elapsed = round(time.time() - t0, 3)
    return {
        "added": added,
        "type": "doc",
        "length": len(full_text),
        "chunks": total,
        "time_sec": elapsed,
        "url": url,
        "title": snap.get("title", "Untitled"),
        "doc_id": doc_id,
        "content_hash": snap["content_hash"],
    }


@timed_function("sync_mongo_import")
def _sync_mongo_import(skip: int, limit: int, rag_db: Optional[str] = None) -> Dict[str, Any]:
    col = get_mongo()
    docs = list(col.find().skip(skip).limit(limit))
    texts = []
    ids = []
    metas = []
    for d in docs:
        parent_id = str(d["_id"])
        text = f"Q: {d.get('question')} A: {d.get('answer')}"
        chunks = text_splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            texts.append(embed_doc(chunk))
            ids.append(chunk_id)
            metas.append(
                _inject_rag_db(
                    {
                        "id": chunk_id,
                        "parent_id": parent_id,
                        "chunk_index": i + 1,
                        "total_chunks": len(chunks),
                        "source": "mongo",
                    },
                    rag_db,
                )
            )
    if texts:
        vectorstore.add_texts(texts, metadatas=metas, ids=ids)
    return {"added_chunks": len(texts), "documents": len(docs), "skip": skip, "limit": limit}


def _delete_parent_chunks_for_rag_db(parent_id: str, rag_db: Optional[str]) -> int:
    must_parts: List[Any] = [
        FieldCondition(key="metadata.parent_id", match=MatchValue(value=parent_id))
    ]
    if rag_db:
        must_parts.append(FieldCondition(key="metadata.rag_db", match=MatchValue(value=rag_db)))
    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=must_parts),
        limit=10000,
    )
    ids_to_delete = [p.id for p in points]
    if ids_to_delete:
        vectorstore.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def _has_parent_chunks(parent_id: str, rag_db: Optional[str]) -> bool:
    must_parts: List[Any] = [
        FieldCondition(key="metadata.parent_id", match=MatchValue(value=parent_id))
    ]
    if rag_db:
        must_parts.append(FieldCondition(key="metadata.rag_db", match=MatchValue(value=rag_db)))
    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(must=must_parts),
        limit=1,
    )
    return bool(points)


@timed_function("execute_rag_job_sync")
def execute_rag_job_sync(job: Dict[str, Any]) -> Dict[str, Any]:
    jt = job["type"]
    payload = dict(job["payload"])
    job_id = job["id"]
    t0 = time.time()
    rag_db = _normalize_rag_db_token(payload.pop("rag_db", None))

    if jt == "rag_add":
        result = _sync_rag_add_body(
            payload["text"],
            payload.get("metadata") or {},
            payload.get("id"),
            rag_db,
        )
    elif jt == "rag_add_qa":
        result = _sync_rag_add_qa_body(
            payload["text"],
            payload.get("metadata") or {},
            payload.get("id"),
            rag_db,
        )
    elif jt == "upload_file":
        path = payload["path"]
        filename = payload.get("filename") or "file"
        fnl = (filename or "").lower()
        if fnl.endswith(".xlsx"):
            result = _sync_xlsx_qa_file(path, filename, rag_db)
        else:
            text = _read_uploaded_file_text(path, filename)
            chunks = text_splitter.split_text(text)
            doc_id = str(uuid.uuid4())
            texts, ids, metas = [], [], []
            for i, chunk in enumerate(chunks):
                chunk_id = str(uuid.uuid4())
                texts.append(embed_doc(chunk))
                ids.append(chunk_id)
                metas.append(
                    _inject_rag_db(
                        {
                            "id": chunk_id,
                            "parent_id": doc_id,
                            "chunk_index": i + 1,
                            "total_chunks": len(chunks),
                            "source": filename,
                        },
                        rag_db,
                    )
                )
            vectorstore.add_texts(texts, metadatas=metas, ids=ids)
            result = {
                "status": "ok",
                "chunks": len(chunks),
                "filename": filename,
                "doc_id": doc_id,
            }
    elif jt == "google_url":
        try:
            result = _sync_google_url(payload["url"], rag_db)
            if not result.get("error"):
                app_sqlite.auto_refresh_upsert(
                    url=payload["url"],
                    rag_db=rag_db,
                    parent_id=result.get("doc_id") or str(uuid.uuid4()),
                    source_type=str(result.get("type") or "unknown"),
                    content_hash=str(result.get("content_hash") or ""),
                    interval_sec=900,
                    enabled=True,
                )
        except HttpError as e:
            result = {"error": f"Google API error: {e}", "added": 0}
        except Exception as e:
            result = {"error": str(e), "added": 0}
    elif jt == "mongo_import":
        result = _sync_mongo_import(
            int(payload.get("skip", 0)),
            int(payload.get("limit", 10)),
            rag_db,
        )
    else:
        raise ValueError(f"Неизвестный тип задачи: {jt}")

    elapsed_ms = int((time.time() - t0) * 1000)
    summary = {k: result.get(k) for k in list(result.keys())[:24]} if isinstance(result, dict) else {}
    akn = job.get("enqueued_api_key_name")
    if isinstance(result, dict) and result.get("error"):
        app_log(
            "rag_job",
            "finished_with_error",
            job_id=job_id,
            job_type=jt,
            duration_ms=elapsed_ms,
            result_summary=summary,
            api_key_name=akn,
        )
    else:
        app_log(
            "rag_job",
            "completed",
            job_id=job_id,
            job_type=jt,
            duration_ms=elapsed_ms,
            result_summary=summary,
            api_key_name=akn,
        )
    return result


def _cleanup_upload_payload(payload: Dict[str, Any]) -> None:
    path = payload.get("path")
    if path and os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _auto_refresh_tick_sync(limit: int = 1) -> int:
    due = app_sqlite.auto_refresh_due(limit=limit)
    processed = 0
    for src in due:
        sid = src["id"]
        try:
            snap = _google_source_snapshot(src["url"])
            if snap.get("error"):
                app_sqlite.auto_refresh_mark_checked(sid, error=str(snap.get("error")))
                continue
            new_hash = str(snap.get("content_hash") or "")
            if new_hash and new_hash == str(src.get("content_hash") or ""):
                app_sqlite.auto_refresh_mark_checked(sid, content_hash=new_hash, updated=False, error=None)
                processed += 1
                continue
            deleted = _delete_parent_chunks_for_rag_db(src["parent_id"], src.get("rag_db"))
            result = _sync_google_url(src["url"], src.get("rag_db"), parent_id=src["parent_id"])
            if result.get("error"):
                app_sqlite.auto_refresh_mark_checked(sid, error=str(result.get("error")))
                continue
            app_sqlite.auto_refresh_mark_checked(
                sid,
                content_hash=str(result.get("content_hash") or new_hash),
                updated=True,
                error=None,
            )
            app_log(
                "auto_refresh",
                "updated",
                source_id=sid,
                url=src["url"],
                deleted_chunks=deleted,
                added=result.get("added") or result.get("chunks"),
            )
            processed += 1
        except Exception as exc:
            app_sqlite.auto_refresh_mark_checked(sid, error=str(exc))
    return processed


@timed_function("rag_queue_worker_loop")
async def rag_queue_worker_loop() -> None:
    await asyncio.sleep(0.5)
    while True:
        try:
            job = claim_next_pending_job()
            if not job:
                try:
                    await run_in_threadpool(lambda: _auto_refresh_tick_sync(limit=1))
                except Exception as tick_err:
                    app_log("auto_refresh", "tick_failed", error=str(tick_err))
                await asyncio.sleep(0.35)
                continue
            job_id = job["id"]
            try:

                def _run():
                    return execute_rag_job_sync(job)

                result = await run_in_threadpool(_run)
                if isinstance(result, dict) and result.get("error"):
                    update_rag_job(
                        job_id,
                        status="failed",
                        error=str(result.get("error")),
                        result=result,
                        finished_at=time.time(),
                        progress=None,
                    )
                else:
                    update_rag_job(job_id, status="done", result=result, finished_at=time.time(), progress=None)
            except Exception as e:
                update_rag_job(job_id, status="failed", error=str(e), finished_at=time.time(), progress=None)
                app_log(
                    "rag_job",
                    "failed",
                    job_id=job_id,
                    job_type=job.get("type"),
                    error=str(e),
                    api_key_name=job.get("enqueued_api_key_name"),
                )
            finally:
                if job.get("type") == "upload_file":
                    _cleanup_upload_payload(job.get("payload") or {})
        except asyncio.CancelledError:
            raise
        except Exception as e:
            app_log(
                "queue",
                "worker_error",
                error=str(e),
                api_key_name="фоновая очередь RAG",
            )
            await asyncio.sleep(1.0)


@app.on_event("startup")
def _startup_admin_env_notice():
    if not ADMIN_LOGIN:
        print(
            "[RAG] ADMIN_LOGIN не задан — создание API-ключей и пользователей панели недоступно "
            "(нужен вход администратора через ADMIN_LOGIN / ADMIN_PASSWORD)."
        )


@app.on_event("startup")
async def _startup_rag_queue():
    os.makedirs(QUEUE_UPLOAD_DIR, exist_ok=True)
    recover_stale_processing_jobs()
    asyncio.create_task(rag_queue_worker_loop())


@timed_function("semantic_rerank")
def semantic_rerank(query, docs):
    """
    Принимает:
    - List[Document] ИЛИ
    - List[Tuple[Document, float]]
    """
    if not docs:
        return []
    
    # 👇 Нормализуем вход: извлекаем Document из кортежей
    normalized_docs = []
    for item in docs:
        if isinstance(item, tuple):
            normalized_docs.append(item[0])  # берём Document из (doc, score)
        else:
            normalized_docs.append(item)
    
    pairs = [[query, d.page_content] for d in normalized_docs]
    scores = rerank_batched(pairs)
    scored = list(zip(normalized_docs, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    return [
        {
            "doc": d,
            "score": float(score)
        }
        for d, score in scored
    ]

def embed_query(q):
    return "query: " + q

def embed_doc(t):
    return "passage: " + t

# ================= AUTH =================

def _authenticate_key(x_api_key: str) -> Tuple[str, str]:
    """(отображаемое имя ключа, key_id) или 401."""
    h = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
    row = app_sqlite.api_key_find_by_hash(h)
    if row:
        kid, name = row
        return name, kid
    raise HTTPException(401, "Unauthorized")


def _decode_jwt_strict(authorization: Optional[str]) -> Dict[str, Any]:
    if not authorization:
        raise HTTPException(401, "Нужен Bearer-токен")
    auth = authorization.strip()
    if not auth.lower().startswith("bearer "):
        raise HTTPException(401, "Нужен Bearer-токен")
    token = auth[7:].strip()
    if not token:
        raise HTTPException(401, "Пустой токен")
    try:
        return pyjwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except pyjwt.PyJWTError:
        raise HTTPException(401, "Недействительный или просроченный токен")


def _try_decode_jwt(authorization: Optional[str]) -> Optional[Dict[str, Any]]:
    if not authorization or not authorization.strip().lower().startswith("bearer "):
        return None
    token = authorization.strip()[7:].strip()
    if not token:
        return None
    try:
        return pyjwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except pyjwt.PyJWTError:
        return None


def _issue_jwt(login: str, role: str) -> str:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(days=JWT_EXPIRE_DAYS)
    payload: Dict[str, Any] = {
        "sub": login,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": exp,
    }
    raw = pyjwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)
    return raw if isinstance(raw, str) else raw.decode("utf-8")


def verify_actor(
    request: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    x_rag_panel: Optional[str] = Header(None, alias="X-RAG-Panel"),
):
    """Панель: Bearer JWT + X-RAG-Panel. Интеграции: X-API-Key."""
    if authorization and authorization.strip().lower().startswith("bearer "):
        payload = _decode_jwt_strict(authorization)
        login = str(payload.get("sub") or "").strip()
        if not login:
            raise HTTPException(401, "Неверный токен")
        if not _truthy_panel_header(x_rag_panel):
            raise HTTPException(
                403,
                "Для JWT-сессии панели укажите заголовок X-RAG-Panel: 1",
            )
        request.state.actor_label = login
        request.state.rag_panel = True
        request.state.api_key_id = None
        request.state.api_key_allowed_rags = None
        api_key_label_ctx.set(login)
        api_key_id_ctx.set(None)
        api_key_allowed_rags_ctx.set(None)
        rag_panel_request_ctx.set(True)
        return True

    if x_api_key:
        label, kid = _authenticate_key(x_api_key)
        panel = _truthy_panel_header(x_rag_panel)
        allowed = app_sqlite.api_key_get_rag_databases(kid)
        request.state.actor_label = label
        request.state.rag_panel = panel
        request.state.api_key_id = kid
        request.state.api_key_allowed_rags = allowed
        api_key_label_ctx.set(label)
        rag_panel_request_ctx.set(panel)
        api_key_allowed_rags_ctx.set(allowed)
        api_key_id_ctx.set(kid)
        return True

    raise HTTPException(
        401,
        "Укажите Authorization: Bearer <JWT> (панель) или X-API-Key (интеграции)",
    )


def verify_admin(request: Request, authorization: Optional[str] = Header(None)):
    """Создание/удаление API-ключей и пользователей — только JWT администратора."""
    if not authorization or not authorization.strip().lower().startswith("bearer "):
        raise HTTPException(401, "Нужен Bearer-токен администратора")
    payload = _decode_jwt_strict(authorization)
    login = str(payload.get("sub") or "").strip()
    role = str(payload.get("role") or "")
    if not ADMIN_LOGIN or login != ADMIN_LOGIN or role != "admin":
        raise HTTPException(403, "Нужны права администратора")
    request.state.actor_label = login
    request.state.rag_panel = False
    request.state.api_key_id = None
    request.state.api_key_allowed_rags = None
    api_key_label_ctx.set(login)
    api_key_id_ctx.set(None)
    api_key_allowed_rags_ctx.set(None)
    rag_panel_request_ctx.set(False)
    return True


def _is_rag_panel_request(request: Request) -> bool:
    """Запрос из веб-панели (JWT/API + X-RAG-Panel). request.state надёжнее ContextVar в sync-роутах."""
    if getattr(request.state, "rag_panel", False):
        return True
    return bool(rag_panel_request_ctx.get())


def _bind_actor_ctx_from_request(request: Request) -> None:
    """Переносит actor из request.state в ContextVar в текущем потоке (sync-эндпоинты FastAPI — разные потоки пула)."""
    lab = getattr(request.state, "actor_label", None)
    if lab is not None and str(lab).strip():
        api_key_label_ctx.set(str(lab).strip())
    if hasattr(request.state, "rag_panel"):
        rag_panel_request_ctx.set(bool(request.state.rag_panel))
    if hasattr(request.state, "api_key_id"):
        api_key_id_ctx.set(request.state.api_key_id)
    if hasattr(request.state, "api_key_allowed_rags"):
        api_key_allowed_rags_ctx.set(request.state.api_key_allowed_rags)


async def bind_actor_context(request: Request) -> None:
    """Для async-эндпоинтов после verify_actor — тот же event loop, но ctx из sync-зависимости не переносится."""
    _bind_actor_ctx_from_request(request)

# ================= UTILS =================

def apply_config(cfg: RAGConfig):
    """Применяет конфиг к активным компонентам"""
    global llm, text_splitter, compressor, app_config
    
    # Обновляем LLM параметры
    llm.temperature = cfg.temperature
    llm.max_tokens = cfg.max_tokens
    llm.top_p = cfg.top_p
    
    # Пересоздаём сплиттер если изменились параметры
    if cfg.chunk_size != text_splitter._chunk_size or cfg.chunk_overlap != text_splitter._chunk_overlap:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap
        )
    
    # Пересоздаём компрессор
    if cfg.rerank_top_n != compressor.top_n:
        compressor = CrossEncoderReranker(
            model=reranker_model,
            top_n=cfg.rerank_top_n
        )
    
    # Сохраняем в глобал
    app_config = cfg
    save_config(cfg)

@timed_function("rerank_batched")
def rerank_batched(pairs, batch_size=16):
    scores = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i+batch_size]
        scores.extend(reranker_model.score(batch))
    return scores

@timed_function("parse_file")
def parse_file(file: UploadFile):
    fn = (file.filename or "").lower()
    if fn.endswith(".txt"):
        return file.file.read().decode("utf-8")
    if fn.endswith(".pdf"):
        reader = PdfReader(file.file)
        content = ""
        for page in reader.pages:
            content += page.extract_text() or ""
        return content
    if fn.endswith(".docx"):
        doc = Document(file.file)
        return "\n".join([p.text for p in doc.paragraphs])
    if fn.endswith(".xlsx"):
        try:
            from openpyxl import load_workbook
        except ImportError as e:
            raise HTTPException(500, "Установите openpyxl для .xlsx") from e
        raw = file.file.read()
        wb = load_workbook(BytesIO(raw), read_only=True, data_only=True)
        try:
            ws = wb.active
            rows = list(ws.iter_rows(min_col=1, max_col=2, values_only=True))
        finally:
            wb.close()
        qa_pairs: List[Tuple[str, str]] = []
        for row in rows[1:]:
            if not row:
                continue
            a = row[0] if len(row) > 0 else None
            b = row[1] if len(row) > 1 else None
            q = str(a).strip() if a is not None else ""
            ans = str(b).strip() if b is not None else ""
            if q and ans:
                qa_pairs.append((q, ans))
        return "\n\n".join(f"Q: {q}\nA: {a}" for q, a in qa_pairs) if qa_pairs else ""
    raise HTTPException(400, "Unsupported file type")

def _unwrap_prompt_text(text: str) -> str:
    """Снимает лишнюю JSON-обёртку строки (если промпт когда-то сохранили как JSON-string)."""
    if text is None:
        return ""
    s = text.strip()
    if not s:
        return text
    try:
        val = json.loads(s)
        if isinstance(val, str):
            return val
    except json.JSONDecodeError:
        pass
    return text


def load_prompt():
    raw = app_sqlite.kv_get("prompt_text")
    if raw is not None:
        return _unwrap_prompt_text(raw)
    if os.path.exists(PROMPT_FILE):
        try:
            return _unwrap_prompt_text(open(PROMPT_FILE, mode="r", encoding="utf-8").read())
        except Exception:
            pass
    return "Отвечай только по контексту."


def save_prompt(text: str):
    app_sqlite.kv_set("prompt_text", _unwrap_prompt_text(text))


def get_memory(session_id):
    path = f"{MEMORY_DIR}/{session_id}.json"
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_memory(session_id, data):
    json.dump(data, open(f"{MEMORY_DIR}/{session_id}.json", "w"), indent=2)

def get_all_sessions():
    os.makedirs(MEMORY_DIR, exist_ok=True)
    sessions = []
    for file in os.listdir(MEMORY_DIR):
        if not file.endswith(".json"):
            continue
        session_id = file.replace(".json", "")
        path = f"{MEMORY_DIR}/{file}"
        title = "Новый чат"
        try:
            data = json.load(open(path, encoding="utf-8"))
            # ищем первое сообщение пользователя
            for msg in data:
                if msg.get("q"):
                    title = msg["q"][:50]
                    break
        except:
            pass
        sessions.append({
            "id": session_id,
            "title": title or f"Chat {session_id[:8]}"
        })
    sessions.sort(
        key=lambda x: os.path.getmtime(f"{MEMORY_DIR}/{x['id']}.json"),
        reverse=True
    )
    return sessions

@timed_function("get_neighbor_chunks")
def get_neighbor_chunks(doc, n=1):
    """Функция для перекрытия чанков"""
    if n <= 0:
        return [doc]

    parent_id = doc.metadata.get("parent_id")
    idx = doc.metadata.get("chunk_index")

    if parent_id is None or idx is None:
        return [doc]

    # диапазон соседей
    start = max(0, idx - n)
    end = idx + n

    must_nb: List[Any] = [
        FieldCondition(key="metadata.parent_id", match=MatchValue(value=parent_id))
    ]
    rdb = doc.metadata.get("rag_db")
    if rdb:
        must_nb.append(
            FieldCondition(key="metadata.rag_db", match=MatchValue(value=rdb))
        )
    scroll_filter = Filter(must=must_nb)

    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=scroll_filter,
        limit=1000,
        with_payload=True
    )

    neighbors = []
    for p in points:
        meta = p.payload.get("metadata", {})
        if "chunk_index" in meta:
            if start <= meta["chunk_index"] <= end:
                neighbors.append((meta["chunk_index"], p.payload.get("page_content", "")))

    neighbors.sort(key=lambda x: x[0])

    return [text for _, text in neighbors]


@timed_function("rewrite_query_with_context")
def rewrite_query_with_context(question, history):
    """Нормализация пользовательского запроса для RAG.

    Правила:
    - если запрос уже самодостаточный, вернуть его без изменений;
    - если запрос зависит от контекста диалога, кратко уточнить его;
    - вернуть только одну строку итогового запроса, без пояснений.
    """
    q = (question or "").strip()
    if not q:
        return question
    if len(history) < 1:
        return q
    # Берём несколько последних пар Q/A, чтобы понимать ссылки вроде «а где?», «сколько?» и т.п.
    turns = []
    for h in history[-4:]:
        user_q = str(h.get("q") or "").strip()
        bot_a = str(h.get("a") or "").strip()
        if user_q:
            turns.append(f"Q: {user_q}")
        if bot_a:
            turns.append(f"A: {bot_a[:400]}")
    context = "\n".join(turns).strip()
    if not context:
        return q

    prompt = (
        "Ты редактор поискового запроса для RAG.\n"
        "Твоя задача: вернуть только финальный запрос для поиска.\n\n"
        "Правила:\n"
        "1) Если текущий вопрос самодостаточный, верни его БЕЗ ИЗМЕНЕНИЙ.\n"
        "2) Если текущий вопрос зависит от контекста, перепиши его кратко и точно, добавив только недостающие детали из истории.\n"
        "3) Ничего не выдумывай и не добавляй фактов вне истории.\n"
        "4) Выведи ТОЛЬКО одну строку финального запроса. Без кавычек, без префиксов, без комментариев.\n\n"
        f"История:\n{context}\n\n"
        f"Текущий вопрос:\n{q}\n\n"
        "Финальный запрос:"
    )

    try:
        res = llm.invoke([HumanMessage(content=prompt)])
        rewritten = str(getattr(res, "content", "") or "").strip()
    except Exception:
        rewritten = ""

    return rewritten or q

# ================= MODELS =================

class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    question: str
    filter: Optional[Dict[str, Any]] = None
    rag_db: Optional[str] = None
    extra_context: Optional[str] = None
    variants: int = Field(default=1, ge=1, le=5)


class ChatFeedbackBody(BaseModel):
    session_id: str
    helpful: bool


class SupportKnowledgeBody(BaseModel):
    question: str
    answer: str
    rag_db: Optional[str] = None
    ticket_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PendingQaApproveBody(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None

class MongoPage(BaseModel):
    skip: int = 0
    limit: int = 10
    rag_db: Optional[str] = None

class RAGAdd(BaseModel):
    text: str
    metadata: Dict[str, Any] = {}
    id: Optional[str] = None
    rag_db: Optional[str] = None

class RAGUpdate(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] = {}

class RAGSearch(BaseModel):
    query: str
    filter: Optional[Dict[str, Any]] = None
    rag_db: Optional[str] = None


class RagDbRegister(BaseModel):
    name: str


class AutoRefreshUpdateBody(BaseModel):
    enabled: Optional[bool] = None
    interval_sec: Optional[int] = None

class ConfigUpdate(BaseModel):
    temperature: Optional[float]
    top_k: Optional[int]


class ApiKeyCreateBody(BaseModel):
    name: str
    rag_databases: Optional[List[str]] = None


class ApiKeyRagDatabasesBody(BaseModel):
    rag_databases: List[str] = Field(default_factory=list)


class LoginBody(BaseModel):
    login: str
    password: str


class PanelUserCreateBody(BaseModel):
    login: str
    password: str


# ================= HYBRID SEARCH =================

def build_filter(filter_dict):
    if not filter_dict:
        return None
    return Filter(
        must=[FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filter_dict.items()]
    )


def _normalize_rag_db_token(rag_db: Optional[str]) -> Optional[str]:
    if rag_db is None:
        return None
    s = str(rag_db).strip()
    if not s or s.lower() in ("__all__", "all", "*"):
        return None
    return s


def resolve_rag_db_labels_for_read(requested_rag_db: Optional[str]) -> Optional[List[str]]:
    """
    None — не фильтровать по metadata.rag_db (все коллекции).
    Непустой список — одна или несколько баз (несколько = OR в Qdrant).
    Веб-панель (X-RAG-Panel): только выбор из запроса / «все базы».
    API без панели: пустой список привязок у ключа = все базы; иначе только привязанные.
    Если у ключа несколько привязанных баз и rag_db в запросе не указан — поиск по объединению (OR)
    всех привязанных баз; если rag_db указан — только по этой базе (должна быть в привязках).
    """
    norm = _normalize_rag_db_token(requested_rag_db)
    if rag_panel_request_ctx.get():
        if norm:
            return [norm]
        return None
    allowed = api_key_allowed_rags_ctx.get()
    if allowed is None:
        if norm:
            return [norm]
        return None
    if not allowed:
        if norm:
            return [norm]
        return None
    if norm:
        if norm not in allowed:
            raise HTTPException(
                403,
                f"База «{norm}» не разрешена для этого ключа",
            )
        return [norm]
    return sorted(allowed)


def resolve_rag_db_for_write(requested_rag_db: Optional[str]) -> Optional[str]:
    """Целевая база для записи."""
    norm = _normalize_rag_db_token(requested_rag_db)
    if rag_panel_request_ctx.get():
        return norm
    allowed = api_key_allowed_rags_ctx.get()
    if allowed is None:
        return norm
    if not allowed:
        return norm
    if norm:
        if norm not in allowed:
            raise HTTPException(
                403,
                f"База «{norm}» не разрешена для этого ключа",
            )
        return norm
    if len(allowed) == 1:
        return allowed[0]
    raise HTTPException(
        400,
        "Укажите rag_db в запросе: у ключа доступ к нескольким базам.",
    )


def _rag_db_names_to_must_clauses(rag_db_names: Optional[List[str]]) -> List[Any]:
    if not rag_db_names:
        return []
    if len(rag_db_names) == 1:
        return [
            FieldCondition(
                key="metadata.rag_db",
                match=MatchValue(value=rag_db_names[0]),
            )
        ]
    return [
        Filter(
            should=[
                FieldCondition(key="metadata.rag_db", match=MatchValue(value=n))
                for n in rag_db_names
            ]
        )
    ]


def build_combined_filter(
    user_filter: Optional[Dict[str, Any]],
    rag_db_names: Optional[List[str]],
) -> Optional[Filter]:
    """rag_db_names: None — без фильтра по базе; иначе одна или несколько баз (OR)."""
    must: List[Any] = []
    must.extend(_rag_db_names_to_must_clauses(rag_db_names))
    if app_config.enable_filtering and user_filter:
        for k, v in user_filter.items():
            must.append(FieldCondition(key=k, match=MatchValue(value=v)))
    if not must:
        return None
    return Filter(must=must)


def build_rag_metadata_filter(rag_db_names: Optional[List[str]]) -> Optional[Filter]:
    """Только фильтр по metadata.rag_db (для count/list без user filter)."""
    clauses = _rag_db_names_to_must_clauses(rag_db_names)
    if not clauses:
        return None
    return Filter(must=clauses)


def load_rag_databases() -> List[str]:
    return app_sqlite.rag_db_list()


def save_rag_databases(names: List[str]) -> None:
    clean = sorted({str(x).strip() for x in names if str(x).strip()})
    app_sqlite.rag_db_replace_all(clean)


def sanitize_rag_db_name(name: str) -> str:
    n = (name or "").strip()
    if not n or len(n) > 64:
        raise HTTPException(400, "Имя базы: 1–64 символа")
    if not re.match(r"^[\w\-\u0400-\u04FF]+$", n, re.UNICODE):
        raise HTTPException(400, "Допустимы буквы, цифры, _ и -")
    return n


def _inject_rag_db(meta: Dict[str, Any], rag_db: Optional[str]) -> Dict[str, Any]:
    ndb = _normalize_rag_db_token(rag_db)
    if ndb:
        return {**meta, "rag_db": ndb}
    return dict(meta)

# ================= MAIN =================

@app.get("/", response_class=HTMLResponse)
def serve_index(request: Request):
    """Отдаёт frontend/index.html"""

    return templates.TemplateResponse(
        request,
        "index.html", 
        {
            "google_service_email": service_email
        }
    )

# ================= CHAT =================

def raise_api_error(status_code: int, code: str, message: str, **extra: Any) -> None:
    detail: Dict[str, Any] = {"code": code, "message": message}
    detail.update(extra)
    raise HTTPException(status_code=status_code, detail=detail)


def _normalize_msg_for_spam(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _is_spam_repeat(question: str, history: List[Dict[str, Any]]) -> bool:
    """Спам: более 2 одинаковых сообщений подряд (полное совпадение, без учёта регистра)."""
    norm = _normalize_msg_for_spam(question)
    if len(norm) < 1:
        return False
    recent = [h.get("q", "") for h in history[-2:]]
    recent.append(question)
    norms = [_normalize_msg_for_spam(x) for x in recent if x]
    return len(norms) >= 3 and len(set(norms[-3:])) == 1


def _parse_moderation_llm_json(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group())
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _ai_profanity_insult_violation(question: str) -> Optional[str]:
    """
    Мат и оскорбления — только через LLM (без спама).
    Возвращает profanity | harassment или None.
    """
    q = (question or "").strip()
    if not q:
        return None

    prompt = (
        "Ты модератор чата поддержки. Оцени ТОЛЬКО это сообщение пользователя.\n"
        "Ищи только мат и оскорбления. Повторы и флуд НЕ оценивай.\n\n"
        "Нарушение:\n"
        "- profanity — мат, грубая брань\n"
        "- harassment — оскорбления, угрозы, троллинг без делового вопроса\n\n"
        "НЕ нарушение: обычный вопрос по услуге, даже эмоциональный.\n\n"
        f"Сообщение:\n{q}\n\n"
        'Ответь одной строкой JSON: {"violation":false} '
        'или {"violation":true,"reason":"profanity"|"harassment"}'
    )
    try:
        res = llm.bind(temperature=0, max_tokens=64).invoke(
            [HumanMessage(content=prompt)]
        )
        data = _parse_moderation_llm_json(str(res.content or ""))
        if not data or not data.get("violation"):
            return None
        reason = str(data.get("reason") or "harassment").strip().lower()
        if reason == "profanity":
            return "profanity"
        if reason in ("harassment", "insult", "abuse"):
            return "harassment"
        return None
    except Exception as exc:
        app_log(
            "moderation",
            "llm_error",
            error=str(exc)[:500],
            question_preview=q[:200],
        )
        return None


def _moderation_before_chat(
    session_id: str, question: str, history: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    now = time.time()
    state = app_sqlite.chat_session_state_get(session_id)
    frozen_until = (state or {}).get("frozen_until") or 0
    if frozen_until and now < frozen_until:
        retry_after = max(1, int(frozen_until - now))
        raise_api_error(
            429,
            "chat_frozen",
            "Чат временно заблокирован из-за нарушения правил.",
            retry_after_sec=retry_after,
        )

    if _is_spam_repeat(question, history):
        reason = "spam"
    else:
        reason = _ai_profanity_insult_violation(question)
    if not reason:
        return None

    prev_strikes = int((state or {}).get("moderation_strikes") or 0)
    freeze_until = now + MODERATION_FREEZE_SEC
    app_sqlite.chat_session_state_upsert_freeze(
        session_id, freeze_until, increment_strikes=True
    )
    app_log(
        "moderation",
        "violation",
        session_id=session_id,
        reason=reason,
        question_preview=question[:500],
    )

    if MODERATION_REPLY_ONCE and prev_strikes == 0:
        return {"answer": MODERATION_INSULT_REPLY, "moderation": True}

    raise_api_error(
        403,
        "moderation_blocked",
        "Сообщение отклонено. Пожалуйста, задайте вопрос по делу.",
        reason=reason,
        retry_after_sec=MODERATION_FREEZE_SEC,
    )


def _generate_question_variants(question: str, count: int) -> List[str]:
    if count <= 1:
        return [question]
    prompt = (
        f"Перефразируй вопрос пользователя ровно {count} разными способами для поиска в базе знаний.\n"
        f"Верни ровно {count} строк — по одной перефразе на строку, без нумерации и пояснений.\n\n"
        f"Вопрос:\n{question}"
    )
    variants: List[str] = []
    try:
        res = llm.invoke([HumanMessage(content=prompt)])
        raw = str(getattr(res, "content", "") or "").strip()
        for line in raw.splitlines():
            line = line.strip().lstrip("0123456789.-) ").strip()
            if line and line not in variants:
                variants.append(line)
    except Exception:
        pass
    if question not in variants:
        variants.insert(0, question)
    while len(variants) < count:
        variants.append(question)
    return variants[:count]


def _retrieve_top_docs(
    rag_query: str,
    rerank_question: str,
    user_filter: Optional[Dict[str, Any]],
    rag_db: Optional[str],
) -> Tuple[List[Dict[str, Any]], List[Any], List[Any], Any]:
    rag_labels = resolve_rag_db_labels_for_read(rag_db)
    raw_results = vectorstore.similarity_search_with_score(
        embed_query(rag_query),
        k=app_config.retrieval_k,
        filter=build_combined_filter(user_filter, rag_labels),
    )
    if app_config.retrieval_score_threshold > 0:
        docs_only = [
            doc for doc, score in raw_results if score >= app_config.retrieval_score_threshold
        ]
    else:
        docs_only = [doc for doc, score in raw_results]

    if app_config.enable_reranking and docs_only:
        reranked = semantic_rerank(rerank_question, docs_only)
        filtered = [d for d in reranked if d["score"] >= app_config.rerank_score_threshold]
        top_docs = filtered[: app_config.rerank_top_n]
    else:
        top_docs = [
            {"doc": doc, "score": score}
            for doc, score in raw_results[: app_config.rerank_top_n]
        ]
    return top_docs, raw_results, docs_only, rag_labels


def _build_context_from_top_docs(
    top_docs: List[Dict[str, Any]], extra_ctx: str
) -> Tuple[str, List[Dict[str, Any]]]:
    expanded: List[str] = []
    for d in top_docs:
        expanded.extend(get_neighbor_chunks(d["doc"], app_config.neighbor_chunks))
    context = "\n\n".join(expanded)
    if extra_ctx:
        context = (
            context + ("\n\n" if context else "") + f"[EXTERNAL_CONTEXT]\n{extra_ctx[:6000]}"
        )
    used_docs = [
        {
            "id": d["doc"].metadata.get("id", "unknown"),
            "content_snippet": d["doc"].page_content[:200],
            "relevance_score": round(d["score"] * 100, 2),
        }
        for d in top_docs
    ]
    return context, used_docs


def _has_meaningful_context(top_docs: List[Dict[str, Any]], extra_ctx: str) -> bool:
    if extra_ctx.strip():
        return True
    return bool(top_docs)


def _invoke_chat_llm(question: str, history: List[Dict[str, Any]], context: str) -> str:
    base_prompt = load_prompt() or "Ты — полезный помощник."
    system_prompt = f"""{base_prompt}

    📋 ЖЁСТКИЕ ПРАВИЛА (обязательные):
    1. Отвечай только на последний вопрос пользователя.
    2. Используй только факты из блока КОНТЕКСТ.
    3. Если в КОНТЕКСТЕ нет нужных данных — прямо скажи: "Не нашёл данных по вопросу. Уточните формулировку."
    4. Не выдумывай детали, названия, шаги, даты, проценты, ссылки, команды.
    5. Не ссылайся на "контекст", "документы", "базу знаний", "RAG".
    6. Не используй markdown-форматирование (**, __, #, списки с маркерами и т.п.).

    🔍 КОНТЕКСТ:
    {context}

    💬 ОТВЕТ:"""

    messages = [SystemMessage(content=system_prompt)]
    for h in history[-app_config.max_history_messages :]:
        messages.append(HumanMessage(content=h["q"]))
        messages.append(AIMessage(content=h["a"]))
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages).content
    text = str(response or "").strip()
    if not text:
        raise_api_error(502, "empty_llm_response", "Модель вернула пустой ответ.")
    return text


def _chat_response_payload(
    session_id: str, answer: str, answers: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    feedback = app_sqlite.chat_feedback_get_latest(session_id)
    payload: Dict[str, Any] = {
        "session_id": session_id,
        "answer": answer,
        "feedback": feedback,
    }
    if answers is not None:
        payload["answers"] = answers
    return payload


@app.post("/chat", dependencies=[Depends(verify_actor)])
@timed_function("chat")
def chat(request: Request, req: ChatRequest):
    _bind_actor_ctx_from_request(request)
    t0 = time.time()
    question = (req.question or "").strip()
    if not question:
        raise_api_error(400, "empty_question", "Поле question обязательно.")

    session_id = req.session_id or str(uuid.uuid4())
    history = get_memory(session_id)
    extra_ctx = (req.extra_context or "").strip()

    mod_early = _moderation_before_chat(session_id, question, history)
    if mod_early:
        history.append({"q": question, "a": mod_early["answer"]})
        save_memory(session_id, history)
        app_log("chat", "moderation_reply", session_id=session_id, q=question)
        return _chat_response_payload(session_id, mod_early["answer"])

    variant_queries = _generate_question_variants(question, req.variants)
    answers_out: List[Dict[str, Any]] = []
    last_rag_query = ""
    last_raw_count = 0
    last_used_docs: List[Dict[str, Any]] = []
    rag_labels_log: Any = None

    for idx, vq in enumerate(variant_queries, start=1):
        rag_query = rewrite_query_with_context(vq, history)
        last_rag_query = rag_query
        top_docs, raw_results, docs_only, rag_labels = _retrieve_top_docs(
            rag_query, question, req.filter, req.rag_db
        )
        rag_labels_log = rag_labels
        last_raw_count = len(raw_results)

        if not _has_meaningful_context(top_docs, extra_ctx):
            raise_api_error(
                422,
                "no_rag_context",
                "Не найдены данные для ответа по этому вопросу.",
            )

        context, used_docs = _build_context_from_top_docs(top_docs, extra_ctx)
        last_used_docs = used_docs
        ans = _invoke_chat_llm(question, history, context)
        answers_out.append(
            {"variant": idx, "query_used": vq, "rag_query": rag_query, "answer": ans}
        )

    primary = answers_out[0]["answer"]
    history.append({"q": question, "a": primary})
    save_memory(session_id, history)

    elapsed_ms = int((time.time() - t0) * 1000)
    log_event(
        {
            "kind": "chat",
            "session_id": session_id,
            "q": question,
            "a": primary,
            "variants": req.variants,
            "answers": answers_out,
            "rag_rewritten_query": last_rag_query,
            "retrieval_raw_count": last_raw_count,
            "top_docs_count": len(last_used_docs),
            "has_extra_context": bool(extra_ctx),
            "extra_context_len": len(extra_ctx),
            "used_docs": last_used_docs,
            "filter": req.filter,
            "rag_db": rag_labels_log[0]
            if rag_labels_log and len(rag_labels_log) == 1
            else rag_labels_log,
            "duration_ms": elapsed_ms,
            "time": time.time(),
        }
    )

    return _chat_response_payload(
        session_id,
        primary,
        answers_out if req.variants > 1 else None,
    )


@app.post("/chat/feedback", dependencies=[Depends(verify_actor)])
def chat_feedback(request: Request, body: ChatFeedbackBody):
    _bind_actor_ctx_from_request(request)
    session_id = (body.session_id or "").strip()
    if not session_id:
        raise_api_error(400, "empty_session_id", "Поле session_id обязательно.")
    if not app_sqlite.session_memory_exists(session_id, MEMORY_DIR):
        raise_api_error(404, "session_not_found", "Сессия чата не найдена.")

    lab = api_key_label_ctx.get()
    app_sqlite.chat_feedback_add(
        session_id,
        body.helpful,
        str(lab).strip() if lab else None,
    )
    app_log(
        "chat_feedback",
        "rated",
        session_id=session_id,
        helpful=body.helpful,
    )
    return {
        "ok": True,
        "session_id": session_id,
        "feedback": body.helpful,
    }


def _chat_knowledge_qa_impl(request: Request, body: SupportKnowledgeBody) -> Dict[str, Any]:
    _bind_actor_ctx_from_request(request)
    q = (body.question or "").strip()
    a = (body.answer or "").strip()
    if not q or not a:
        raise_api_error(400, "empty_qa", "Поля question и answer обязательны.")

    meta = dict(body.metadata or {})
    meta["source"] = "support_api"
    if body.ticket_id:
        meta["ticket_id"] = str(body.ticket_id).strip()
    lab = getattr(request.state, "actor_label", None)
    if lab:
        meta["created_by"] = str(lab).strip()

    wdb = resolve_rag_db_for_write(body.rag_db)
    out = _queue_qa_pending_or_direct(
        request, q, a, meta, wdb, source="support_api", ticket_id=body.ticket_id
    )
    app_log(
        "support_knowledge",
        out.get("status", "unknown"),
        pending_id=out.get("pending_id"),
        job_id=out.get("job_id"),
        ticket_id=body.ticket_id,
        rag_db=wdb,
    )
    return out


@app.post("/chat/knowledge/qa", dependencies=[Depends(verify_actor)])
def chat_knowledge_qa(request: Request, body: SupportKnowledgeBody):
    return _chat_knowledge_qa_impl(request, body)


@app.post("/api/v1/chat/knowledge/qa", dependencies=[Depends(verify_actor)])
def api_v1_chat_knowledge_qa(request: Request, body: SupportKnowledgeBody):
    return _chat_knowledge_qa_impl(request, body)

@app.get("/chat/list", dependencies=[Depends(verify_actor)])
def chat_list(request: Request):
    """Возвращает список всех существующих чатов"""
    _bind_actor_ctx_from_request(request)
    if not os.path.exists(MEMORY_DIR):
        return []
    
    chats = []
    for filename in os.listdir(MEMORY_DIR):
        if filename.endswith(".json"):
            session_id = filename.replace(".json", "")
            path = os.path.join(MEMORY_DIR, filename)
            
            try:
                with open(path, "r", encoding="utf-8") as f:
                    history = json.load(f)
                first_message = history[0]["q"] if history else "Новый чат"
                chats.append({
                    "id": session_id,
                    "title": first_message[:40] + ("..." if len(first_message) > 60 else ""),
                    "last_used": os.path.getmtime(path),
                    "feedback": app_sqlite.chat_feedback_get_latest(session_id),
                })
            except:
                continue
    
    # Сортируем по времени последнего использования (новые сверху)
    chats.sort(key=lambda x: x["last_used"], reverse=True)
    return chats

@app.post("/chat/create", dependencies=[Depends(verify_actor)])
def chat_create(request: Request):
    _bind_actor_ctx_from_request(request)
    session_id = str(uuid.uuid4())
    save_memory(session_id, [])
    return {"id": session_id, "status": "created"}

# ================= MONGO =================

@app.post("/mongo/list", dependencies=[Depends(verify_actor)])
def mongo_list(request: Request, p: MongoPage):
    _bind_actor_ctx_from_request(request)
    col = get_mongo()
    docs = list(col.find().skip(p.skip).limit(p.limit))
    for d in docs:
        answer = d.get("helper", {}).get("answers", [])
        if answer:
            answer = answer[0].get("content")
        d["_id"] = str(d["_id"])
        d["question"] = str(d.get("message", {}).get("content", "")).strip()
        d["answer"] = str(answer or "").strip()
    return docs

@app.post("/rag/add_from_mongo", dependencies=[Depends(verify_actor)])
def rag_add_from_mongo(request: Request, p: MongoPage):
    _bind_actor_ctx_from_request(request)
    wdb = resolve_rag_db_for_write(p.rag_db)
    job_id = enqueue_rag_job(
        "mongo_import",
        {"skip": p.skip, "limit": p.limit, "rag_db": wdb},
    )
    return {
        "status": "queued",
        "job_id": job_id,
        "message": "Импорт из Mongo поставлен в очередь",
    }

# ================= AUTH HTTP =================

@app.post("/auth/login")
def auth_login(body: LoginBody):
    login = (body.login or "").strip()
    if not login:
        raise HTTPException(400, "Укажите логин")
    pw = body.password or ""
    apw = ADMIN_PASSWORD or ""
    if ADMIN_LOGIN and login == ADMIN_LOGIN:
        if not apw:
            raise HTTPException(503, "ADMIN_PASSWORD не задан в окружении")
        if not hmac.compare_digest(apw.encode("utf-8"), pw.encode("utf-8")):
            raise HTTPException(401, "Неверный логин или пароль")
        token = _issue_jwt(ADMIN_LOGIN, "admin")
        return {"token": token, "is_admin": True, "login": ADMIN_LOGIN}
    if app_sqlite.panel_user_verify_password(login, pw):
        token = _issue_jwt(login, "user")
        return {"token": token, "is_admin": False, "login": login}
    raise HTTPException(401, "Неверный логин или пароль")


@app.get("/auth/check")
def auth_check(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
):
    payload = _try_decode_jwt(authorization)
    if payload:
        login = str(payload.get("sub") or "").strip()
        role = str(payload.get("role") or "")
        is_admin = bool(ADMIN_LOGIN and login == ADMIN_LOGIN and role == "admin")
        return {
            "ok": True,
            "auth": "bearer",
            "user": login,
            "is_admin": is_admin,
            "master": False,
            "key_id": None,
        }
    if x_api_key:
        try:
            _label, kid = _authenticate_key(x_api_key)
        except HTTPException:
            return {"ok": False}
        return {
            "ok": True,
            "auth": "api_key",
            "master": False,
            "key_id": kid,
            "is_admin": False,
            "user": None,
        }
    return {"ok": False}


@app.get("/panel/users", dependencies=[Depends(verify_admin)])
def panel_users_list(request: Request):
    _bind_actor_ctx_from_request(request)
    return {"users": app_sqlite.panel_user_list()}


@app.post("/panel/users", dependencies=[Depends(verify_admin)])
def panel_users_create(request: Request, body: PanelUserCreateBody):
    _bind_actor_ctx_from_request(request)
    login = (body.login or "").strip()
    if ADMIN_LOGIN and login == ADMIN_LOGIN:
        raise HTTPException(
            400,
            "Пользователь с логином администратора из окружения создаётся только через ADMIN_LOGIN/ADMIN_PASSWORD",
        )
    try:
        uid = app_sqlite.panel_user_create(login, body.password)
    except ValueError as e:
        raise HTTPException(400, str(e))
    app_log("panel_user", "created", login=login, user_id=uid)
    return {"ok": True, "id": uid}


@app.delete("/panel/users/{login}", dependencies=[Depends(verify_admin)])
def panel_users_delete(request: Request, login: str):
    _bind_actor_ctx_from_request(request)
    login = (login or "").strip()
    if ADMIN_LOGIN and login == ADMIN_LOGIN:
        raise HTTPException(400, "Нельзя удалить учётную запись администратора из окружения")
    if not app_sqlite.panel_user_delete(login):
        raise HTTPException(404, "Пользователь не найден")
    app_log("panel_user", "deleted", login=login)
    return {"ok": True}

# ================= GOOGLE =================

@app.post("/rag/add_from_url", dependencies=[Depends(verify_actor)])
def rag_add_from_url(request: Request, data: dict = Body(...)):
    _bind_actor_ctx_from_request(request)
    url = data.get("url")
    if not url:
        raise HTTPException(400, "url is required")
    wdb = resolve_rag_db_for_write(data.get("rag_db"))
    job_id = enqueue_rag_job(
        "google_url",
        {"url": url, "rag_db": wdb},
    )
    return {
        "status": "queued",
        "job_id": job_id,
        "message": "Загрузка по ссылке поставлена в очередь",
    }

# ================= RAG =================

@app.post("/rag/add", dependencies=[Depends(verify_actor)])
@timed_function("rag_add")
def rag_add(request: Request, r: RAGAdd):
    _bind_actor_ctx_from_request(request)
    payload = r.model_dump(exclude_none=True)
    payload["rag_db"] = resolve_rag_db_for_write(r.rag_db)
    job_id = enqueue_rag_job("rag_add", payload)
    return {
        "status": "queued",
        "job_id": job_id,
        "message": "Добавление текста поставлено в очередь",
    }

@app.post("/rag/add_qa", dependencies=[Depends(verify_actor)])
@timed_function("rag_add_qa")
def rag_add_qa(request: Request, r: RAGAdd):
    _bind_actor_ctx_from_request(request)
    wdb = resolve_rag_db_for_write(r.rag_db)
    meta = dict(r.metadata or {})
    if _requires_qa_panel_approval(request):
        q, a = _parse_qa_text(r.text)
        if not q or not a:
            raise_api_error(
                400,
                "invalid_qa_text",
                "Для API ожидается текст в формате «Q: вопрос\\nA: ответ».",
            )
        src = str(meta.get("source") or "api_rag_add_qa").strip()
        return _queue_qa_pending_or_direct(request, q, a, meta, wdb, source=src)
    payload = r.model_dump(exclude_none=True)
    payload["rag_db"] = wdb
    job_id = enqueue_rag_job("rag_add_qa", payload)
    return {
        "status": "queued",
        "job_id": job_id,
        "message": "Добавление Q/A поставлено в очередь",
    }

@app.post("/rag/upload", dependencies=[Depends(verify_actor), Depends(bind_actor_context)])
@timed_function("upload_file")
async def upload_file(
    file: UploadFile = File(...),
    rag_db: Optional[str] = Form(None),
):
    os.makedirs(QUEUE_UPLOAD_DIR, exist_ok=True)
    job_id = str(uuid.uuid4())
    safe_name = os.path.basename(file.filename or "upload.bin")
    dest = os.path.join(QUEUE_UPLOAD_DIR, f"{job_id}_{safe_name}")
    body = await file.read()
    with open(dest, "wb") as f:
        f.write(body)
    wdb = resolve_rag_db_for_write(rag_db)
    qid = enqueue_rag_job(
        "upload_file",
        {"path": dest, "filename": file.filename or safe_name, "rag_db": wdb},
        job_id=job_id,
    )
    return {
        "status": "queued",
        "job_id": qid,
        "message": "Файл поставлен в очередь на индексацию",
    }

@app.post("/rag/delete", dependencies=[Depends(verify_actor)])
@timed_function("rag_delete")
def rag_delete(request: Request, ids: List[str]):
    _bind_actor_ctx_from_request(request)
    parent_ids: List[str] = []
    if ids:
        try:
            pts = qdrant_client.retrieve(
                collection_name=COLLECTION_NAME,
                ids=ids,
                with_payload=True,
                with_vectors=False,
            )
            for p in pts:
                pid = (p.payload or {}).get("metadata", {}).get("parent_id")
                if pid:
                    parent_ids.append(str(pid))
        except Exception:
            pass
    vectorstore.delete(ids=ids)
    for pid in sorted(set(parent_ids)):
        if not _has_parent_chunks(pid, None):
            app_sqlite.auto_refresh_delete_by_parent(pid)
    app_log(
        "rag",
        "delete_points",
        count=len(ids),
        ids_preview=[str(x)[:48] for x in ids[:20]],
    )
    return {"deleted": ids}

@app.delete("/rag/delete_document/{doc_id}", dependencies=[Depends(verify_actor)])
def delete_document(request: Request, doc_id: str):
    _bind_actor_ctx_from_request(request)
    rag_labels = resolve_rag_db_labels_for_read(None)
    must_dm: List[Any] = [
        FieldCondition(key="metadata.parent_id", match=MatchValue(value=doc_id))
    ]
    must_dm.extend(_rag_db_names_to_must_clauses(rag_labels))
    scroll_filter = Filter(must=must_dm)

    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=scroll_filter,
        limit=10000
    )
    ids_to_delete = [
        p.id for p in points
        if p.payload.get("metadata", {}).get("parent_id") == doc_id
    ]
    vectorstore.delete(ids=ids_to_delete)
    app_sqlite.auto_refresh_delete_by_parent(doc_id)
    app_log("rag", "delete_document", doc_id=doc_id, deleted_chunks=len(ids_to_delete))
    return {"deleted_chunks": len(ids_to_delete)}

@app.put("/rag/update", dependencies=[Depends(verify_actor)])
@timed_function("rag_update")
def rag_update(request: Request, r: RAGUpdate):
    _bind_actor_ctx_from_request(request)
    # 🔹 1. удалить старые чанки
    rag_labels = resolve_rag_db_labels_for_read(None)
    must_ru: List[Any] = [
        FieldCondition(key="metadata.parent_id", match=MatchValue(value=r.id))
    ]
    must_ru.extend(_rag_db_names_to_must_clauses(rag_labels))
    scroll_filter = Filter(must=must_ru)
    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=scroll_filter,
        limit=10000
    )
    ids_to_delete = [
        p.id for p in points
        if p.payload.get("metadata", {}).get("parent_id") == r.id
    ]
    if ids_to_delete:
        vectorstore.delete(ids=ids_to_delete)
    # 🔹 2. добавить новые
    chunks = text_splitter.split_text(r.text)
    texts = []
    ids = []
    metas = []
    for chunk in chunks:
        chunk_id = str(uuid.uuid4())
        texts.append(embed_doc(chunk))
        ids.append(chunk_id)
        metas.append({
            "id": chunk_id,
            "parent_id": r.id,
            **r.metadata
        })
    vectorstore.add_texts(
        texts,
        metadatas=metas,
        ids=ids
    )
    app_log(
        "rag",
        "update_document",
        doc_id=r.id,
        removed_old_chunks=len(ids_to_delete),
        new_chunks=len(chunks),
    )
    return {
        "updated": r.id,
        "chunks": len(chunks)
    }

@app.post("/rag/search", dependencies=[Depends(verify_actor)])
@timed_function("rag_search")
def rag_search(request: Request, r: RAGSearch):
    """
    Поиск с учётом конфигурации: retrieval → optional filter → rerank → optional filter → limit
    """
    _bind_actor_ctx_from_request(request)
    t0 = time.time()
    rag_labels = resolve_rag_db_labels_for_read(r.rag_db)
    # 🔹 1. Retrieval (берём кандидатов)
    initial_results = vectorstore.similarity_search_with_score(
        embed_query(r.query),
        k=app_config.retrieval_k,
        filter=build_combined_filter(r.filter, rag_labels),
    )
    if not initial_results:
        app_log(
            "rag",
            "search",
            query_preview=(r.query or "")[:400],
            metadata_filter=r.filter,
            rag_db=rag_labels[0] if rag_labels and len(rag_labels) == 1 else rag_labels,
            result_count=0,
            stage="no_initial_hits",
            duration_ms=int((time.time() - t0) * 1000),
        )
        return []
    # 🔹 2. Извлекаем документы из кортежей (doc, score)
    docs_with_scores = [(doc, score) for doc, score in initial_results]
    # 🔹 2.1. Опциональная фильтрация по embedding score ДО reranking
    if app_config.retrieval_score_threshold > 0:
        docs_with_scores = [
            (doc, score) for doc, score in docs_with_scores
            if score >= app_config.retrieval_score_threshold
        ]
    if not docs_with_scores:
        app_log(
            "rag",
            "search",
            query_preview=(r.query or "")[:400],
            metadata_filter=r.filter,
            rag_db=rag_labels[0] if rag_labels and len(rag_labels) == 1 else rag_labels,
            result_count=0,
            stage="threshold_filtered_all",
            duration_ms=int((time.time() - t0) * 1000),
        )
        return []
    initial_docs = [doc for doc, score in docs_with_scores]
    # 🔹 3. Semantic reranking (если включено)
    if app_config.enable_reranking and initial_docs:
        pairs = [[r.query, doc.page_content] for doc in initial_docs]
        rerank_scores = rerank_batched(pairs)
        # Связываем документы с новыми скорам от reranker'а
        reranked = list(zip(initial_docs, rerank_scores))
        # Сортируем по убыванию релевантности
        reranked.sort(key=lambda x: x[1], reverse=True)
        # 🔹 3.1. Опциональная фильтрация ПОСЛЕ reranking
        if app_config.rerank_score_threshold > 0:
            reranked = [
                (doc, score) for doc, score in reranked
                if score >= app_config.rerank_score_threshold
            ]
        # 🔹 3.2. Берём топ-N после reranking
        top_results = reranked[:app_config.rerank_top_n]
    else:
        # Без reranking: сортируем по original embedding score и берём топ
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)
        top_results = docs_with_scores[:app_config.rerank_top_n]
    # 🔹 4. Формируем ответ
    results = []
    for doc, score in top_results:
        results.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": round(float(score) * 100, 2),  # конвертим в проценты для фронтенда
            "parent_id": doc.metadata.get("parent_id")  # удобно для удаления по документу
        })

    app_log(
        "rag",
        "search",
        query_preview=(r.query or "")[:400],
        metadata_filter=r.filter,
        rag_db=rag_labels[0] if rag_labels and len(rag_labels) == 1 else rag_labels,
        result_count=len(results),
        initial_hits=len(initial_results),
        reranking=app_config.enable_reranking,
        duration_ms=int((time.time() - t0) * 1000),
    )
    return results

@app.get("/rag/queue", dependencies=[Depends(verify_actor)])
def rag_queue_get(request: Request, page: int = 1, limit: int = 25):
    _bind_actor_ctx_from_request(request)
    jobs = get_rag_jobs_list()
    total = len(jobs)
    lim = max(1, min(limit, 100))
    pg = max(1, page)
    start = (pg - 1) * lim
    slice_jobs = jobs[start : start + lim]
    pages = max(1, (total + lim - 1) // lim) if total else 1
    return {
        "jobs": slice_jobs,
        "total": total,
        "page": pg,
        "limit": lim,
        "pages": pages,
    }


@app.get("/rag/pending-qa/count", dependencies=[Depends(verify_actor)])
def rag_pending_qa_count(request: Request, status: str = "pending"):
    _bind_actor_ctx_from_request(request)
    _require_panel_for_qa_moderation(request)
    st = (status or "pending").strip() or "pending"
    return {"count": app_sqlite.qa_pending_count(st), "status": st}


@app.get("/rag/pending-qa", dependencies=[Depends(verify_actor)])
def rag_pending_qa_list(
    request: Request,
    status: str = "pending",
    page: int = 1,
    limit: int = 20,
):
    _bind_actor_ctx_from_request(request)
    _require_panel_for_qa_moderation(request)
    st = (status or "pending").strip() or "pending"
    items, total = app_sqlite.qa_pending_list(st, page=page, limit=limit)
    lim = max(1, min(limit, 100))
    pg = max(1, page)
    pages = max(1, (total + lim - 1) // lim) if total else 1
    return {
        "items": items,
        "total": total,
        "page": pg,
        "limit": lim,
        "pages": pages,
        "status": st,
    }


@app.post("/rag/pending-qa/{pending_id}/approve", dependencies=[Depends(verify_actor)])
def rag_pending_qa_approve(
    request: Request,
    pending_id: str,
    body: Optional[PendingQaApproveBody] = None,
):
    _bind_actor_ctx_from_request(request)
    _require_panel_for_qa_moderation(request)
    row = app_sqlite.qa_pending_get(pending_id)
    if not row or row.get("status") != "pending":
        raise HTTPException(404, "Запись не найдена или уже обработана")

    body = body or PendingQaApproveBody()
    q = (body.question or row["question"] or "").strip()
    a = (body.answer or row["answer"] or "").strip()
    if not q or not a:
        raise_api_error(400, "empty_qa", "Вопрос и ответ не могут быть пустыми.")

    meta = dict(row.get("metadata") or {})
    meta["approved_by"] = getattr(request.state, "actor_label", None) or api_key_label_ctx.get()
    meta["pending_id"] = pending_id
    wdb = resolve_rag_db_for_write(row.get("rag_db"))
    text = f"Q: {q}\nA: {a}"
    job_id = enqueue_rag_job(
        "rag_add_qa",
        {"text": text, "metadata": meta, "rag_db": wdb},
    )
    reviewer = getattr(request.state, "actor_label", None) or api_key_label_ctx.get()
    if not app_sqlite.qa_pending_set_status(
        pending_id,
        "approved",
        reviewed_by=str(reviewer).strip() if reviewer else None,
        job_id=job_id,
        question=q,
        answer=a,
    ):
        raise HTTPException(409, "Запись уже обработана")
    app_log("qa_pending", "approved", pending_id=pending_id, job_id=job_id)
    return {
        "ok": True,
        "pending_id": pending_id,
        "job_id": job_id,
        "status": "approved",
        "message": "Пара Q/A подтверждена и поставлена в очередь индексации",
    }


@app.post("/rag/pending-qa/{pending_id}/reject", dependencies=[Depends(verify_actor)])
def rag_pending_qa_reject(request: Request, pending_id: str):
    _bind_actor_ctx_from_request(request)
    _require_panel_for_qa_moderation(request)
    reviewer = getattr(request.state, "actor_label", None) or api_key_label_ctx.get()
    if not app_sqlite.qa_pending_set_status(
        pending_id,
        "rejected",
        reviewed_by=str(reviewer).strip() if reviewer else None,
    ):
        raise HTTPException(404, "Запись не найдена или уже обработана")
    app_log("qa_pending", "rejected", pending_id=pending_id)
    return {"ok": True, "pending_id": pending_id, "status": "rejected"}


@app.delete("/rag/queue/{job_id}", dependencies=[Depends(verify_actor)])
def rag_queue_delete(request: Request, job_id: str):
    _bind_actor_ctx_from_request(request)
    if cancel_rag_job(job_id):
        return {"status": "cancelled", "job_id": job_id}
    raise HTTPException(404, "Задача не найдена или уже не в статусе ожидания")


@app.post("/rag/queue/{job_id}/retry", dependencies=[Depends(verify_actor)])
def rag_queue_retry_endpoint(request: Request, job_id: str):
    _bind_actor_ctx_from_request(request)
    if retry_rag_job(job_id):
        return {"status": "requeued", "job_id": job_id}
    raise HTTPException(400, "Повтор доступен только для задач со статусом failed")

@app.get("/rag/count", dependencies=[Depends(verify_actor)])
def rag_count(request: Request, rag_db: Optional[str] = None):
    _bind_actor_ctx_from_request(request)
    rag_labels = resolve_rag_db_labels_for_read(rag_db)
    count_filter = build_rag_metadata_filter(rag_labels)
    count = qdrant_client.count(
        collection_name=COLLECTION_NAME,
        count_filter=count_filter,
        exact=True,
    )
    return {"count": count.count}

@app.get("/rag/databases", dependencies=[Depends(verify_actor)])
def rag_databases_get(request: Request):
    _bind_actor_ctx_from_request(request)
    return {"databases": load_rag_databases()}


@app.post("/rag/databases", dependencies=[Depends(verify_actor)])
def rag_databases_post(request: Request, body: RagDbRegister):
    _bind_actor_ctx_from_request(request)
    name = sanitize_rag_db_name(body.name)
    dbs = load_rag_databases()
    if name not in dbs:
        dbs.append(name)
        save_rag_databases(dbs)
    app_log("rag_db", "registered", name=name)
    return {"databases": dbs}


@app.delete("/rag/databases/{name:path}", dependencies=[Depends(verify_actor)])
def rag_databases_delete(request: Request, name: str):
    _bind_actor_ctx_from_request(request)
    name = sanitize_rag_db_name(name)
    dbs = [x for x in load_rag_databases() if x != name]
    save_rag_databases(dbs)
    app_log("rag_db", "unregistered", name=name)
    return {"databases": dbs}


@app.get("/rag/list", dependencies=[Depends(verify_actor)])
def rag_list(
    request: Request,
    limit: int = 30,
    offset: Optional[str] = None,
    source: Optional[str] = None,
    rag_db: Optional[str] = None,
):
    _bind_actor_ctx_from_request(request)
    must: List[Any] = []
    if source and source.strip():
        source_lower = source.strip().lower()
        must.append(
            FieldCondition(
                key="metadata.source",
                match=MatchText(text=source_lower),
            )
        )
    rag_labels = resolve_rag_db_labels_for_read(rag_db)
    must.extend(_rag_db_names_to_must_clauses(rag_labels))
    scroll_filter = Filter(must=must) if must else None
    points, next_offset = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        limit=limit,
        offset=offset,
        scroll_filter=scroll_filter,
        with_payload=True,
        with_vectors=False
    )
    result = []
    for point in points:
        payload = point.payload or {}
        result.append({
            "id": str(point.id),
            "content": payload.get("page_content") or payload.get("text") or "",
            "metadata": payload.get("metadata", {})
        })
    return {
        "items": result,
        "next_offset": next_offset
    }


@app.get("/auto-refresh", dependencies=[Depends(verify_admin)])
def auto_refresh_list(request: Request):
    _bind_actor_ctx_from_request(request)
    return {"items": app_sqlite.auto_refresh_list()}


@app.put("/auto-refresh/{source_id}", dependencies=[Depends(verify_admin)])
def auto_refresh_update(request: Request, source_id: str, body: AutoRefreshUpdateBody):
    _bind_actor_ctx_from_request(request)
    ok = app_sqlite.auto_refresh_update(
        source_id,
        enabled=body.enabled,
        interval_sec=body.interval_sec,
    )
    if not ok:
        raise HTTPException(404, "Источник автообновления не найден")
    return {"ok": True}


@app.post("/auto-refresh/{source_id}/refresh", dependencies=[Depends(verify_admin)])
def auto_refresh_refresh_now(request: Request, source_id: str):
    _bind_actor_ctx_from_request(request)
    items = [x for x in app_sqlite.auto_refresh_list() if x["id"] == source_id]
    if not items:
        raise HTTPException(404, "Источник автообновления не найден")
    src = items[0]
    deleted = _delete_parent_chunks_for_rag_db(src["parent_id"], src.get("rag_db"))
    result = _sync_google_url(src["url"], src.get("rag_db"), parent_id=src["parent_id"])
    if result.get("error"):
        app_sqlite.auto_refresh_mark_checked(source_id, error=str(result.get("error")))
        raise HTTPException(400, str(result.get("error")))
    app_sqlite.auto_refresh_mark_checked(
        source_id,
        content_hash=str(result.get("content_hash") or ""),
        updated=True,
        error=None,
    )
    return {"ok": True, "deleted_chunks": deleted, "result": result}


@app.delete("/auto-refresh/{source_id}", dependencies=[Depends(verify_admin)])
def auto_refresh_delete(request: Request, source_id: str):
    _bind_actor_ctx_from_request(request)
    if not app_sqlite.auto_refresh_delete(source_id):
        raise HTTPException(404, "Источник автообновления не найден")
    return {"ok": True}

# ================= CONFIG ENDPOINTS =================

@app.get("/config", dependencies=[Depends(verify_actor)])
def get_full_config(request: Request):
    """Возвращает полную конфигурацию"""
    _bind_actor_ctx_from_request(request)
    return load_config().model_dump()

@app.post("/config", dependencies=[Depends(verify_actor)])
def update_full_config(request: Request, cfg: RAGConfig):
    """Сохраняет и применяет новую конфигурацию"""
    _bind_actor_ctx_from_request(request)
    save_config(cfg)
    apply_config(cfg)
    app_log("config", "updated", config=cfg.model_dump())
    return {"status": "ok", "message": "Конфигурация применена", "config": cfg.model_dump()}

@app.post("/config/reset", dependencies=[Depends(verify_actor)])
def reset_config(request: Request):
    """Сбрасывает конфиг к значениям по умолчанию"""
    _bind_actor_ctx_from_request(request)
    default = RAGConfig()
    save_config(default)
    apply_config(default)
    app_log("config", "reset", config=default.model_dump())
    return {"status": "ok", "message": "Конфигурация сброшена", "config": default.model_dump()}

# ================= PROMPT =================

@app.get(
    "/prompt",
    response_class=PlainTextResponse,
    dependencies=[Depends(verify_actor)],
)
def get_prompt(request: Request):
    """Возвращает текущий системный промпт как text/plain (без JSON-кавычек)."""
    _bind_actor_ctx_from_request(request)
    return load_prompt()


@app.post("/prompt", dependencies=[Depends(verify_actor)])
def set_prompt(request: Request, body: str = Body(..., media_type="text/plain")):
    """Сохраняет новый системный промпт (принимает plain text)"""
    _bind_actor_ctx_from_request(request)
    save_prompt(body)
    app_log("prompt", "saved", char_count=len(body or ""))
    return {"status": "ok", "message": "Промпт успешно сохранён"}

# ================= MEMORY =================

@app.get("/memory/{session_id}", dependencies=[Depends(verify_actor)])
def get_chat_memory(request: Request, session_id: str):
    _bind_actor_ctx_from_request(request)
    return get_memory(session_id)

@app.delete("/memory/{session_id}", dependencies=[Depends(verify_actor)])
def delete_chat_memory(request: Request, session_id: str):
    _bind_actor_ctx_from_request(request)
    path = f"{MEMORY_DIR}/{session_id}.json"
    existed = os.path.exists(path)
    if existed:
        os.remove(path)
    app_log("memory", "session_deleted", session_id=session_id, file_existed=existed)
    return {"status": "deleted"}

# ================= LOGS =================

@app.get("/logs", dependencies=[Depends(verify_actor)])
def logs_list(
    request: Request,
    page: int = 1,
    limit: int = 50,
    kind: Optional[str] = None,
):
    _bind_actor_ctx_from_request(request)
    lim = max(1, min(limit, 200))
    pg = max(1, page)
    items, total = app_sqlite.list_logs_paginated(page=pg, limit=lim, kind=kind)
    pages = max(1, (total + lim - 1) // lim) if total else 1
    return {
        "items": items,
        "total": total,
        "page": pg,
        "limit": lim,
        "pages": pages,
    }


# ================= API KEYS =================

@app.get("/api/keys", dependencies=[Depends(verify_actor)])
def api_keys_list(request: Request):
    _bind_actor_ctx_from_request(request)
    return {"keys": app_sqlite.api_key_list_meta()}


@app.post("/api/keys", dependencies=[Depends(verify_admin)])
def api_keys_create(request: Request, body: ApiKeyCreateBody):
    _bind_actor_ctx_from_request(request)
    try:
        kid, raw = app_sqlite.api_key_create(body.name, body.rag_databases)
    except ValueError as e:
        raise HTTPException(400, str(e))
    app_log(
        "api_key",
        "created",
        key_id=kid,
        name=body.name.strip(),
        rag_databases=body.rag_databases or [],
    )
    return {
        "id": kid,
        "name": body.name.strip(),
        "key": raw,
        "warning": "Сохраните ключ сейчас — повторно он не отображается.",
    }


@app.put("/api/keys/{key_id}/rag-databases", dependencies=[Depends(verify_actor)])
def api_keys_set_rag_databases(request: Request, key_id: str, body: ApiKeyRagDatabasesBody):
    _bind_actor_ctx_from_request(request)
    try:
        ok = app_sqlite.api_key_set_rag_databases(key_id, body.rag_databases)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not ok:
        raise HTTPException(404, "Ключ не найден")
    app_log(
        "api_key",
        "rag_databases_updated",
        key_id=key_id,
        rag_databases=body.rag_databases,
    )
    return {"ok": True}


@app.delete("/api/keys/{key_id}", dependencies=[Depends(verify_admin)])
def api_keys_delete(request: Request, key_id: str):
    _bind_actor_ctx_from_request(request)
    if not app_sqlite.api_key_delete(key_id):
        raise HTTPException(404, "Ключ не найден")
    app_log("api_key", "deleted", key_id=key_id)
    return {"ok": True}

# ================= HEALTH =================

@app.get("/health")
def health():
    return {"status": "ok"}
