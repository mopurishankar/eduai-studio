import os
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import re
import sys
import time
import math
import json
import hmac
import base64
import shutil
import hashlib
import secrets
import sqlite3
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional
import requests
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
import yt_dlp
from deep_translator import GoogleTranslator

app = FastAPI(title="EduAI Studio API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "eduai.db")
LEGACY_PROGRESS_FILE = os.path.join(BASE_DIR, "user_progress.json")
SECRET_FILE = os.path.join(BASE_DIR, ".jwt_secret")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

JWT_EXPIRE_SECONDS = 7 * 24 * 3600  # 7 days

def load_or_create_secret() -> str:
    env_secret = os.environ.get("EDUAI_JWT_SECRET")
    if env_secret:
        return env_secret
    if os.path.exists(SECRET_FILE):
        with open(SECRET_FILE, "r", encoding="utf-8") as f:
            val = f.read().strip()
            if val:
                return val
    val = secrets.token_hex(32)
    with open(SECRET_FILE, "w", encoding="utf-8") as f:
        f.write(val)
    return val

JWT_SECRET = load_or_create_secret()

# Persistent ChromaDB on disk so PDF embeddings survive server restarts
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
except Exception:
    chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="educational_docs")

# Offline-first embedding model loading (prevents Hugging Face DNS startup crashes)
try:
    os.environ["HF_HUB_OFFLINE"] = "1"
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
except Exception:
    os.environ.pop("HF_HUB_OFFLINE", None)
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"  # Upgrade to "qwen2.5:7b" for sharper explanations & code reviews

# Per-user caches: user_id -> active doc_id, and (doc_id, unit_id, lang_key, per_topic) -> video groups
active_doc_by_user: Dict[int, int] = {}
unit_videos_cache: Dict[str, List[Dict[str, Any]]] = {}
video_context_cache: Dict[str, Dict[str, Any]] = {}

LANGUAGE_NAMES = {
    "en": "English", "te": "Telugu", "hi": "Hindi", "ta": "Tamil",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali",
    "gu": "Gujarati", "es": "Spanish", "fr": "French", "de": "German",
}

ROMAN_MAP = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8}

NOISE_FILENAME_WORDS = {
    "notes", "note", "handwritten", "important", "imp", "questions", "question",
    "answers", "answer", "pdf", "ppt", "pptx", "doc", "docx", "unit", "units",
    "chapter", "chapters", "lecture", "lectures", "slides", "syllabus", "book",
    "qb", "bank", "final", "merged", "copy", "new", "updated", "r22", "r20", "r18",
    "jntuh", "sem", "semester", "mid", "exam", "exams", "study", "material"
}

TOPIC_STOP_WORDS = {
    "and", "the", "for", "with", "from", "into", "that", "this", "what", "how",
    "introduction", "intro", "overview", "basics", "unit", "chapter", "topic",
    "types", "methods", "concepts", "part", "lecture", "tutorial", "explained"
}

DEFAULT_PROGRESS: Dict[str, Any] = {
    "saved_playlists": [],
    "completed_videos": [],
    "completed_topics": [],
    "roadmaps": {},
    "personal_notes": {},
    "study_minutes": 0,
    "last_session": None,
    "updated_at": None,
}

# ---------- SQLite Database Initialization ----------

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS revoked_tokens (
                jti TEXT PRIMARY KEY,
                expires_at INTEGER NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_progress (
                user_id INTEGER PRIMARY KEY,
                data_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                topic TEXT NOT NULL,
                pages_json TEXT NOT NULL,
                units_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.commit()
    finally:
        conn.close()

init_db()

# ---------- Security: Salted PBKDF2 + Standard HS256 JWT ----------

def hash_password(password: str, salt: str = "") -> tuple:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return dk.hex(), salt

def verify_password(password: str, stored_hash: str, salt: str) -> bool:
    computed, _ = hash_password(password, salt)
    return hmac.compare_digest(computed, stored_hash)

def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

def _b64url_decode(val: str) -> bytes:
    return base64.urlsafe_b64decode(val + "=" * (-len(val) % 4))

def create_jwt_token(user_id: int, email: str) -> str:
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    now = int(time.time())
    payload = _b64url_encode(json.dumps({
        "sub": str(user_id),
        "email": email,
        "jti": secrets.token_hex(16),
        "iat": now,
        "exp": now + JWT_EXPIRE_SECONDS,
    }, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"

def decode_jwt_token(token: str) -> Dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid token")
    h, p, s = parts
    expected = _b64url_encode(hmac.new(JWT_SECRET.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(s, expected):
        raise ValueError("Invalid signature")
    payload = json.loads(_b64url_decode(p).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")
    return payload

def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated. Please sign in.")
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_jwt_token(token)
        user_id = int(payload["sub"])
        jti = payload.get("jti", "")
    except Exception:
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please sign in again.")

    conn = get_db()
    try:
        revoked = conn.execute("SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)).fetchone()
        if revoked:
            raise HTTPException(status_code=401, detail="Session logged out. Please sign in again.")
        row = conn.execute("SELECT id, email, full_name, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="User account not found.")
        return {
            "id": row["id"],
            "email": row["email"],
            "full_name": row["full_name"],
            "created_at": row["created_at"],
            "jti": jti,
            "exp": int(payload.get("exp", 0)),
        }
    finally:
        conn.close()

# ---------- Request Models ----------

class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class ChatTurn(BaseModel):
    sender: str
    text: str

class DoubtRequest(BaseModel):
    question: str
    language: str = "en"
    languages: str = "en"
    level: str = "beginner"
    active_unit_id: str = ""
    doc_id: Optional[int] = None
    history: List[ChatTurn] = []

class RoadmapRequest(BaseModel):
    skill: str
    level: str = "beginner"
    language: str = "en"

class YTContextRequest(BaseModel):
    video_input: str
    skill: str = ""
    level: str = "beginner"
    language: str = "en"

class PlaylistImportRequest(BaseModel):
    playlist_url: str = ""
    custom_title: str = ""
    raw_urls: str = ""
    skill: str = ""

class ProgressPayload(BaseModel):
    saved_playlists: List[Dict[str, Any]] = []
    completed_videos: List[str] = []
    completed_topics: List[str] = []
    roadmaps: Dict[str, Any] = {}
    personal_notes: Dict[str, str] = {}
    study_minutes: int = 0
    last_session: Any = None

class RunCodeRequest(BaseModel):
    code_language: str = "python"
    code: str
    stdin: str = ""

class SkillChallengeRequest(BaseModel):
    skill: str
    topic: str = ""
    video_id: str = ""
    code_language: str = "python"
    level: str = "beginner"
    language: str = "en"

class SkillMentorRequest(BaseModel):
    question: str
    skill: str = ""
    topic: str = ""
    video_id: str = ""
    code: str = ""
    code_output: str = ""
    code_language: str = "python"
    level: str = "beginner"
    language: str = "en"
    history: List[ChatTurn] = []

# ---------- Public Endpoints (Frontend + Health + Auth) ----------

@app.get("/")
def serve_frontend():
    frontend_path = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend", "index.html"))
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path, headers={"Referrer-Policy": "strict-origin-when-cross-origin"})
    return {"status": "API running", "hint": "Place index.html inside ../frontend/index.html"}

@app.get("/api/health")
def health_check():
    return {"status": "ok"}

@app.post("/api/auth/register")
def register_user(payload: RegisterRequest):
    full_name = payload.full_name.strip()
    email = payload.email.strip().lower()
    password = payload.password

    if len(full_name) < 2:
        raise HTTPException(status_code=400, detail="Please enter your full name.")
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    pw_hash, salt = hash_password(password)
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db()
    try:
        existing_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        cur = conn.execute(
            "INSERT INTO users (email, full_name, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?)",
            (email, full_name, pw_hash, salt, now_str),
        )
        user_id = cur.lastrowid

        # Automatically migrate legacy user_progress.json into the very first account created
        initial_progress = dict(DEFAULT_PROGRESS)
        if existing_count == 0 and os.path.exists(LEGACY_PROGRESS_FILE):
            try:
                with open(LEGACY_PROGRESS_FILE, "r", encoding="utf-8") as lf:
                    legacy = json.load(lf)
                if isinstance(legacy, dict):
                    initial_progress.update(legacy)
            except Exception:
                pass
        initial_progress["updated_at"] = now_str
        conn.execute(
            "INSERT INTO user_progress (user_id, data_json, updated_at) VALUES (?, ?, ?)",
            (user_id, json.dumps(initial_progress, ensure_ascii=False), now_str),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="An account with this email already exists. Try signing in.")
    finally:
        conn.close()

    token = create_jwt_token(user_id, email)
    return {"token": token, "user": {"id": user_id, "email": email, "full_name": full_name}}

@app.post("/api/auth/login")
def login_user(payload: LoginRequest):
    email = payload.email.strip().lower()
    conn = get_db()
    try:
        row = conn.execute("SELECT id, email, full_name, password_hash, salt FROM users WHERE email = ?", (email,)).fetchone()
    finally:
        conn.close()

    if not row or not verify_password(payload.password, row["password_hash"], row["salt"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_jwt_token(row["id"], row["email"])
    return {"token": token, "user": {"id": row["id"], "email": row["email"], "full_name": row["full_name"]}}

@app.post("/api/auth/logout")
def logout_user(user: Dict[str, Any] = Depends(get_current_user)):
    conn = get_db()
    try:
        conn.execute("INSERT OR IGNORE INTO revoked_tokens (jti, expires_at) VALUES (?, ?)", (user["jti"], user["exp"]))
        conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (int(time.time()),))
        conn.commit()
    finally:
        conn.close()
    return {"status": "logged_out"}

@app.get("/api/auth/me")
def get_me(user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": {"id": user["id"], "email": user["email"], "full_name": user["full_name"]}}

# ---------- Per-User Persistent Progress (SQLite) ----------

@app.get("/api/progress")
def get_progress(user: Dict[str, Any] = Depends(get_current_user)):
    conn = get_db()
    try:
        row = conn.execute("SELECT data_json, updated_at FROM user_progress WHERE user_id = ?", (user["id"],)).fetchone()
    finally:
        conn.close()
    if not row:
        return dict(DEFAULT_PROGRESS)
    try:
        merged = dict(DEFAULT_PROGRESS)
        merged.update(json.loads(row["data_json"]))
        merged["updated_at"] = row["updated_at"]
        return merged
    except Exception:
        return dict(DEFAULT_PROGRESS)

@app.post("/api/progress")
def save_progress(payload: ProgressPayload, user: Dict[str, Any] = Depends(get_current_user)):
    data = payload.model_dump()
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    data["updated_at"] = now_str
    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO user_progress (user_id, data_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET data_json = excluded.data_json, updated_at = excluded.updated_at
            """,
            (user["id"], json.dumps(data, ensure_ascii=False), now_str),
        )
        conn.commit()
    finally:
        conn.close()
    return data

# ---------- Shared AI & YouTube Helpers ----------

def translate_text(text: str, target_lang: str) -> str:
    if target_lang == "en" or not text.strip():
        return text
    try:
        chunks, current = [], ""
        for para in text.split("\n"):
            if len(current) + len(para) + 1 <= 3800:
                current += ("\n" if current else "") + para
            else:
                if current:
                    chunks.append(current)
                current = para[:3800]
        if current:
            chunks.append(current)
        return "\n".join([GoogleTranslator(source="auto", target=target_lang).translate(c) for c in chunks])
    except Exception:
        return text

def ask_ai(prompt: str, json_mode: bool = False, max_tokens: int = 1200, num_ctx: int = 4096, temperature: float = 0.55) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "15m",
        "options": {"num_ctx": num_ctx, "num_predict": max_tokens, "temperature": temperature},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        res = requests.post(OLLAMA_URL, json=payload, timeout=360)
        if res.status_code == 404:
            raise HTTPException(status_code=500, detail=f"Ollama model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}")
        res.raise_for_status()
        return res.json().get("response", "").strip()
    except HTTPException:
        raise
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=500, detail="Ollama is not running. Open the Ollama app or run 'ollama serve'.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")

def parse_json_safely(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)

def extract_youtube_id(url_or_id: str) -> str:
    text = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text):
        return text
    m = re.search(r"(?:v=|/embed/|/shorts/|youtu\.be/)([A-Za-z0-9_-]{11})", text)
    return m.group(1) if m else ""

def extract_playlist_id(url: str) -> str:
    m = re.search(r"[?&]list=([A-Za-z0-9_-]+)", url.strip())
    return m.group(1) if m else ""

def fetch_oembed_meta(video_id: str) -> Dict[str, str]:
    try:
        r = requests.get(f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json", timeout=4)
        if r.ok:
            d = r.json()
            return {"title": d.get("title", f"YouTube Video ({video_id})"), "channel": d.get("author_name", "YouTube")}
    except Exception:
        pass
    return {"title": f"YouTube Video ({video_id})", "channel": "YouTube"}

def parse_vtt_or_json3(raw_text: str, ext: str) -> str:
    if ext == "json3":
        try:
            data = json.loads(raw_text)
            parts = [seg.get("utf8", "").replace("\n", " ").strip() for ev in data.get("events", []) for seg in ev.get("segs", []) if seg.get("utf8", "").strip()]
            return re.sub(r"\s+", " ", " ".join(parts)).strip()
        except Exception:
            pass
    lines, seen = [], set()
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")) or "-->" in line or line.isdigit():
            continue
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if clean and clean not in seen:
            seen.add(clean)
            lines.append(clean)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()

def fetch_youtube_video_context(video_id: str) -> Dict[str, Any]:
    if video_id in video_context_cache:
        return video_context_cache[video_id]
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not read YouTube video info: {str(e)}")

    transcript = ""
    for cap_source in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
        if transcript or not cap_source:
            continue
        chosen = next((cap_source[c] for c in (["en", "en-US", "en-GB", "en-IN"] + list(cap_source.keys())) if c in cap_source and cap_source[c]), None)
        track = next((t for t in (chosen or []) if t.get("ext") in ("json3", "vtt") and t.get("url")), None)
        if track:
            try:
                r = requests.get(track["url"], timeout=15)
                if r.ok:
                    transcript = parse_vtt_or_json3(r.text, track.get("ext", "vtt"))
            except Exception:
                pass

    ctx = {
        "videoId": video_id,
        "title": info.get("title", "YouTube Tutorial"),
        "channel": info.get("channel") or info.get("uploader") or "YouTube",
        "duration": info.get("duration") or 0,
        "description": (info.get("description") or "")[:2000],
        "transcript": transcript[:14000],
        "has_transcript": bool(transcript.strip()),
    }
    video_context_cache[video_id] = ctx
    return ctx

# ---------- Per-User PDF Storage & Unit-Wise Topic Extraction ----------

def clean_subject_from_filename(filename: str) -> str:
    base = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
    base = re.sub(r"[_\-\.\(\)\[\]]+", " ", base)
    words = [w for w in base.split() if w.lower() not in NOISE_FILENAME_WORDS and not w.isdigit()]
    return " ".join(words).strip() or base.strip()

def extract_page_text_clean(page) -> str:
    text = page.extract_text() or ""
    if len(text.strip()) < 25:
        try:
            alt = page.extract_text(extraction_mode="layout") or ""
            if len(alt.strip()) > len(text.strip()):
                text = alt
        except Exception:
            pass
    return "\n".join([re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines() if ln.strip()])

def parse_unit_number(token: str) -> int:
    t = token.strip().lower()
    return int(t) if t.isdigit() else ROMAN_MAP.get(t, 0)

def split_document_into_units(pages_list: List[tuple]) -> List[Dict[str, Any]]:
    if not pages_list:
        return []
    marked_text = "\n\n".join([f"[[PAGE:{p}]]\n{t}" for p, t in pages_list])
    unit_pat = re.compile(r"(?im)^[ \t]*(?:unit|chapter|module)\s*[-–:#]?\s*([1-8]|viii|vii|vi|iv|iii|ii|i|v)\b[ \t:\-–]*(.*)$")

    raw_matches, seen_nums = [], set()
    for m in unit_pat.finditer(marked_text):
        u_num = parse_unit_number(m.group(1))
        if 1 <= u_num <= 8 and u_num not in seen_nums:
            seen_nums.add(u_num)
            raw_matches.append((m.start(), u_num, m.group(2).strip()[:70]))

    unit_slices = []
    if len(raw_matches) >= 2:
        raw_matches.sort(key=lambda x: x[0])
        for idx, (pos, u_num, hint_title) in enumerate(raw_matches):
            start_pos = 0 if idx == 0 else pos
            end_pos = raw_matches[idx + 1][0] if idx + 1 < len(raw_matches) else len(marked_text)
            seg = marked_text[start_pos:end_pos]
            before_pages = [int(x) for x in re.findall(r"\[\[PAGE:(\d+)\]\]", marked_text[:start_pos])]
            inside_pages = [int(x) for x in re.findall(r"\[\[PAGE:(\d+)\]\]", seg)]
            if not inside_pages and before_pages:
                inside_pages = [before_pages[-1]]
            elif before_pages and not seg.lstrip().startswith("[[PAGE:"):
                inside_pages = [before_pages[-1]] + inside_pages
            page_nums = sorted(set(inside_pages)) or [1]
            unit_slices.append({
                "unit_number": u_num,
                "hint_title": hint_title,
                "page_numbers": page_nums,
                "text": re.sub(r"\[\[PAGE:(\d+)\]\]", r"[Page \1]", seg).strip(),
            })
    else:
        total = len(pages_list)
        num_units = 5 if total >= 15 else (4 if total >= 8 else (3 if total >= 4 else (2 if total >= 2 else 1)))
        step = math.ceil(total / num_units)
        for u_idx in range(num_units):
            grp = pages_list[u_idx * step:(u_idx + 1) * step]
            if grp:
                unit_slices.append({
                    "unit_number": u_idx + 1,
                    "hint_title": "",
                    "page_numbers": [p for p, _ in grp],
                    "text": "\n\n".join([f"[Page {p}]\n{t}" for p, t in grp]),
                })

    unit_slices.sort(key=lambda x: x["unit_number"])
    return unit_slices

def compress_unit_text(text: str, max_chars: int = 4600) -> str:
    if len(text) <= max_chars:
        return text
    part = max_chars // 3
    mid = len(text) // 2
    return text[:part] + "\n...\n" + text[mid - part // 2: mid + part // 2] + "\n...\n" + text[-part:]

def extract_units_and_topics(filename: str, pages_list: List[tuple]) -> List[Dict[str, Any]]:
    clean_subject = clean_subject_from_filename(filename)
    raw_units = split_document_into_units(pages_list)
    structured_units = []

    for u in raw_units:
        u_num = u["unit_number"]
        p_nums = u["page_numbers"]
        page_range = f"Pages {p_nums[0]}-{p_nums[-1]}" if p_nums[0] != p_nums[-1] else f"Page {p_nums[0]}"
        digest = compress_unit_text(u["text"], max_chars=4600)

        prompt = f"""You are reading UNIT {u_num} ({page_range}) of a study PDF on "{clean_subject}".
Content of UNIT {u_num}:
{digest}

Extract:
1. "unit_title": A concise academic title for UNIT {u_num} (use "{u['hint_title']}" if appropriate).
2. "important_topics": 4 to 6 specific technical concepts/subtopics taught in UNIT {u_num} in study order.
   For each topic give:
   - "title": Specific technical topic name (2-6 words, never generic like "Overview" or "Notes")
   - "yt_query": Exact YouTube search query putting the specific topic FIRST, then "{clean_subject}" for context. Never include words like "notes", "handwritten", "pdf", or "important questions".

Return ONLY valid JSON:
{{
  "unit_title": "Unit Title Here",
  "important_topics": [
    {{"title": "Specific Topic 1", "yt_query": "Specific Topic 1 {clean_subject} explained"}}
  ]
}}"""

        unit_title = u["hint_title"] or f"Section {u_num}"
        topics_out = []
        try:
            raw = ask_ai(prompt, json_mode=True, max_tokens=750, num_ctx=6144, temperature=0.2)
            parsed = parse_json_safely(raw)
            if parsed.get("unit_title"):
                unit_title = str(parsed["unit_title"]).strip()
            seen_t = set()
            for item in parsed.get("important_topics", []):
                t_title = str(item.get("title", "")).strip() if isinstance(item, dict) else str(item).strip()
                if not t_title or t_title.lower() in seen_t:
                    continue
                seen_t.add(t_title.lower())
                yt_q = str(item.get("yt_query", "")).strip() if isinstance(item, dict) else ""
                yt_q = " ".join([w for w in yt_q.split() if w.lower() not in NOISE_FILENAME_WORDS]).strip()
                topics_out.append({
                    "topic_id": f"u{u_num}_t{len(topics_out) + 1}",
                    "title": t_title,
                    "subject": clean_subject,
                    "yt_query": yt_q or f"{t_title} {clean_subject}",
                })
        except Exception:
            pass

        if not topics_out:
            lines = [ln.strip() for ln in u["text"].splitlines() if len(ln.strip()) > 6 and not ln.strip().startswith("[Page")][:5]
            for idx_l, ln in enumerate(lines or [f"{clean_subject} Unit {u_num}"]):
                short = ln[:55]
                topics_out.append({"topic_id": f"u{u_num}_t{idx_l + 1}", "title": short, "subject": clean_subject, "yt_query": f"{short} {clean_subject}"})

        structured_units.append({
            "unit_id": f"unit_{u_num}",
            "unit_number": u_num,
            "unit_label": f"UNIT {u_num}",
            "unit_title": unit_title,
            "pages": page_range,
            "page_numbers": p_nums,
            "text": u["text"],
            "important_topics": topics_out[:6],
        })

    return structured_units

def score_video_relevance(entry: Dict[str, Any], topic_title: str, subject: str) -> float:
    title = (entry.get("title") or "").lower()
    if not title or "#shorts" in title or "/shorts/" in (entry.get("url") or "").lower():
        return -10.0
    dur = entry.get("duration")
    if isinstance(dur, (int, float)) and 0 < dur < 75:
        return -5.0
    topic_words = [w for w in re.findall(r"[a-z0-9]{3,}", topic_title.lower()) if w not in TOPIC_STOP_WORDS]
    subj_words = [w for w in re.findall(r"[a-z0-9]{3,}", subject.lower()) if w not in TOPIC_STOP_WORDS]
    score = 12.0 if topic_title.lower().strip() in title else 0.0
    topic_hits = sum(1 for w in set(topic_words) if w in title)
    score += topic_hits * 4.5 + sum(1 for w in set(subj_words) if w in title) * 1.5
    if isinstance(dur, (int, float)) and 180 <= dur <= 3600:
        score += 1.5
    if any(k in title for k in ("explained", "lecture", "tutorial", "concept", "in detail")):
        score += 1.0
    if topic_words and topic_hits == 0:
        score -= 6.0
    if any(k in title for k in ("important questions", "question paper", "mcq", "one shot")):
        score -= 2.5
    return score

def search_yt_for_topic(topic_obj: Dict[str, str], fallback_subject: str, lang_codes: List[str], per_topic: int = 3) -> Dict[str, Any]:
    ydl_opts = {"quiet": True, "extract_flat": True, "skip_download": True, "no_warnings": True, "ignoreerrors": True}
    topic_title = topic_obj.get("title", "Topic")
    subject = topic_obj.get("subject") or fallback_subject
    query_base = topic_obj.get("yt_query") or f"{topic_title} {subject}"

    candidates, seen = [], set()
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            for code in lang_codes:
                lang_name = LANGUAGE_NAMES.get(code, "English")
                phrase = f"{query_base} explained in {lang_name}" if code != "en" else f"{query_base} explained"
                info = ydl.extract_info(f"ytsearch10:{phrase}", download=False)
                if not info:
                    continue
                for entry in info.get("entries", []) or []:
                    if not entry:
                        continue
                    vid_id = entry.get("id")
                    if not vid_id or len(vid_id) != 11 or vid_id in seen:
                        continue
                    seen.add(vid_id)
                    rel_score = score_video_relevance(entry, topic_title, subject)
                    if rel_score <= -5.0:
                        continue
                    candidates.append({
                        "title": entry.get("title", "YouTube Tutorial"),
                        "channel": entry.get("channel") or entry.get("uploader") or "YouTube",
                        "videoId": vid_id,
                        "url": f"https://www.youtube.com/watch?v={vid_id}",
                        "language": lang_name,
                        "thumbnail": f"https://img.youtube.com/vi/{vid_id}/hqdefault.jpg",
                        "_score": rel_score,
                    })
    except Exception:
        pass

    candidates.sort(key=lambda v: v["_score"], reverse=True)
    return {"topic_id": topic_obj.get("topic_id", ""), "topic": topic_title, "yt_query": query_base, "candidates": candidates}

def get_or_fetch_unit_videos(doc_id: int, doc_topic: str, unit_obj: Dict[str, Any], lang_codes: List[str], per_topic: int = 3) -> List[Dict[str, Any]]:
    cache_key = f"{doc_id}:{unit_obj['unit_id']}:{','.join(sorted(lang_codes))}:{per_topic}"
    if cache_key in unit_videos_cache:
        return unit_videos_cache[cache_key]

    topics = unit_obj.get("important_topics") or []
    raw_map: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(topics)))) as ex:
        futs = {ex.submit(search_yt_for_topic, t, doc_topic, lang_codes, per_topic): i for i, t in enumerate(topics)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                raw_map[i] = fut.result()
            except Exception:
                raw_map[i] = {"topic_id": topics[i]["topic_id"], "topic": topics[i]["title"], "yt_query": topics[i]["yt_query"], "candidates": []}

    used_ids, ordered = set(), []
    for i in range(len(topics)):
        item = raw_map.get(i, {"topic_id": topics[i]["topic_id"], "topic": topics[i]["title"], "yt_query": topics[i]["yt_query"], "candidates": []})
        cands = item.get("candidates", [])
        chosen = []
        for v in cands:
            if v["videoId"] not in used_ids:
                used_ids.add(v["videoId"])
                chosen.append({k: val for k, val in v.items() if k != "_score"})
                if len(chosen) >= per_topic:
                    break
        if len(chosen) < per_topic:
            chosen_ids = {v["videoId"] for v in chosen}
            for v in cands:
                if v["videoId"] not in chosen_ids:
                    chosen.append({k: val for k, val in v.items() if k != "_score"})
                    if len(chosen) >= per_topic:
                        break
        ordered.append({"topic_id": item["topic_id"], "topic": item["topic"], "yt_query": item["yt_query"], "videos": chosen})

    unit_videos_cache[cache_key] = ordered
    return ordered

def public_unit_summary(u: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "unit_id": u["unit_id"],
        "unit_number": u["unit_number"],
        "unit_label": u["unit_label"],
        "unit_title": u["unit_title"],
        "pages": u["pages"],
        "important_topics": u["important_topics"],
    }

def load_user_doc(user_id: int, doc_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    target_id = doc_id or active_doc_by_user.get(user_id)
    conn = get_db()
    try:
        row = None
        if target_id:
            row = conn.execute("SELECT * FROM user_documents WHERE id = ? AND user_id = ?", (target_id, user_id)).fetchone()
        if not row:
            row = conn.execute("SELECT * FROM user_documents WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,)).fetchone()
    finally:
        conn.close()

    if not row:
        return None
    active_doc_by_user[user_id] = row["id"]
    pages = [(int(p[0]), str(p[1])) for p in json.loads(row["pages_json"])]
    units = json.loads(row["units_json"])
    return {
        "id": row["id"],
        "filename": row["filename"],
        "topic": row["topic"],
        "pages": pages,
        "full_text": "\n\n".join([f"[Page {p}]\n{t}" for p, t in pages]),
        "units": units,
        "created_at": row["created_at"],
    }

# ---------- Protected PDF Study Space Endpoints ----------

@app.get("/api/pdf/documents")
def list_user_documents(user: Dict[str, Any] = Depends(get_current_user)):
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, filename, topic, pages_json, units_json, created_at FROM user_documents WHERE user_id = ? ORDER BY id DESC LIMIT 20",
            (user["id"],),
        ).fetchall()
    finally:
        conn.close()

    docs = []
    for r in rows:
        p_cnt = len(json.loads(r["pages_json"]))
        u_cnt = len(json.loads(r["units_json"]))
        docs.append({"id": r["id"], "filename": r["filename"], "pages": p_cnt, "unitsCount": u_cnt, "created_at": r["created_at"]})

    active = load_user_doc(user["id"])
    active_out = None
    if active:
        active_out = {
            "id": active["id"],
            "filename": active["filename"],
            "indexed_pages": len(active["pages"]),
            "units": [public_unit_summary(u) for u in active["units"]],
        }
    return {"documents": docs, "active_doc": active_out}

@app.post("/api/pdf/select/{doc_id}")
def select_user_document(doc_id: int, user: Dict[str, Any] = Depends(get_current_user)):
    doc = load_user_doc(user["id"], doc_id=doc_id)
    if not doc or doc["id"] != doc_id:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "indexed_pages": len(doc["pages"]),
        "units": [public_unit_summary(u) for u in doc["units"]],
    }

@app.post("/api/upload-pdf")
async def upload_pdf(file: UploadFile = File(...), user: Dict[str, Any] = Depends(get_current_user)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = os.path.basename(file.filename)
    file_path = os.path.join(BASE_DIR, f"temp_u{user['id']}_{int(time.time())}_{safe_name}")
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    try:
        reader = PdfReader(file_path)
        pages_list, indexed_pages = [], 0

        for i, page in enumerate(reader.pages):
            page_text = extract_page_text_clean(page)
            if page_text:
                indexed_pages += 1
                pages_list.append((i + 1, page_text))
                words = page_text.split()
                for c_idx in range(0, len(words), 220):
                    chunk = " ".join(words[c_idx:c_idx + 280])
                    if not chunk.strip():
                        continue
                    collection.upsert(
                        documents=[f"[Page {i + 1}] {chunk}"],
                        embeddings=[embedding_model.encode(chunk).tolist()],
                        metadatas=[{"user_id": user["id"], "source": safe_name, "page": i + 1}],
                        ids=[f"u{user['id']}_{safe_name}_p{i+1}_c{c_idx}"]
                    )
        os.remove(file_path)

        clean_name = clean_subject_from_filename(safe_name) or "computer science lecture"
        units = extract_units_and_topics(safe_name, pages_list) if indexed_pages > 0 else []
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")

        conn = get_db()
        try:
            cur = conn.execute(
                "INSERT INTO user_documents (user_id, filename, topic, pages_json, units_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user["id"], safe_name, clean_name, json.dumps(pages_list, ensure_ascii=False), json.dumps(units, ensure_ascii=False), now_str),
            )
            doc_id = cur.lastrowid
            conn.commit()
        finally:
            conn.close()

        active_doc_by_user[user["id"]] = doc_id
        total_topics = sum(len(u["important_topics"]) for u in units)
        msg = (
            f"Saved & read all {indexed_pages} pages • {len(units)} Units & {total_topics} Important Topics!"
            if indexed_pages > 0
            else "Uploaded, but 0 selectable text pages found (scanned/image-only PDF)."
        )

        return {
            "status": "success",
            "id": doc_id,
            "filename": safe_name,
            "indexed_pages": indexed_pages,
            "units": [public_unit_summary(u) for u in units],
            "message": msg,
        }
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/pdf-unit-videos")
def get_pdf_unit_videos(
    unit_id: str = "unit_1",
    languages: str = "en",
    per_topic: int = 3,
    doc_id: Optional[int] = None,
    user: Dict[str, Any] = Depends(get_current_user),
):
    doc = load_user_doc(user["id"], doc_id=doc_id)
    if not doc or not doc["units"]:
        return {"filename": "", "unit": None, "topic_groups": []}

    lang_codes = [c.strip() for c in languages.split(",") if c.strip() in LANGUAGE_NAMES] or ["en"]
    per_topic = max(1, min(per_topic, 5))

    if unit_id == "all":
        all_groups = []
        for u in doc["units"]:
            for g in get_or_fetch_unit_videos(doc["id"], doc["topic"], u, lang_codes, per_topic=min(2, per_topic)):
                gc = dict(g)
                gc["unit_label"] = u["unit_label"]
                gc["unit_title"] = u["unit_title"]
                gc["pages"] = u["pages"]
                all_groups.append(gc)
        return {
            "filename": doc["filename"],
            "unit": {"unit_id": "all", "unit_label": "ALL UNITS", "unit_title": doc["topic"], "pages": f"Pages 1-{len(doc['pages'])}"},
            "topic_groups": all_groups,
        }

    chosen = next((u for u in doc["units"] if u["unit_id"] == unit_id), doc["units"][0])
    return {
        "filename": doc["filename"],
        "unit": public_unit_summary(chosen),
        "topic_groups": get_or_fetch_unit_videos(doc["id"], doc["topic"], chosen, lang_codes, per_topic=per_topic),
    }

@app.post("/api/ask-doubt")
def ask_doubt(payload: DoubtRequest, user: Dict[str, Any] = Depends(get_current_user)):
    doc = load_user_doc(user["id"], doc_id=payload.doc_id)
    if not doc:
        return {"answer": "Please upload a PDF in **File Study Space → Topics + Video** first so I can read it and answer your doubts!"}

    lang = payload.language if payload.language in LANGUAGE_NAMES else "en"
    lang_codes = [c.strip() for c in (payload.languages or lang).split(",") if c.strip() in LANGUAGE_NAMES] or [lang]
    search_query = translate_text(payload.question, "en") if lang != "en" else payload.question
    q_lower = search_query.lower()

    units = doc["units"]
    pages_by_num = {p: txt for p, txt in doc["pages"]}
    full_syllabus_map = "\n".join([
        f"- {u['unit_label']} ({u['pages']}) — {u['unit_title']} | Important Topics: {', '.join(t['title'] for t in u['important_topics'])}"
        for u in units
    ]) or f"Topic: {doc['topic']}"

    context_blocks, target_units = [], []
    full_text = doc["full_text"]

    if full_text and len(full_text) <= 12000:
        context_blocks.append("=== COMPLETE PDF TEXT (ALL PAGES) ===\n" + full_text)

    for m in re.finditer(r"\b(?:unit|chapter|module)\s*[-–:#]?\s*([1-8]|viii|vii|vi|iv|iii|ii|i|v)\b", q_lower):
        u_num = parse_unit_number(m.group(1))
        matched_u = next((u for u in units if u["unit_number"] == u_num), None)
        if matched_u and matched_u not in target_units:
            target_units.append(matched_u)
            if len(full_text) > 12000:
                context_blocks.append(f"=== {matched_u['unit_label']} ({matched_u['pages']}) ===\n{compress_unit_text(matched_u['text'], 4200)}")

    mentioned_pages = [int(x) for x in re.findall(r"(?:page|pg|p\.)\s*(\d+)", q_lower)]
    if len(full_text) > 12000:
        for p_num in mentioned_pages[:4]:
            if p_num in pages_by_num:
                context_blocks.append(f"=== Page {p_num} ===\n{pages_by_num[p_num][:2200]}")

    for u in units:
        for t in u["important_topics"]:
            t_words = [w for w in re.findall(r"[a-z0-9]{4,}", t["title"].lower())]
            if t_words and any(w in q_lower for w in t_words) and u not in target_units:
                target_units.append(u)

    stop = {"what", "when", "where", "which", "explain", "about", "from", "this", "that", "with", "into", "your", "have", "does", "give", "file", "pdf", "notes", "video", "videos", "youtube", "related", "topics", "topic", "unit", "whole", "entire", "summary"}
    q_terms = [w for w in re.findall(r"[a-zA-Z0-9]{3,}", q_lower) if w not in stop]
    broad_words = ["whole", "entire", "full", "all", "summary", "summarize", "overview", "complete", "topics", "syllabus", "important", "everything", "video", "videos", "youtube"]
    is_broad = any(w in q_lower for w in broad_words) or not q_terms

    if len(full_text) > 12000:
        if q_terms and doc["pages"]:
            scored = sorted([(sum(p_txt.lower().count(term) for term in q_terms), p_num, p_txt) for p_num, p_txt in doc["pages"]], key=lambda x: x[0], reverse=True)
            for sc, p_num, p_txt in scored[:4]:
                if sc > 0 and p_num not in mentioned_pages:
                    context_blocks.append(f"[Keyword Match - Page {p_num}] {p_txt[:1500]}")

        q_emb = embedding_model.encode(search_query).tolist()
        try:
            results = collection.query(query_embeddings=[q_emb], n_results=8, where={"$and": [{"user_id": user["id"]}, {"source": doc["filename"]}]})
        except Exception:
            try:
                results = collection.query(query_embeddings=[q_emb], n_results=8, where={"user_id": user["id"]})
            except Exception:
                results = {"documents": [[]]}
        retrieved = results["documents"][0] if results and results.get("documents") else []
        if retrieved:
            context_blocks.append("=== Semantic Matches Across PDF ===\n" + "\n---\n".join(retrieved[:6]))

        if is_broad and units:
            per_u = max(700, 4800 // max(1, len(units)))
            context_blocks.append("=== ALL UNITS COVERAGE ===\n" + "\n".join([
                f"--- {u['unit_label']}: {u['unit_title']} ({u['pages']}) ---\n{compress_unit_text(u['text'], per_u)}"
                for u in units
            ]))

    context = "\n\n".join(context_blocks) or f"Topic: {doc['topic']}"

    yt_units = target_units[:]
    if not yt_units and payload.active_unit_id and payload.active_unit_id != "all":
        au = next((u for u in units if u["unit_id"] == payload.active_unit_id), None)
        if au:
            yt_units.append(au)
    if is_broad or not yt_units:
        yt_units = units

    yt_lines = []
    for u in yt_units:
        for g in get_or_fetch_unit_videos(doc["id"], doc["topic"], u, lang_codes, per_topic=2):
            if not g["videos"]:
                continue
            links = " | ".join([f"[{v['title']}]({v['url']})" for v in g["videos"][:2]])
            yt_lines.append(f"- **{u['unit_label']} — {g['topic']}**: {links}")
    yt_catalog = "\n".join(yt_lines)

    recent_history = "\n".join([f"{'Student' if t.sender == 'user' else 'Buddy'}: {t.text[:280]}" for t in payload.history[-4:]]) if payload.history else ""
    level_guide = {
        "beginner": "Explain like a witty, super-smart college best friend using everyday analogies and zero dry jargon.",
        "intermediate": "Explain like a sharp senior helping before exams—clear technical depth and practical examples.",
        "advanced": "Give a comprehensive, exam-ready deep dive with crisp definitions, structure, and edge cases."
    }.get(payload.level, "Explain thoroughly like a smart friend.")

    prompt = f"""You are a super-knowledgeable study buddy who has read ALL {len(doc['pages'])} pages of "{doc['filename']}" for {user['full_name']}.

COMPLETE UNIT-WISE TOPIC MAP OF THE ENTIRE PDF:
{full_syllabus_map}

PDF CONTENT:
{context[:10500]}

VERIFIED TOPIC-WISE YOUTUBE VIDEOS FOR THIS PDF:
{yt_catalog[:4200] or 'None'}

Recent Conversation:
{recent_history or 'None'}

Student's Question: {search_query}

Instructions:
1. Give a THOROUGH, DETAILED, well-structured answer grounded across the whole PDF. Cite exact Units and Page numbers.
2. Level & Tone: {level_guide}
3. ALWAYS end with a **Related YouTube Videos (Topic-Wise)** section listing the exact verified `[Title](url)` links from the list above for every relevant topic discussed. Never invent fake links.
4. Respond in English."""

    answer = ask_ai(prompt, max_tokens=1800, num_ctx=8192, temperature=0.5)
    if lang != "en":
        answer = translate_text(answer, lang)
    if yt_catalog and "youtube.com/watch" not in answer:
        answer = answer.rstrip() + "\n\n### Related YouTube Videos (Topic-Wise)\n" + yt_catalog
    return {"answer": answer}

# ---------- Protected Playlist, YouTube & Skill Lab Endpoints ----------

@app.post("/api/yt-playlist")
def import_playlist(payload: PlaylistImportRequest, user: Dict[str, Any] = Depends(get_current_user)):
    videos, seen = [], set()
    playlist_title = payload.custom_title.strip()
    source_url = payload.playlist_url.strip()

    if source_url:
        pl_id = extract_playlist_id(source_url)
        target_url = f"https://www.youtube.com/playlist?list={pl_id}" if pl_id else source_url
        ydl_opts = {"quiet": True, "skip_download": True, "extract_flat": "in_playlist", "ignoreerrors": True, "no_warnings": True, "playlistend": 100}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(target_url, download=False)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Could not extract playlist: {str(e)}")
        if not info:
            raise HTTPException(status_code=400, detail="Could not read that playlist. Make sure it is Public or Unlisted.")
        if not playlist_title:
            playlist_title = info.get("title") or "Saved YouTube Playlist"
        entries = info.get("entries") or ([info] if info.get("id") else [])
        for entry in entries:
            if not entry:
                continue
            vid_id = entry.get("id") or extract_youtube_id(str(entry.get("url", "")))
            if not vid_id or len(vid_id) != 11 or vid_id in seen:
                continue
            seen.add(vid_id)
            title = entry.get("title") or f"Video {len(videos) + 1}"
            if title in ("[Private video]", "[Deleted video]"):
                continue
            videos.append({
                "videoId": vid_id,
                "title": title,
                "channel": entry.get("channel") or entry.get("uploader") or info.get("uploader") or "YouTube",
                "thumbnail": f"https://img.youtube.com/vi/{vid_id}/hqdefault.jpg",
            })
    elif payload.raw_urls.strip():
        for tok in re.split(r"[\r\n,\s]+", payload.raw_urls.strip()):
            vid_id = extract_youtube_id(tok)
            if not vid_id or vid_id in seen:
                continue
            seen.add(vid_id)
            meta = fetch_oembed_meta(vid_id) if len(videos) < 35 else {"title": f"Video {len(videos) + 1}", "channel": "YouTube"}
            videos.append({
                "videoId": vid_id,
                "title": meta["title"],
                "channel": meta["channel"],
                "thumbnail": f"https://img.youtube.com/vi/{vid_id}/hqdefault.jpg",
            })
        if not playlist_title:
            playlist_title = f"{payload.skill or 'Custom'} Study Playlist"
    else:
        raise HTTPException(status_code=400, detail="Provide a YouTube playlist URL or paste video links.")

    if not videos:
        raise HTTPException(status_code=400, detail="No valid public YouTube videos found.")

    return {
        "id": f"pl_{int(time.time() * 1000)}",
        "title": playlist_title,
        "skill": payload.skill.strip() or "General",
        "source_url": source_url,
        "created_at": time.strftime("%Y-%m-%d"),
        "videos": videos,
    }

@app.get("/api/youtube-recommendations")
def get_youtube_recommendations(topic: str = "", languages: str = "en", limit: int = 9, user: Dict[str, Any] = Depends(get_current_user)):
    query = topic.strip() or "computer science lecture"
    lang_codes = [c.strip() for c in languages.split(",") if c.strip() in LANGUAGE_NAMES] or ["en"]
    target_total = max(7, min(limit, 12))
    fetch_per_lang = max(5, math.ceil(target_total / len(lang_codes)) + 5)

    videos, seen_ids = [], set()
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "skip_download": True}) as ydl:
            for code in lang_codes:
                lang_name = LANGUAGE_NAMES[code]
                phrase = f"{query} tutorial in {lang_name}" if code != "en" else f"{query} tutorial"
                info = ydl.extract_info(f"ytsearch{fetch_per_lang}:{phrase}", download=False)
                added, cap = 0, math.ceil(target_total / len(lang_codes))
                for entry in info.get("entries", []):
                    vid_id = entry.get("id")
                    if not vid_id or len(vid_id) != 11 or vid_id in seen_ids:
                        continue
                    seen_ids.add(vid_id)
                    videos.append({
                        "title": entry.get("title", "YouTube Tutorial"),
                        "channel": entry.get("channel") or entry.get("uploader") or "YouTube",
                        "videoId": vid_id,
                        "language": lang_name,
                        "thumbnail": f"https://img.youtube.com/vi/{vid_id}/hqdefault.jpg"
                    })
                    added += 1
                    if added >= cap or len(videos) >= target_total:
                        break
                if len(videos) >= target_total:
                    break
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"YouTube search failed: {str(e)}")

    return {"videos": videos[:target_total]}

@app.post("/api/skill-roadmap")
def generate_skill_roadmap(payload: RoadmapRequest, user: Dict[str, Any] = Depends(get_current_user)):
    skill = payload.skill.strip() or "Python Programming"
    lang = payload.language if payload.language in LANGUAGE_NAMES else "en"
    prompt = f"""Create a structured learning roadmap for "{skill}" at a "{payload.level}" level with EXACTLY 4 phases and 3 topics per phase.
Return ONLY valid JSON:
{{"skill": "{skill}", "phases": [{{"phase": "Phase 1: Foundations", "topics": [{{"id": "p1_t1", "title": "Topic title", "yt_query": "{skill} topic tutorial", "outcome": "1-sentence practical outcome"}}]}}]}}"""
    try:
        roadmap = parse_json_safely(ask_ai(prompt, json_mode=True, max_tokens=1100, num_ctx=4096, temperature=0.5))
        if not roadmap.get("phases"):
            raise ValueError("Empty phases")
    except Exception:
        roadmap = {
            "skill": skill,
            "phases": [
                {"phase": "Phase 1: Foundations", "topics": [
                    {"id": "p1_t1", "title": f"{skill} Basics & Setup", "yt_query": f"{skill} full course", "outcome": "Learn core syntax and setup."},
                    {"id": "p1_t2", "title": "Core Building Blocks", "yt_query": f"{skill} core concepts", "outcome": "Write clean foundational programs."}
                ]},
                {"phase": "Phase 2: Mastery", "topics": [
                    {"id": "p2_t1", "title": f"{skill} Project", "yt_query": f"{skill} project tutorial", "outcome": "Build a real-world project."},
                    {"id": "p2_t2", "title": f"{skill} Interview Prep", "yt_query": f"{skill} interview questions", "outcome": "Crack technical interviews."}
                ]}
            ]
        }
    if lang != "en":
        for phase in roadmap.get("phases", []):
            phase["phase"] = translate_text(str(phase.get("phase", "")), lang)
            for t in phase.get("topics", []):
                t["title"] = translate_text(str(t.get("title", "")), lang)
                t["outcome"] = translate_text(str(t.get("outcome", "")), lang)
    return roadmap

@app.post("/api/yt-context")
def analyze_youtube_video(payload: YTContextRequest, user: Dict[str, Any] = Depends(get_current_user)):
    vid_id = extract_youtube_id(payload.video_input)
    if not vid_id:
        raise HTTPException(status_code=400, detail="Enter a valid YouTube URL or 11-character video ID.")
    lang = payload.language if payload.language in LANGUAGE_NAMES else "en"
    ctx = fetch_youtube_video_context(vid_id)
    material = ctx["transcript"][:6500] if ctx["has_transcript"] else f"Title: {ctx['title']}\nDescription: {ctx['description']}"

    prompt = f"""Create concise, high-impact study notes for a "{payload.level}" student watching "{ctx['title']}" by {ctx['channel']} for "{payload.skill or 'technical'}" skills.
Content:
{material}

Include:
1. **What You'll Learn (TL;DR)**
2. **Key Technical Concepts & Takeaways** (5-7 bullets)
3. **Hands-On Try-It Exercise**
4. **Interview / Real-World Tip**"""

    notes = ask_ai(prompt, max_tokens=1100, num_ctx=6144, temperature=0.55)
    if lang != "en":
        notes = translate_text(notes, lang)
    return {"videoId": ctx["videoId"], "title": ctx["title"], "channel": ctx["channel"], "has_transcript": ctx["has_transcript"], "summary_notes": notes}

@app.post("/api/run-code")
def run_code(payload: RunCodeRequest, user: Dict[str, Any] = Depends(get_current_user)):
    code_lang = payload.code_language.lower().strip()
    if not payload.code.strip():
        return {"stdout": "", "stderr": "Write some code first before running!", "exit_code": 1, "runtime_ms": 0}
    start_ts = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            if code_lang == "python":
                fp = os.path.join(tmpdir, "main.py")
                with open(fp, "w", encoding="utf-8") as f:
                    f.write(payload.code)
                proc = subprocess.run([sys.executable, fp], input=payload.stdin or "", capture_output=True, text=True, timeout=8, cwd=tmpdir)
            elif code_lang == "java":
                javac_path = shutil.which("javac")
                if not javac_path:
                    return {"stdout": "", "stderr": "JDK (javac) not found in PATH.", "exit_code": 127, "runtime_ms": 0}
                jdk_bin = os.path.dirname(os.path.realpath(javac_path))
                java_exe = os.path.join(jdk_bin, "java.exe" if os.name == "nt" else "java")
                if not os.path.exists(java_exe):
                    java_exe = shutil.which("java") or "java"
                m = re.search(r"public\s+class\s+([A-Za-z_][A-Za-z0-9_]*)", payload.code)
                cls = m.group(1) if m else "Main"
                jf = os.path.join(tmpdir, f"{cls}.java")
                with open(jf, "w", encoding="utf-8") as f:
                    f.write(payload.code)
                comp = subprocess.run([javac_path, jf], capture_output=True, text=True, timeout=10, cwd=tmpdir)
                if comp.returncode != 0:
                    return {"stdout": "", "stderr": f"Compilation Error:\n{comp.stderr}", "exit_code": comp.returncode, "runtime_ms": int((time.time() - start_ts) * 1000)}
                proc = subprocess.run([java_exe, "-cp", tmpdir, cls], input=payload.stdin or "", capture_output=True, text=True, timeout=8, cwd=tmpdir)
            elif code_lang == "javascript":
                jf = os.path.join(tmpdir, "main.js")
                with open(jf, "w", encoding="utf-8") as f:
                    f.write(payload.code)
                proc = subprocess.run(["node", jf], input=payload.stdin or "", capture_output=True, text=True, timeout=8, cwd=tmpdir)
            else:
                return {"stdout": "", "stderr": f"Unsupported language: {code_lang}", "exit_code": 1, "runtime_ms": 0}
            return {"stdout": proc.stdout[:6000], "stderr": proc.stderr[:6000], "exit_code": proc.returncode, "runtime_ms": int((time.time() - start_ts) * 1000)}
    except subprocess.TimeoutExpired:
        return {"stdout": "", "stderr": "Timed out (8s limit). Check for infinite loops!", "exit_code": 124, "runtime_ms": 8000}
    except FileNotFoundError as e:
        return {"stdout": "", "stderr": f"Runtime not installed or missing from PATH: {e}", "exit_code": 127, "runtime_ms": 0}
    except Exception as e:
        return {"stdout": "", "stderr": f"Runner error: {str(e)}", "exit_code": 1, "runtime_ms": 0}

@app.post("/api/skill-challenge")
def generate_skill_challenge(payload: SkillChallengeRequest, user: Dict[str, Any] = Depends(get_current_user)):
    lang = payload.language if payload.language in LANGUAGE_NAMES else "en"
    vid_ctx = video_context_cache.get(payload.video_id)
    v_hint = f"Active Video: {vid_ctx['title']}\n{(vid_ctx['transcript'] or vid_ctx['description'])[:1800]}" if vid_ctx else ""
    prompt = f"""Create 1 coding challenge in {payload.code_language} for a "{payload.level}" student learning "{payload.skill}" ({payload.topic}).
{v_hint}
Return ONLY valid JSON:
{{"title": "Title", "problem": "Clear 2-3 sentence task.", "starter_code": "Starter code", "expected_output": "Sample output", "hint": "1-sentence hint"}}"""
    try:
        data = parse_json_safely(ask_ai(prompt, json_mode=True, max_tokens=900, num_ctx=4096, temperature=0.6))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Challenge generation failed: {str(e)}")
    if lang != "en":
        data["title"] = translate_text(str(data.get("title", "")), lang)
        data["problem"] = translate_text(str(data.get("problem", "")), lang)
        data["hint"] = translate_text(str(data.get("hint", "")), lang)
    return data

@app.post("/api/skill-mentor")
def skill_mentor(payload: SkillMentorRequest, user: Dict[str, Any] = Depends(get_current_user)):
    lang = payload.language if payload.language in LANGUAGE_NAMES else "en"
    q_en = translate_text(payload.question, "en") if lang != "en" else payload.question

    vid_block = "No YouTube video loaded yet."
    if payload.video_id:
        vid_ctx = video_context_cache.get(payload.video_id)
        if not vid_ctx:
            try:
                vid_ctx = fetch_youtube_video_context(payload.video_id)
            except Exception:
                vid_ctx = None
        if vid_ctx:
            vid_block = f"Watching: '{vid_ctx['title']}' by {vid_ctx['channel']}\nExcerpt:\n{(vid_ctx['transcript'] or vid_ctx['description'])[:3200]}"

    code_block = f"Language: {payload.code_language}\nCode:\n```\n{payload.code[:2400]}\n```\nOutput/Error:\n{payload.code_output[:900]}" if payload.code.strip() else "No code yet."
    hist = "\n".join([f"{'Student' if t.sender == 'user' else 'Mentor'}: {t.text[:300]}" for t in payload.history[-4:]]) if payload.history else ""

    prompt = f"""You are a sharp, friendly senior software engineer mentoring {user['full_name']} ("{payload.level}" level) learning "{payload.skill}" ({payload.topic}).
{vid_block}
{code_block}
Recent Chat: {hist or 'None'}
Question: {q_en}
Give a clear, thorough answer; if there is an error, explain why and show the corrected code."""

    ans = ask_ai(prompt, max_tokens=1500, num_ctx=6144, temperature=0.6)
    if lang != "en":
        ans = translate_text(ans, lang)
    return {"answer": ans}