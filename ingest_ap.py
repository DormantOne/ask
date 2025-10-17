#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grand Rounds — Flask Ingestion (LOCAL LLM VERSION)
====================================================
- Upload a .txt transcript (or paste path), plus talk metadata
- Sentence-aware chunking (no mid-sentence splits)
- Per-talk outputs in ./output_gr/<talk-slug>/
- Global masters in ./output_gr/_global/
- Index new chunks into FAISS (var/grand_faiss.index) + SQLite (var/docs.sqlite)

CHANGES FROM ORIGINAL:
- Uses local LLM (via llm_adapter.py) instead of OpenAI API
- Uses sentence-transformers for embeddings (no API calls)
- No OPENAI_API_KEY required
"""

from __future__ import annotations
import os
import re
import json
import time
import sqlite3
import tempfile
from pathlib import Path
from typing import List, Dict, Optional

from flask import Flask, request, render_template_string, redirect, url_for, flash

import numpy as np

# ═══════════════════════════════════════════════════════════════
# FAISS: Vector similarity search
# ═══════════════════════════════════════════════════════════════
try:
    import faiss  # type: ignore
except ModuleNotFoundError:
    import faiss_cpu as faiss  # type: ignore

# ═══════════════════════════════════════════════════════════════
# LOCAL LLM ADAPTER: Replaces OpenAI client
# ═══════════════════════════════════════════════════════════════
from llm_adapter import MockOpenAIClient, embed_texts_local

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
OUTPUT_ROOT = Path("./output_gr").resolve()
GLOBAL_DIR = OUTPUT_ROOT / "_global"
STATE_DIR = Path(os.environ.get("APP_STATE_DIR", "./var")).resolve()
STATE_DIR.mkdir(parents=True, exist_ok=True)
FAISS_PATH = STATE_DIR / "grand_faiss.index"
SQLITE_PATH = STATE_DIR / "docs.sqlite"

# Model names (ignored by local client, kept for UI display)
DEFAULT_EMBED_MODEL = os.environ.get("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2")
DEFAULT_META_MODEL = os.environ.get("LOCAL_LLM_MODEL", "gpt-oss:20b")

# ═══════════════════════════════════════════════════════════════
# CLIENT INITIALIZATION (No API key needed)
# ═══════════════════════════════════════════════════════════════
def get_client() -> MockOpenAIClient:
    """
    Get local LLM client. No API key required.
    
    Returns:
        MockOpenAIClient: Client that routes to local LLM via llm_adapter.py
    
    Note:
        This replaces the original OpenAI(api_key=...) instantiation
    """
    return MockOpenAIClient()

# ═══════════════════════════════════════════════════════════════
# UTILITIES: File I/O, path manipulation
# ═══════════════════════════════════════════════════════════════
def ensure_dir(p: Path):
    """Create directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)

def read_text(path: Path) -> str:
    """Read text file with UTF-8 encoding, replacing invalid characters."""
    return path.read_text(encoding="utf-8", errors="replace")

def append_ndjson(path: Path, records: List[Dict]):
    """
    Append records to NDJSON file (newline-delimited JSON).
    Creates file if it doesn't exist.
    """
    ensure_dir(path.parent)
    mode = "a" if path.exists() else "w"
    with path.open(mode, encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

def load_ndjson(path: Path) -> List[Dict]:
    """Load all records from NDJSON file, skipping malformed lines."""
    out = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass  # Skip malformed lines silently
    return out

def max_chunk_in_ndjson(path: Path) -> int:
    """Find highest chunk ID in NDJSON file."""
    if not path.exists():
        return 0
    mx = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                mx = max(mx, int(obj.get("chunk", 0)))
            except Exception:
                pass
    return mx

def scan_all_talk_max_chunk(out_root: Path) -> int:
    """Scan all per-talk directories for highest chunk ID."""
    if not out_root.exists():
        return 0
    mx = 0
    for d in out_root.iterdir():
        if not d.is_dir():
            continue
        if d.name == "_global":
            continue  # Skip master directory
        mx = max(
            mx,
            max_chunk_in_ndjson(d / "index.ndjson"),
            max_chunk_in_ndjson(d / "grand_rounds.ndjson")
        )
    return mx

def max_global_chunk(master_index: Path, master_grand: Path, out_root: Path) -> int:
    """
    Find highest chunk ID across entire system.
    Checks masters first, falls back to scanning per-talk dirs.
    """
    mx = max(max_chunk_in_ndjson(master_index), max_chunk_in_ndjson(master_grand))
    if mx == 0:
        mx = scan_all_talk_max_chunk(out_root)
    return mx

def flatten_ws(s: str) -> str:
    """Collapse all whitespace to single spaces."""
    return " ".join((s or "").split())

def slugify(s: str) -> str:
    """
    Convert string to URL-safe slug.
    Example: "Acute MI Management" -> "acute-mi-management"
    """
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s or "output"

# ═══════════════════════════════════════════════════════════════
# SENTENCE-AWARE CHUNKING
# ═══════════════════════════════════════════════════════════════
# Medical abbreviations that end with period but aren't sentence boundaries
ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "mt.", "no.", "vs.",
    "e.g.", "i.e.", "etc.", "cf.", "fig.", "figs.", "eq.", "al.", "inc.", "ltd.", "co.", "corp.",
    "dept.", "est.", "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.",
    "oct.", "nov.", "dec.", "u.s.", "u.k.", "ph.d.", "m.d.", "rev.", "vol.", "pp.", "chap.", "ch."
}

# Match sentence-ending punctuation (., !, ?) optionally followed by quotes/brackets
SENT_END_RE = re.compile(r'[.!?](?:["\')\]]+)?')

def _token_before(s: str, idx: int) -> str:
    """
    Get the word token immediately before position idx.
    Used to check if period is part of abbreviation.
    """
    j = idx - 1
    while j >= 0 and not s[j].isspace():
        j -= 1
    return s[j + 1:idx + 1].lower()

def sentence_split(text: str) -> List[str]:
    """
    Split text into sentences, respecting abbreviations.
    
    Algorithm:
        1. Normalize line endings
        2. Find all potential sentence boundaries (., !, ?)
        3. Check if preceding token is abbreviation
        4. If not abbreviation, split at that point
    
    Returns:
        List of sentence strings
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    
    spans = []
    start = 0
    L = len(text)
    
    while start < L:
        m = SENT_END_RE.search(text, start)
        if not m:
            # No more sentence endings, append rest
            spans.append(text[start:].strip())
            break
        
        # Check if this is an abbreviation
        tok = _token_before(text, m.start())
        if tok in ABBREVIATIONS:
            # Not a sentence boundary, keep searching
            start = m.end()
            continue
        
        # True sentence boundary
        end = m.end()
        spans.append(text[start:end].strip())
        start = end
        
        # Skip whitespace after sentence
        while start < L and text[start].isspace():
            start += 1
    
    return [s for s in spans if s]

def chunk_by_sentence_budget(text: str, target_chars: int = 1400, grace: int = 400) -> List[str]:
    """
    Chunk text into ~target_chars segments without splitting sentences.
    
    Algorithm:
        1. Split into sentences
        2. Accumulate sentences until target length reached
        3. Allow grace period (up to target+grace) to avoid tiny leftover chunks
        4. Never split mid-sentence
    
    Args:
        text: Input text to chunk
        target_chars: Ideal chunk size in characters
        grace: Additional chars allowed beyond target (prevents tiny orphans)
    
    Returns:
        List of chunk strings, each ~target_chars long
    
    Example:
        Input: 5000 char text, target=1400, grace=400
        Output: ~3-4 chunks of 1200-1800 chars each
    """
    sents = sentence_split(text)
    chunks = []
    buf = []  # Sentence buffer for current chunk
    cur = 0   # Current character count
    
    for s in sents:
        if cur == 0:
            # First sentence in chunk
            buf, cur = [s], len(s)
            continue
        
        # Check if adding this sentence keeps us under target
        if cur + 1 + len(s) <= target_chars:
            buf.append(s)
            cur += 1 + len(s)  # +1 for space between sentences
        else:
            # Would exceed target
            # But if we're close and within grace period, add anyway
            if cur < target_chars and (cur + 1 + len(s) <= target_chars + grace):
                buf.append(s)
                cur += 1 + len(s)
            else:
                # Finalize current chunk, start new one
                chunks.append(" ".join(buf).strip())
                buf, cur = [s], len(s)
    
    # Don't forget final chunk
    if buf:
        chunks.append(" ".join(buf).strip())
    
    return chunks

# ═══════════════════════════════════════════════════════════════
# LLM METADATA EXTRACTION
# ═══════════════════════════════════════════════════════════════
def call_llm_metadata(client: MockOpenAIClient, chunk: str, model: str = DEFAULT_META_MODEL) -> Dict:
    """
    Extract structured metadata from chunk using local LLM.
    
    Args:
        client: MockOpenAIClient instance
        chunk: Text chunk to analyze
        model: Model name (passed to LLM, may be ignored)
    
    Returns:
        Dict with keys: title, description, keywords
    
    Process:
        1. Send chunk to LLM with system prompt requesting JSON
        2. Parse response as JSON
        3. Retry up to 3 times on failure
        4. Return empty metadata if all retries fail
    
    Note:
        The MockOpenAIClient mimics OpenAI's API, so this code
        works unchanged. The adapter routes to local LLM behind the scenes.
    """
    sys_prompt = (
        "You are a concise librarian. Extract from the user's text:\n"
        "JSON with keys: title (<= 8 words), description (one sentence), keywords (4-8 short tokens).\n"
        'Return strictly JSON like: {"title": "...","description":"...","keywords":["...","..."]}'
    )
    
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": chunk}
                ],
                temperature=0.2,
                response_format={"type": "json_object"}
            )
            
            # Parse LLM response
            data = json.loads(resp.choices[0].message.content)
            
            # Normalize keywords (handle both list and comma-separated string)
            kws = data.get("keywords", [])
            if isinstance(kws, str):
                kws = [x.strip() for x in kws.split(",") if x.strip()]
            
            return {
                "title": (data.get("title", "") or "").strip(),
                "description": (data.get("description", "") or "").strip(),
                "keywords": [k.strip().lower() for k in kws][:12]  # Max 12 keywords
            }
        
        except Exception as e:
            if attempt == 2:
                # Final retry failed
                print(f"Warning: Metadata extraction failed after 3 attempts: {e}")
                raise
            # Exponential backoff before retry
            time.sleep(1.5 * (attempt + 1))
    
    # Should never reach here, but fallback to empty metadata
    return {"title": "", "description": "", "keywords": []}

# ═══════════════════════════════════════════════════════════════
# EMBEDDING GENERATION (Local sentence-transformers)
# ═══════════════════════════════════════════════════════════════
def embed_texts(client: MockOpenAIClient, model: str, texts: List[str]) -> np.ndarray:
    """
    Generate embeddings using local sentence-transformers model.
    
    Args:
        client: MockOpenAIClient (ignored, kept for API compatibility)
        model: Model name (ignored, kept for API compatibility)
        texts: List of strings to embed
    
    Returns:
        np.ndarray: L2-normalized embeddings, shape (n, d), dtype float32
    
    Note:
        This function signature matches the original OpenAI version for
        backward compatibility. The actual embedding happens in embed_texts_local()
        which uses the sentence-transformers model specified in llm_adapter.py.
    """
    return embed_texts_local(texts)

# ═══════════════════════════════════════════════════════════════
# FAISS INDEX MANAGEMENT
# ═══════════════════════════════════════════════════════════════
def ensure_faiss_index(dim: int) -> faiss.IndexIDMap:
    """
    Load existing FAISS index or create new one.
    
    Args:
        dim: Embedding dimension (e.g., 384 for all-MiniLM-L6-v2)
    
    Returns:
        faiss.IndexIDMap: Index supporting custom chunk IDs
    """
    if FAISS_PATH.exists():
        idx = faiss.read_index(str(FAISS_PATH))
        # Ensure it's wrapped in IndexIDMap
        if not isinstance(idx, faiss.IndexIDMap):
            idx = faiss.IndexIDMap(idx)
        return idx
    
    # Create new index
    base = faiss.IndexFlatIP(dim)  # Inner product for cosine similarity
    idx = faiss.IndexIDMap(base)
    faiss.write_index(idx, str(FAISS_PATH))
    return idx

def save_faiss_index(idx: faiss.IndexIDMap):
    """Persist FAISS index to disk."""
    faiss.write_index(idx, str(FAISS_PATH))

# ═══════════════════════════════════════════════════════════════
# SQLITE METADATA STORAGE
# ═══════════════════════════════════════════════════════════════
def db_connect():
    """Connect to SQLite database and ensure table exists."""
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.execute("""
    CREATE TABLE IF NOT EXISTS docs (
      id INTEGER PRIMARY KEY,
      title TEXT,
      keywords TEXT,
      hint TEXT,
      talk_slug TEXT,
      video TEXT
    )""")
    return conn

def list_indexed_ids(conn) -> set:
    """Get set of all chunk IDs currently in database."""
    cur = conn.execute("SELECT id FROM docs")
    return {row[0] for row in cur.fetchall()}

def upsert_doc(conn, rec: Dict):
    """Insert or update document metadata in SQLite."""
    conn.execute(
        "INSERT OR REPLACE INTO docs (id, title, keywords, hint, talk_slug, video) VALUES (?,?,?,?,?,?)",
        (
            rec["id"],
            rec["title"],
            json.dumps(rec["keywords"]),
            rec["hint"],
            rec.get("talk_slug", ""),
            rec.get("video", "")
        )
    )

# ═══════════════════════════════════════════════════════════════
# FLASK WEB APPLICATION
# ═══════════════════════════════════════════════════════════════
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "dev")

# HTML template for upload form
TEMPLATE = """
<!doctype html>
<title>Grand Rounds — Ingestion (Local LLM)</title>
<style>
  body { font-family: system-ui; max-width: 900px; margin: 40px auto; padding: 0 20px; }
  fieldset { margin: 15px 0; padding: 15px; border: 1px solid #ccc; border-radius: 8px; }
  legend { font-weight: bold; padding: 0 10px; }
  input[type="text"], input[type="file"] { width: 100%; padding: 8px; margin: 5px 0; }
  input[type="number"] { width: 120px; padding: 8px; }
  button { background: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
  button:hover { background: #0056b3; }
  .info { background: #e7f3ff; padding: 12px; border-radius: 5px; margin: 15px 0; border-left: 4px solid #007bff; }
  .log { background: #1e1e1e; color: #0f0; padding: 15px; border-radius: 8px; white-space: pre-wrap; font-family: monospace; margin: 20px 0; }
  .error { color: #d00; padding: 10px; background: #fee; border-radius: 5px; margin: 10px 0; }
</style>

<h2>🏥 Grand Rounds — Ingestion (Local LLM)</h2>

<div class="info">
  <strong>ℹ️ Using Local LLM:</strong> {{meta_model}}<br>
  <strong>📊 Embedding Model:</strong> {{emb_model}}
</div>

<form method="post" action="process" enctype="multipart/form-data">
  <fieldset>
    <legend>📋 Talk Metadata</legend>
    <div>
      <label>Title:</label>
      <input name="title" type="text" placeholder="e.g., Acute Myocardial Infarction Management" required>
    </div>
    <div>
      <label>Video Link:</label>
      <input name="video" type="text" placeholder="https://..." required>
    </div>
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
      <div>
        <label>Presenter Name:</label>
        <input name="pname" type="text" placeholder="Dr. Jane Smith" required>
      </div>
      <div>
        <label>Presenter Title:</label>
        <input name="ptitle" type="text" placeholder="Cardiologist, Johns Hopkins" required>
      </div>
    </div>
  </fieldset>

  <fieldset>
    <legend>📄 Source Text</legend>
    <div>
      <label>Upload Transcript (.txt file):</label>
      <input type="file" name="file" accept=".txt" required>
    </div>
    <div>
      <label>Chunk Size (target characters):</label>
      <input name="target" type="number" value="1400" min="400" max="8000">
      <small style="color: #666;"> (recommended: 1200-1800)</small>
    </div>
  </fieldset>

  <fieldset>
    <legend>⚙️ Advanced Options</legend>
    <div>
      <label>
        <input type="checkbox" name="global" checked>
        Use Global Continuity (master files with sequential chunk IDs)
      </label>
    </div>
    <input name="meta_model" type="hidden" value="{{meta_model}}">
    <input name="emb_model" type="hidden" value="{{emb_model}}">
  </fieldset>

  <button type="submit">🚀 Process Transcript</button>
</form>

{% with messages = get_flashed_messages() %}
  {% if messages %}
    <div class="error">
      {% for m in messages %}
        <div>⚠️ {{m}}</div>
      {% endfor %}
    </div>
  {% endif %}
{% endwith %}

{% if log %}
  <div class="log">{{log}}</div>
{% endif %}
"""

@app.route("/", methods=["GET"])
def home():
    """Render upload form."""
    return render_template_string(
        TEMPLATE,
        log="",
        emb_model=DEFAULT_EMBED_MODEL,
        meta_model=DEFAULT_META_MODEL
    )

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for Docker."""
    try:
        # Verify database accessible
        conn = db_connect()
        conn.close()
        return {"status": "healthy", "service": "ingestion"}, 200
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}, 500

@app.route("/process", methods=["POST"])
def process():
    """
    Main ingestion pipeline:
    1. Validate form data
    2. Read uploaded transcript
    3. Chunk text (sentence-aware)
    4. Extract metadata with LLM
    5. Generate embeddings
    6. Index into FAISS + SQLite
    7. Write NDJSON outputs
    """
    try:
        # ────────────────────────────────────────────────────────
        # STEP 1: Extract and validate form data
        # ────────────────────────────────────────────────────────
        title = (request.form.get("title") or "").strip()
        video = (request.form.get("video") or "").strip()
        pname = (request.form.get("pname") or "").strip()
        ptitle = (request.form.get("ptitle") or "").strip()
        target = int(request.form.get("target") or "1400")
        use_global = bool(request.form.get("global"))
        meta_model = (request.form.get("meta_model") or DEFAULT_META_MODEL).strip()
        emb_model = (request.form.get("emb_model") or DEFAULT_EMBED_MODEL).strip()

        if not (title and video and pname and ptitle):
            flash("All metadata fields are required.")
            return redirect(url_for("home"))

        # ────────────────────────────────────────────────────────
        # STEP 2: Read uploaded file
        # ────────────────────────────────────────────────────────
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("Please upload a .txt file.")
            return redirect(url_for("home"))

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tf:
            file.save(tf.name)
            text = read_text(Path(tf.name))
        
        text = flatten_ws(text)  # Normalize whitespace

        # ────────────────────────────────────────────────────────
        # STEP 3: Setup paths and determine chunk ID base
        # ────────────────────────────────────────────────────────
        talk_slug = slugify(title)
        outdir = OUTPUT_ROOT / talk_slug
        ensure_dir(outdir)
        ensure_dir(GLOBAL_DIR)

        grand_path = outdir / "grand_rounds.ndjson"
        index_path = outdir / "index.ndjson"
        master_grand = GLOBAL_DIR / "master_grand_rounds.ndjson"
        master_index = GLOBAL_DIR / "master_index.ndjson"

        # Determine starting chunk number
        chunk_base = 0
        if use_global:
            chunk_base = max_global_chunk(master_index, master_grand, OUTPUT_ROOT)
        else:
            chunk_base = max(
                max_chunk_in_ndjson(grand_path),
                max_chunk_in_ndjson(index_path)
            )

        # ────────────────────────────────────────────────────────
        # STEP 4: Chunk text
        # ────────────────────────────────────────────────────────
        chunks = chunk_by_sentence_budget(text, target_chars=target, grace=400)

        # ────────────────────────────────────────────────────────
        # STEP 5: Extract metadata with LLM
        # ────────────────────────────────────────────────────────
        client = get_client()
        base = {
            "talk": title,
            "talk_slug": talk_slug,
            "video": video,
            "presenter": {"name": pname, "title": ptitle},
        }
        
        grand_records = []
        index_records = []
        new_ids = []
        
        logs = []
        logs.append(f"📚 Talk: {title}")
        logs.append(f"🔖 Slug: {talk_slug}")
        logs.append(f"📊 Total chunks: {len(chunks)}")
        logs.append(f"🔢 Starting from chunk ID: {chunk_base + 1}")
        logs.append("")
        logs.append("🤖 Extracting metadata with local LLM...")

        for i, ck in enumerate(chunks, start=1):
            cid = chunk_base + i
            
            # Call local LLM for metadata
            meta = call_llm_metadata(client, ck, model=meta_model)
            
            # Build grand_rounds record (full content)
            grand_records.append({
                "chunk": cid,
                **base,
                "chunk_title": meta.get("title", ""),
                "description": meta.get("description", ""),
                "keywords": meta.get("keywords", []),
                "content": ck
            })
            
            # Build index record (metadata only)
            index_records.append({
                "chunk": cid,
                "title": meta.get("title", ""),
                "keywords": meta.get("keywords", []),
                "talk_slug": talk_slug
            })
            
            new_ids.append(cid)
            
            # Progress indicator
            if i % 5 == 0:
                logs.append(f"  ✓ Processed {i}/{len(chunks)} chunks...")

        logs.append(f"✅ Metadata extraction complete ({len(chunks)} chunks)")
        logs.append("")

        # ────────────────────────────────────────────────────────
        # STEP 6: Write NDJSON files
        # ────────────────────────────────────────────────────────
        append_ndjson(grand_path, grand_records)
        append_ndjson(index_path, index_records)
        append_ndjson(master_grand, grand_records)
        append_ndjson(master_index, index_records)

        logs.append("📝 Wrote output files:")
        logs.append(f"  • {grand_path.relative_to(OUTPUT_ROOT.parent)}")
        logs.append(f"  • {index_path.relative_to(OUTPUT_ROOT.parent)}")
        logs.append(f"  • {master_grand.relative_to(OUTPUT_ROOT.parent)}")
        logs.append(f"  • {master_index.relative_to(OUTPUT_ROOT.parent)}")
        logs.append("")

        # ────────────────────────────────────────────────────────
        # STEP 7: Generate embeddings and index
        # ────────────────────────────────────────────────────────
        logs.append("🧮 Generating embeddings with local model...")
        
        # Build documents for indexing
        docs = []
        for r in grand_records:
            # Combine description + content for hint (~60 words)
            txt = ((r.get("description") or "") + " " + (r.get("content") or "")).strip()
            hint = " ".join(txt.split()[:60])
            
            # Find matching index record
            idx_row = next((x for x in index_records if x["chunk"] == r["chunk"]), None)
            
            docs.append({
                "id": r["chunk"],
                "title": idx_row.get("title", "") if idx_row else "",
                "keywords": idx_row.get("keywords", []) if idx_row else [],
                "hint": hint,
                "talk_slug": talk_slug,
                "video": video
            })

        # Build text strings for embedding
        texts_to_embed = []
        for d in docs:
            s = f"{d['title']}. Keywords: {', '.join(d['keywords'])}."
            if d["hint"]:
                s += f" Hint: {d['hint']}"
            texts_to_embed.append(s)

        # Generate embeddings (local sentence-transformers)
        vecs = embed_texts(client, emb_model, texts_to_embed)
        dim = vecs.shape[1]
        logs.append(f"  ✓ Generated {len(vecs)} embeddings (dim={dim})")

        # ────────────────────────────────────────────────────────
        # STEP 8: Index into FAISS
        # ────────────────────────────────────────────────────────
        logs.append("🔍 Indexing into FAISS...")
        idx = ensure_faiss_index(dim)
        
        ids_np = np.asarray([d["id"] for d in docs], dtype="int64")
        idx.add_with_ids(vecs, ids_np)
        save_faiss_index(idx)
        
        logs.append(f"  ✓ Added {len(docs)} vectors to index")
        logs.append(f"  📍 Total vectors in index: {idx.ntotal}")

        # ────────────────────────────────────────────────────────
        # STEP 9: Update SQLite metadata
        # ────────────────────────────────────────────────────────
        logs.append("💾 Updating SQLite metadata...")
        conn = db_connect()
        for d in docs:
            upsert_doc(conn, d)
        conn.commit()
        conn.close()
        
        logs.append(f"  ✓ Upserted {len(docs)} records")
        logs.append("")

        # ────────────────────────────────────────────────────────
        # DONE
        # ────────────────────────────────────────────────────────
        logs.append("=" * 60)
        logs.append("✅ INGESTION COMPLETE")
        logs.append("=" * 60)
        logs.append("")
        logs.append("Next steps:")
        logs.append("  1. Open inference UI: http://localhost:5052")
        logs.append("  2. Query your newly indexed content")
        logs.append("")
        logs.append(f"State files:")
        logs.append(f"  • FAISS index: {FAISS_PATH}")
        logs.append(f"  • SQLite DB: {SQLITE_PATH}")

        return render_template_string(
            TEMPLATE,
            log="\n".join(logs),
            emb_model=emb_model,
            meta_model=meta_model
        )

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        flash(f"Error during processing: {str(e)}")
        print("=" * 60)
        print("ERROR DETAILS:")
        print(error_detail)
        print("=" * 60)
        return redirect(url_for("home"))

# ═══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(GLOBAL_DIR)
    app.run(host="0.0.0.0", port=5051, debug=False)