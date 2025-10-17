#!/usr/bin/env python3
"""
common_local.py - Shared utilities for Grand Rounds (LOCAL LLM VERSION)

CHANGES FROM ORIGINAL common.py:
- Removed OpenAI/AzureOpenAI imports and API key requirements
- Uses llm_adapter.py for embeddings (sentence-transformers)
- No external API calls for embeddings
- All other functionality unchanged (FAISS, SQLite, fuzzy search, etc.)
"""

import os
import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

# ═══════════════════════════════════════════════════════════════
# FAISS: Vector similarity search
# ═══════════════════════════════════════════════════════════════
# Windows wheels sometimes expose faiss as faiss_cpu
try:
    import faiss  # type: ignore
except ModuleNotFoundError:
    import faiss_cpu as faiss  # type: ignore

# ═══════════════════════════════════════════════════════════════
# FUZZY MATCHING: String similarity
# ═══════════════════════════════════════════════════════════════
from rapidfuzz import fuzz

# ═══════════════════════════════════════════════════════════════
# LOCAL EMBEDDINGS: No OpenAI dependency
# ═══════════════════════════════════════════════════════════════
from llm_adapter import MockOpenAIClient, embed_texts_local

# ═══════════════════════════════════════════════════════════════
# EMBEDDING CLIENT (Local - no API key needed)
# ═══════════════════════════════════════════════════════════════
def get_embed_client():
    """
    Returns local embedding client (sentence-transformers).
    No API key required. Model name is ignored (configured in llm_adapter.py).
    
    Returns:
        tuple: (client, model_name) where model_name is a placeholder
    """
    return MockOpenAIClient(), "local-embedding-model"

def embed_texts(client, model: str, texts: List[str]) -> np.ndarray:
    """
    Generate embeddings using local sentence-transformers model.
    Returns L2-normalized embeddings (n, d) as float32 array.
    
    Args:
        client: MockOpenAIClient (ignored, kept for API compatibility)
        model: Model name (ignored, kept for API compatibility)
        texts: List of strings to embed
    
    Returns:
        np.ndarray: L2-normalized embeddings, shape (n, d), dtype float32
    
    Note:
        - Uses sentence-transformers model specified in llm_adapter.py
        - Embeddings are already normalized by embed_texts_local()
        - Client and model args kept for backward compatibility with existing code
    """
    return embed_texts_local(texts)

# ═══════════════════════════════════════════════════════════════
# PATHS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════
STATE_DIR = Path(os.environ.get("APP_STATE_DIR", "./var")).resolve()
STATE_DIR.mkdir(parents=True, exist_ok=True)

FAISS_PATH = STATE_DIR / "grand_faiss.index"
SQLITE_PATH = STATE_DIR / "docs.sqlite"

def get_data_root() -> Path:
    """
    Get path to master data files (master_index.ndjson, master_grand_rounds.ndjson).
    
    Returns:
        Path: Absolute path to data root directory
    
    Hierarchy:
        1. Use DATA_ROOT env var if set
        2. Fall back to ./output_gr/_global relative to cwd
    """
    p = os.environ.get("DATA_ROOT")
    if p:
        return Path(p).resolve()
    # Default: sibling project's _global directory
    return (Path.cwd() / "output_gr" / "_global").resolve()

# ═══════════════════════════════════════════════════════════════
# SQLITE: Metadata storage (id, title, keywords, hint, talk_slug, video)
# ═══════════════════════════════════════════════════════════════
def db_connect():
    """
    Connect to SQLite database and ensure table exists.
    
    Returns:
        sqlite3.Connection: Database connection
    
    Schema:
        docs (
            id INTEGER PRIMARY KEY,    -- chunk ID
            title TEXT,                -- chunk title
            keywords TEXT,             -- JSON array of keywords
            hint TEXT,                 -- snippet for preview (~60 words)
            talk_slug TEXT,            -- talk identifier
            video TEXT                 -- video URL
        )
    """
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
    """
    Get set of all chunk IDs currently in the database.
    
    Args:
        conn: SQLite connection
    
    Returns:
        set: Set of integer chunk IDs
    """
    cur = conn.execute("SELECT id FROM docs")
    return {row[0] for row in cur.fetchall()}

def upsert_doc(conn, rec: Dict):
    """
    Insert or update document metadata in SQLite.
    
    Args:
        conn: SQLite connection
        rec: Dict with keys: id, title, keywords (list), hint, talk_slug, video
    
    Note:
        Keywords list is JSON-serialized before storage
    """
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

def fetch_docs(conn, ids: List[int]) -> List[Dict]:
    """
    Fetch documents by list of chunk IDs.
    
    Args:
        conn: SQLite connection
        ids: List of chunk IDs to retrieve
    
    Returns:
        List[Dict]: List of document dicts with deserialized keywords
    """
    if not ids:
        return []
    
    # Build parameterized query: WHERE id IN (?,?,?)
    placeholders = ",".join("?" * len(ids))
    query = f"SELECT id, title, keywords, hint, talk_slug, video FROM docs WHERE id IN ({placeholders})"
    
    cur = conn.execute(query, ids)
    out = []
    for row in cur.fetchall():
        out.append({
            "id": row[0],
            "title": row[1],
            "keywords": json.loads(row[2]) if row[2] else [],
            "hint": row[3] or "",
            "talk_slug": row[4] or "",
            "video": row[5] or "",
        })
    return out

def fetch_all_docs(conn) -> List[Dict]:
    """
    Fetch ALL documents from database.
    
    Args:
        conn: SQLite connection
    
    Returns:
        List[Dict]: All documents with deserialized keywords
    
    Warning:
        Can be slow/memory-intensive for large corpuses (>50K docs)
    """
    cur = conn.execute("SELECT id, title, keywords, hint, talk_slug, video FROM docs")
    out = []
    for row in cur.fetchall():
        out.append({
            "id": row[0],
            "title": row[1],
            "keywords": json.loads(row[2]) if row[2] else [],
            "hint": row[3] or "",
            "talk_slug": row[4] or "",
            "video": row[5] or "",
        })
    return out

# ═══════════════════════════════════════════════════════════════
# FAISS: Vector index management
# ═══════════════════════════════════════════════════════════════
def ensure_faiss_index(dim: int) -> faiss.IndexIDMap:
    """
    Load existing FAISS index or create new one.
    
    Args:
        dim: Embedding dimension (e.g., 384 for all-MiniLM-L6-v2)
    
    Returns:
        faiss.IndexIDMap: Index supporting add_with_ids() for chunk IDs
    
    Index Type:
        IndexFlatIP - exact cosine similarity via inner product on normalized vectors
        Trade-off: O(n) search but 100% recall, perfect for <100K vectors
    """
    if FAISS_PATH.exists():
        idx = faiss.read_index(str(FAISS_PATH))
        # Ensure it's wrapped in IndexIDMap for custom IDs
        if not isinstance(idx, faiss.IndexIDMap):
            idx = faiss.IndexIDMap(idx)
        return idx
    
    # Create new index
    base = faiss.IndexFlatIP(dim)  # Inner Product for cosine similarity (on normalized vectors)
    idmap = faiss.IndexIDMap(base)
    faiss.write_index(idmap, str(FAISS_PATH))
    return idmap

def save_faiss_index(idx: faiss.IndexIDMap):
    """
    Persist FAISS index to disk.
    
    Args:
        idx: FAISS index to save
    
    Note:
        Overwrites existing file atomically (FAISS handles this)
    """
    faiss.write_index(idx, str(FAISS_PATH))

# ═══════════════════════════════════════════════════════════════
# CORPUS LOADING: Read master NDJSON files
# ═══════════════════════════════════════════════════════════════
def load_corpus_records(data_root: Path) -> Dict[int, Dict]:
    """
    Load all chunk metadata from master NDJSON files.
    
    Args:
        data_root: Path to directory containing master_*.ndjson files
    
    Returns:
        Dict[int, Dict]: Mapping of chunk_id -> {id, title, keywords, hint, talk_slug, video}
    
    Files read:
        - master_index.ndjson: titles and keywords per chunk
        - master_grand_rounds.ndjson: descriptions, content, video URLs
    
    Fallback:
        If master files not found, tries per-talk index.ndjson and grand_rounds.ndjson
    """
    idx_path = data_root / "master_index.ndjson"
    grd_path = data_root / "master_grand_rounds.ndjson"
    
    # Fallback to per-talk files if masters don't exist
    if not idx_path.exists():
        idx_path = data_root / "index.ndjson"
        grd_path = data_root / "grand_rounds.ndjson"
    
    if not idx_path.exists():
        raise FileNotFoundError(f"Cannot find index files under {data_root}")

    # Extract hints (~60 words) and video URLs from grand_rounds
    hints, videos = {}, {}
    if grd_path.exists():
        with grd_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    cid = int(r.get("chunk"))
                    
                    # Combine description + content for hint (first 60 words)
                    desc = r.get("description") or ""
                    content = r.get("content") or ""
                    txt = (desc + " " + content).strip()
                    hints[cid] = " ".join(txt.split()[:60])
                    
                    videos[cid] = r.get("video") or ""
                except Exception:
                    # Skip malformed lines silently
                    pass

    # Build main corpus dict from index file
    out: Dict[int, Dict] = {}
    with idx_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                cid = int(r.get("chunk"))
                
                # Normalize keywords: strip whitespace, lowercase, filter empty
                raw_keywords = r.get("keywords") or []
                keywords = [
                    str(k).strip().lower()
                    for k in raw_keywords
                    if str(k).strip()
                ]
                
                out[cid] = {
                    "id": cid,
                    "title": r.get("title", ""),
                    "keywords": keywords,
                    "hint": hints.get(cid, ""),
                    "talk_slug": r.get("talk_slug", ""),
                    "video": videos.get(cid, ""),
                }
            except Exception:
                # Skip malformed lines silently
                pass
    
    return out

# ═══════════════════════════════════════════════════════════════
# HYBRID SEARCH: Vector + Fuzzy string matching
# ═══════════════════════════════════════════════════════════════
def fuzzy_score(query_terms: List[str], doc_title: str, doc_keywords: List[str]) -> float:
    """
    Compute fuzzy string similarity between query and document.
    
    Args:
        query_terms: List of query keywords/terms
        doc_title: Document title string
        doc_keywords: List of document keyword strings
    
    Returns:
        float: Similarity score in [0.0, 1.0]
    
    Algorithm:
        Uses RapidFuzz token_set_ratio:
        - Tokenizes both query and doc
        - Compares unique token sets
        - Insensitive to word order and duplication
    """
    # Join query terms with separator
    q = (" | ".join(query_terms) if query_terms else "").lower()
    
    # Join doc title + keywords with separators
    d = (doc_title + " | " + ", ".join(doc_keywords)).lower()
    
    if not d:
        return 0.0
    
    # If query empty, use doc as both sides (returns 1.0)
    # This prevents division by zero in token_set_ratio
    return fuzz.token_set_ratio(q or d, d) / 100.0

def fuse_scores(vec_score: float, fuzzy: float, alpha: float) -> float:
    """
    Combine vector and fuzzy scores with weighted average.
    
    Args:
        vec_score: Vector similarity (cosine) in [-1, 1] or [0, 1]
        fuzzy: Fuzzy string similarity in [0, 1]
        alpha: Weight for vector score (0.0 = pure fuzzy, 1.0 = pure vector)
    
    Returns:
        float: Fused score, weighted combination
    
    Formula:
        score = α × max(0, vec_score) + (1 - α) × max(0, fuzzy)
    
    Typical alpha values:
        0.5 = balanced hybrid
        0.7 = favor semantic (vector)
        0.3 = favor keyword (fuzzy)
    """
    return alpha * max(0.0, vec_score) + (1.0 - alpha) * max(0.0, fuzzy)