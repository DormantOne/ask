#!/usr/bin/env python3
"""
Grand Rounds — Flask Inference (LOCAL LLM VERSION)
===================================================
Search and summarization interface for indexed medical lectures.

FEATURES:
- Hybrid search (vector + fuzzy keyword matching)
- AI query rewriting for medical terminology
- Optional LLM summarization with citations
- Deep mode (includes neighboring chunks for context)
- SSE progress streaming for real-time feedback
- Full chunk text viewer

CHANGES FROM ORIGINAL:
- Uses local LLM (via llm_adapter.py) instead of OpenAI API
- Uses sentence-transformers for embeddings (via common_local.py)
- No OPENAI_API_KEY required
- All text generation happens locally
"""

from flask import Flask, request, jsonify, render_template_string, Response, stream_with_context
import os
import re
import json
import queue
import uuid
import threading
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np

# ═══════════════════════════════════════════════════════════════
# LOCAL SHARED UTILITIES (with local embeddings)
# ═══════════════════════════════════════════════════════════════
from common_local import (
    get_embed_client, embed_texts, db_connect, fetch_all_docs, fetch_docs,
    fuse_scores, STATE_DIR, FAISS_PATH
)

# ═══════════════════════════════════════════════════════════════
# FAISS: Vector similarity search
# ═══════════════════════════════════════════════════════════════
try:
    import faiss  # type: ignore
except ModuleNotFoundError:
    import faiss_cpu as faiss  # type: ignore

# ═══════════════════════════════════════════════════════════════
# FUZZY MATCHING: String similarity
# ═══════════════════════════════════════════════════════════════
from rapidfuzz import fuzz

# ═══════════════════════════════════════════════════════════════
# LOCAL LLM ADAPTER: Replaces OpenAI client
# ═══════════════════════════════════════════════════════════════
from llm_adapter import MockOpenAIClient

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
# Model names for LLM tasks (display only, actual config in llm_adapter.py)
LOCAL_SUMMARY_MODEL = os.environ.get("LOCAL_LLM_MODEL", "gpt-oss:20b")
LOCAL_KEYWORD_MODEL = os.environ.get("LOCAL_LLM_MODEL", "gpt-oss:20b")

# Where to find full text (master NDJSON files)
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./output_gr/_global")).resolve()
MASTER_GRAND = DATA_ROOT / "master_grand_rounds.ndjson"

# Deep summarization limits
DEEP_MAX_SOURCES = 10              # Summarize up to top-10 results
DEEP_NEIGHBOR_RANGE_DEFAULT = 1    # ±1 neighboring chunks by default
DEEP_MAX_WORDS_PER_SOURCE = 400    # Clip long chunks to ~400 words

# ═══════════════════════════════════════════════════════════════
# HTML SINGLE-PAGE APP (Enhanced for Local LLM)
# ═══════════════════════════════════════════════════════════════
HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Grand Rounds — Inference (Local LLM)</title>
  <style>
    :root{
      --ink:#101114; --bg:#f7f8fb; --card:#ffffff; --border:#e7e9f2; --muted:#60646c;
      --accent:#5a7cff; --accent-2:#4765e6; --radius:14px; --shadow:0 10px 30px rgba(16,17,20,.07);
      --success:#10b981; --warning:#f59e0b;
    }
    @media (prefers-color-scheme: dark){
      :root{ --ink:#ecf1fa; --bg:#0d1117; --card:#121826; --border:#1f2633; --muted:#9ca3af; 
             --accent:#7c9bff; --accent-2:#627cf0; --success:#34d399; --warning:#fbbf24; }
    }
    *{box-sizing:border-box}
    body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,Inter,Arial}
    .wrap{max-width:1100px;margin:24px auto;padding:0 16px}
    .panel{background:var(--card);border:1px solid var(--border);border-radius:14px;box-shadow:var(--shadow);padding:16px}
    .row{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
    .row > *{margin:0}
    input[type="text"]{flex:1;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:transparent;color:var(--ink);font-size:15px}
    input[type="number"]{width:90px;padding:8px;border-radius:10px;border:1px solid var(--border);background:transparent;color:var(--ink)}
    label{color:var(--muted);font-size:.9rem;display:flex;align-items:center;gap:4px}
    button{padding:10px 14px;border-radius:10px;border:1px solid var(--border);background:var(--accent);color:white;cursor:pointer;font-weight:500;transition:all 0.2s}
    button:hover{background:var(--accent-2);transform:translateY(-1px)}
    button[disabled]{opacity:.65;cursor:not-allowed;transform:none}
    .subtle{color:var(--muted);font-size:.85rem;margin-top:6px}
    .badge{display:inline-block;padding:2px 8px;border-radius:12px;font-size:.75rem;font-weight:600;background:var(--success);color:white;margin-left:8px}

    /* Answer + progress + results */
    #answer-wrap{display:none;margin-bottom:16px}
    #answer{white-space:pre-wrap;line-height:1.7}
    #progress-wrap{display:none;margin:12px 0}
    #progress-log{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.85rem;line-height:1.5;
                  background:#0b1320;color:#cde4ff;padding:12px;border-radius:10px;max-height:200px;overflow:auto;border:1px solid var(--border)}

    #results{margin-top:10px}
    .hit-card{border:1px solid var(--border);border-radius:12px;padding:14px;margin:12px 0;background:var(--card);transition:box-shadow 0.2s}
    .hit-card:hover{box-shadow:0 4px 12px rgba(0,0,0,0.1)}
    .chip{display:inline-block;padding:.2rem .6rem;border-radius:999px;border:1px solid var(--border);margin:0 6px 6px 0;font-size:.75rem;background:var(--bg)}
    .hit-meta{color:var(--muted);font-size:.8rem;margin-top:4px}
    .expand-btn{margin-top:10px;padding:6px 12px;font-size:.85rem;background:transparent;color:var(--accent);border:1px solid var(--accent)}
    .expand-btn:hover{background:var(--accent);color:white}
    .hit-snippet{margin-top:10px;padding:10px;background:var(--bg);border-radius:8px;font-size:.9rem;line-height:1.6}
    .hit-full{margin-top:10px;padding:12px;background:var(--bg);border-radius:8px;border-left:3px solid var(--accent);font-size:.9rem;line-height:1.6;white-space:pre-wrap}

    .info-banner{background:linear-gradient(135deg, #667eea 0%, #764ba2 100%);color:white;padding:12px 16px;border-radius:10px;margin-bottom:16px;display:flex;align-items:center;gap:10px;font-size:.9rem}
    .info-banner strong{font-weight:600}

    #kwlog-wrap{margin-top:16px}
    #kwlog{background:#1e1e1e;color:#10b981;padding:12px;border-radius:8px;white-space:pre-wrap;font-size:.85rem;line-height:1.6}
  </style>
</head>
<body>
<div class="wrap">
  <h1 style="margin:6px 0 14px;">🏥 Grand Rounds — Inference <span class="badge">LOCAL LLM</span></h1>

  <div class="info-banner">
    <span style="font-size:1.5rem">🤖</span>
    <div>
      <strong>Running locally:</strong> All AI processing happens on your machine. 
      No data leaves your system.
    </div>
  </div>

  <div class="panel" style="margin-bottom:12px;">
    <div class="row" style="gap:8px 12px;">
      <input id="q" type="text" placeholder="Ask a clinical question (e.g., management of acute MI)"/>
      <label>alpha<input id="alpha" type="number" step="0.05" min="0" max="1" value="0.7" title="0=pure fuzzy, 1=pure vector"/></label>
      <label>topk<input id="topk" type="number" value="12" min="1" max="50" title="Number of results"/></label>
      <label title="Generate AI summary"><input id="summarize" type="checkbox"/> Summarize</label>
      <label title="Include neighboring chunks"><input id="deep" type="checkbox"/> Deep</label>
      <label title="Neighbor range">±<input id="nbr" type="number" min="0" max="3" value="1" style="width:60px"/></label>
      <label title="Show live progress"><input id="enable_sse" type="checkbox"/> Live</label>
      <button id="searchBtn">🔍 Search</button>
    </div>
    <div class="subtle">
      Index: <span id="indexPath">{{index_path}}</span> • 
      Model: {{llm_model}}
    </div>
  </div>

  <!-- Answer on top -->
  <section id="answer-wrap" class="panel">
    <h2 style="margin:0 0 10px;font-size:1.3rem">📋 Answer</h2>
    <div id="answer"></div>
  </section>

  <!-- Thinking feed -->
  <section id="progress-wrap" class="panel">
    <div id="progress-log"></div>
  </section>

  <!-- Results -->
  <section id="results"></section>

  <!-- Keyword log (debug/teaching aid) -->
  <section id="kwlog-wrap" class="panel" style="display:none;">
    <h3 style="margin:0 0 10px;font-size:1.1rem">🔍 AI Query Analysis</h3>
    <pre id="kwlog"></pre>
  </section>
</div>

<script>
  // ────────────────────────────────────────────────────────────
  // UI WIRING
  // ────────────────────────────────────────────────────────────
  const btn = document.getElementById('searchBtn');
  const resultsEl = document.getElementById('results');
  const ansWrap = document.getElementById('answer-wrap');
  const ansEl = document.getElementById('answer');
  const progWrap = document.getElementById('progress-wrap');
  const progLog = document.getElementById('progress-log');
  const kwlogWrap = document.getElementById('kwlog-wrap');
  const kwlogEl = document.getElementById('kwlog');

  function escapeHtml(s){ 
    return (s??'').replace(/[&<>"']/g, m=>({ 
      '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' 
    }[m])); 
  }
  
  function logStep(s){
    progWrap.style.display='block';
    const t = new Date().toLocaleTimeString();
    progLog.textContent += `[${t}] ${s}\n`;
    progLog.scrollTop = progLog.scrollHeight;
  }

  function collectForm(){
    return {
      q: document.getElementById('q').value.trim(),
      alpha: parseFloat(document.getElementById('alpha').value || '0.7'),
      topk: parseInt(document.getElementById('topk').value || '12'),
      summarize: document.getElementById('summarize').checked,
      deep: document.getElementById('deep').checked,
      nbr: parseInt(document.getElementById('nbr').value || '1'),
      enable_sse: document.getElementById('enable_sse').checked
    };
  }

  async function doSearch() {
    // Freeze button
    btn.disabled = true;
    btn.dataset.label = btn.textContent;
    btn.textContent = '🤔 Thinking…';
    resultsEl.innerHTML = '';
    ansWrap.style.display = 'none';
    ansEl.textContent = '';
    kwlogWrap.style.display = 'none';
    kwlogEl.textContent = '';
    progLog.textContent = '';
    progWrap.style.display = 'block';

    // Client-side progress (instant feedback)
    logStep('🧮 Preparing query...');

    const payload = collectForm();
    try {
      // Optional SSE for live progress
      let sse;
      if (payload.enable_sse) {
        const ticketRes = await fetch('search_ticket', {
          method:'POST', 
          headers:{'Content-Type':'application/json'}, 
          body: JSON.stringify({})
        });
        if (!ticketRes.ok) {
          logStep(`⚠️ Live progress disabled (HTTP ${ticketRes.status})`);
        } else {
          const {ticket} = await ticketRes.json();
          sse = new EventSource(`progress_stream?ticket=${encodeURIComponent(ticket)}`);
          sse.onmessage = (e)=>{ if(e.data){ logStep(e.data); } };
          payload.ticket = ticket;
        }
      }

      const res = await fetch('search', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify(payload)
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      // Show synthesized answer on top (if present)
      if (data.answer && data.answer.trim().length) {
        ansEl.textContent = data.answer;
        ansWrap.style.display = 'block';
        ansWrap.scrollIntoView({behavior:'smooth', block:'start'});
      }

      // Show keyword log (optional)
      if (data.kwlog && data.kwlog.trim().length){
        kwlogEl.textContent = data.kwlog;
        kwlogWrap.style.display = 'block';
      }

      // Render results list
      resultsEl.innerHTML = '';
      if (!data.hits || data.hits.length === 0) {
        resultsEl.innerHTML = '<div class="panel" style="text-align:center;padding:40px;color:var(--muted)">No results found. Try different keywords or reduce alpha.</div>';
      } else {
        (data.hits || []).forEach(hit => {
          const card = document.createElement('article');
          card.className = 'hit-card';
          card.innerHTML = `
            <div class="hit-head">
              <strong style="font-size:1.05rem">${escapeHtml(hit.title || 'Untitled')}</strong>
              <div class="hit-meta">
                <span style="color:var(--accent);font-weight:600">score ${(hit.score ?? 0).toFixed(3)}</span> 
                (vec: ${(hit.vec ?? 0).toFixed(3)}, fuzz: ${(hit.fuz ?? 0).toFixed(3)}) • 
                id ${hit.id}
                ${hit.talk_slug ? ' • ' + escapeHtml(hit.talk_slug) : ''}
                ${hit.video ? ' • <a href="'+escapeHtml(hit.video)+'" target="_blank" style="color:var(--accent)">📹 video</a>' : ''}
              </div>
              <div class="hit-keywords" style="margin-top:6px">
                ${(hit.keywords||[]).map(k=>`<span class="chip">${escapeHtml(k)}</span>`).join('')}
              </div>
              <button class="expand-btn" data-id="${hit.id}">📄 Show full chunk</button>
            </div>
            <div class="hit-snippet">${escapeHtml(hit.snippet || '(no preview)')}</div>
            <div class="hit-full" id="full-${hit.id}" style="display:none;"></div>
          `;
          resultsEl.appendChild(card);
        });
      }

      // Attach expand handlers (event delegation)
      resultsEl.onclick = async (e)=>{
        const b = e.target.closest('.expand-btn');
        if (!b) return;
        const id = b.dataset.id;
        const fullEl = document.getElementById(`full-${id}`);
        
        if (fullEl.dataset.loaded === '1') {
          // Toggle visibility
          fullEl.style.display = (fullEl.style.display === 'none') ? 'block' : 'none';
          b.textContent = fullEl.style.display === 'none' ? '📄 Show full chunk' : '📄 Hide full chunk';
          return;
        }
        
        // Load full chunk
        b.disabled = true; 
        b.textContent = '⏳ Loading…';
        try {
          const r = await fetch(`chunk/${encodeURIComponent(id)}`);
          if (!r.ok) throw new Error('Failed to load');
          const j = await r.json();
          fullEl.textContent = j.full_text || '(empty chunk)';
          fullEl.dataset.loaded = '1';
          fullEl.style.display = 'block';
          b.disabled = false; 
          b.textContent = '📄 Hide full chunk';
        } catch(err) {
          fullEl.textContent = `❌ Error loading chunk: ${err.message}`;
          fullEl.style.display = 'block';
          b.disabled = false;
          b.textContent = '📄 Show full chunk';
        }
      };

      logStep('✅ Done.');
      if (sse) sse.close();

    } catch (err) {
      logStep(`❌ Error: ${err.message}`);
      resultsEl.innerHTML = `<div class="panel" style="background:var(--warning);color:white;padding:20px;border-radius:10px">
        <strong>⚠️ Search failed:</strong> ${escapeHtml(err.message)}
      </div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = btn.dataset.label || '🔍 Search';
    }
  }

  btn.addEventListener('click', doSearch);
  
  // Enter to search
  document.getElementById('q').addEventListener('keydown', e => { 
    if(e.key==='Enter'){ 
      e.preventDefault(); 
      doSearch(); 
    }
  });
</script>
</body>
</html>
"""

# ═══════════════════════════════════════════════════════════════
# FLASK APPLICATION
# ═══════════════════════════════════════════════════════════════
app = Flask(__name__)

# ═══════════════════════════════════════════════════════════════
# HEALTH CHECK
# ═══════════════════════════════════════════════════════════════
@app.get("/health")
def health():
    """Health check endpoint for Docker/monitoring."""
    try:
        idx = open_faiss()
        return {
            "status": "healthy",
            "service": "inference",
            "index_vectors": idx.ntotal,
            "index_path": str(FAISS_PATH)
        }, 200
    except Exception as e:
        return {
            "status": "unhealthy",
            "service": "inference",
            "error": str(e)
        }, 500

# ═══════════════════════════════════════════════════════════════
# FAISS INDEX MANAGEMENT
# ═══════════════════════════════════════════════════════════════
def open_faiss() -> faiss.IndexIDMap:
    """
    Load FAISS index from disk.
    
    Returns:
        faiss.IndexIDMap: Loaded index
    
    Raises:
        RuntimeError: If index not found (need to run ingestion first)
    """
    if not FAISS_PATH.exists():
        raise RuntimeError(
            f"FAISS index not found at {FAISS_PATH}. "
            "Run ingestion first (http://localhost:5051)"
        )
    
    idx = faiss.read_index(str(FAISS_PATH))
    
    # Ensure it's wrapped in IndexIDMap for custom chunk IDs
    if not isinstance(idx, faiss.IndexIDMap):
        idx = faiss.IndexIDMap(idx)
    
    return idx

# ═══════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════
def re_split_words(s: str) -> List[str]:
    """Split string into words, removing punctuation."""
    return [w for w in re.split(r"[^a-zA-Z0-9]+", s) if w]

# ═══════════════════════════════════════════════════════════════
# LOCAL LLM CLIENT (No API key needed)
# ═══════════════════════════════════════════════════════════════
def get_local_client() -> MockOpenAIClient:
    """
    Get local LLM client. No API key required.
    
    Returns:
        MockOpenAIClient: Client that routes to local LLM
    
    Note:
        This replaces the original get_openai_client() that required OPENAI_API_KEY
    """
    return MockOpenAIClient()

# ═══════════════════════════════════════════════════════════════
# AI QUERY REWRITING & KEYWORD EXTRACTION
# ═══════════════════════════════════════════════════════════════
def propose_keywords_and_question(user_q: str) -> dict:
    """
    Use local LLM to rewrite query and extract ranked keywords.
    
    Args:
        user_q: Original user question
    
    Returns:
        dict with keys:
            - rewritten_question: str (medical terminology enhanced)
            - keywords: List[dict] with term, weight (0-1), and why
    
    Process:
        1. Send query to local LLM with instructions for medical rewriting
        2. Ask for JSON response with rewritten question + ranked keywords
        3. Normalize weights to sum to 1.0
        4. Sort by weight descending
        5. Fallback to simple word splitting on error
    
    Example output:
        {
            "rewritten_question": "acute myocardial infarction management protocols",
            "keywords": [
                {"term": "stemi", "weight": 0.25, "why": "primary condition"},
                {"term": "reperfusion", "weight": 0.20, "why": "key treatment"},
                ...
            ]
        }
    """
    client = get_local_client()
    
    sys_prompt = (
        "Given a user question, rewrite it with specific medical terminology "
        "for searching a clinical lecture corpus. "
        "Then propose 8–15 ranked keywords/phrases with weights (sum≈1). "
        "Focus on: clinical entities, diagnostic tests, therapies, conditions, contexts.\n\n"
        "Return strict JSON with keys:\n"
        "- rewritten_question: string\n"
        "- keywords: array of {term: string, weight: number, why: string}\n\n"
        "Example: {\"rewritten_question\": \"...\", \"keywords\": [{\"term\": \"...\", \"weight\": 0.2, \"why\": \"...\"}]}"
    )
    
    try:
        resp = client.chat.completions.create(
            model=LOCAL_KEYWORD_MODEL,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_q}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        
        data = json.loads(resp.choices[0].message.content)
        kws = data.get("keywords", [])
        
        # Clean and normalize keywords
        cleaned = []
        wsum = 0.0
        
        for k in kws:
            term = (k.get("term", "") or "").strip().lower()
            if not term:
                continue
            
            # Clamp weight to [0, 1]
            w = float(k.get("weight", 0.0))
            w = max(0.0, min(1.0, w))
            
            why = (k.get("why", "") or "").strip()
            cleaned.append({"term": term, "weight": w, "why": why})
            wsum += w
        
        # Normalize weights to sum to 1.0
        if wsum > 0:
            for k in cleaned:
                k["weight"] = k["weight"] / wsum
        
        # Sort by weight descending
        cleaned.sort(key=lambda x: x["weight"], reverse=True)
        
        return {
            "rewritten_question": (data.get("rewritten_question", "") or user_q).strip(),
            "keywords": cleaned
        }
    
    except Exception as e:
        # Fallback: simple word splitting
        print(f"Warning: Query rewriting failed: {e}")
        print("Falling back to simple keyword extraction")
        
        terms = [t.lower() for t in re_split_words(user_q) if len(t) > 2][:10]
        if not terms:
            terms = ["anemia"]  # Ultimate fallback
        
        w = 1.0 / len(terms)
        return {
            "rewritten_question": user_q,
            "keywords": [{"term": t, "weight": w, "why": "fallback"} for t in terms]
        }

# ═══════════════════════════════════════════════════════════════
# WEIGHTED FUZZY MATCHING
# ═══════════════════════════════════════════════════════════════
def weighted_fuzzy_score(doc_title: str, doc_keywords: List[str], ranked_terms: List[dict]) -> float:
    """
    Compute fuzzy string similarity with weighted keywords.
    
    Args:
        doc_title: Document title string
        doc_keywords: List of document keyword strings
        ranked_terms: List of dicts with term, weight, why
    
    Returns:
        float: Weighted similarity score in [0.0, 1.0]
    
    Algorithm:
        For each ranked keyword:
            1. Compute fuzzy match score vs document (title + keywords)
            2. Multiply by keyword weight
            3. Sum all weighted scores
    """
    # Combine document text
    d = (doc_title + " | " + ", ".join(doc_keywords)).lower()
    
    if not d or not ranked_terms:
        return 0.0
    
    total = 0.0
    for item in ranked_terms:
        term = item["term"]
        w = float(item["weight"])
        
        # Fuzzy match this keyword against document
        s = fuzz.token_set_ratio(term, d) / 100.0
        total += w * s
    
    # Clamp to [0, 1]
    return max(0.0, min(1.0, total))

# ═══════════════════════════════════════════════════════════════
# FULL-TEXT RETRIEVAL (for deep mode & chunk viewer)
# ═══════════════════════════════════════════════════════════════
def iter_ndjson(path: Path):
    """
    Generator: yield JSON objects from NDJSON file.
    Skips malformed lines silently.
    """
    if not path.exists():
        return
    
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue  # Skip malformed lines

def clip_words(text: str, max_words: int) -> str:
    """Truncate text to max_words, appending ellipsis if clipped."""
    w = (text or "").split()
    if len(w) <= max_words:
        return " ".join(w)
    return " ".join(w[:max_words]) + " …"

def gather_full_sources(top_ids: List[int], neighbor_range: int) -> List[Dict]:
    """
    Gather full text for top results + their neighbors.
    
    Args:
        top_ids: List of chunk IDs from search results
        neighbor_range: How many chunks before/after to include (e.g., ±1)
    
    Returns:
        List of dicts with: id, title, content (clipped), hint, talk_slug, video
    
    Algorithm:
        1. Build target set: top_ids + neighbors (id±k for k in 1..neighbor_range)
        2. Scan master_grand_rounds.ndjson for matching chunk IDs
        3. Extract and clip content to DEEP_MAX_WORDS_PER_SOURCE
        4. Return in order: each top_id, then its neighbors
    
    Note:
        Neighbors provide context for chunks that might be split mid-concept
    """
    if neighbor_range < 0:
        neighbor_range = 0
    
    # Build target set of chunk IDs
    target: set[int] = set(top_ids)
    for cid in top_ids:
        for k in range(1, neighbor_range + 1):
            target.add(cid - k)
            target.add(cid + k)
    
    # Scan master file for matching chunks
    found: Dict[int, Dict] = {}
    for obj in iter_ndjson(MASTER_GRAND):
        try:
            cid = int(obj.get("chunk"))
        except Exception:
            continue
        
        if cid not in target:
            continue
        
        # Extract fields
        title = (obj.get("chunk_title") or obj.get("title") or "").strip()
        content = obj.get("content") or ""
        desc = obj.get("description") or ""
        hint = (desc + " " + content).strip()
        
        found[cid] = {
            "id": cid,
            "title": title,
            "content": clip_words(content, DEEP_MAX_WORDS_PER_SOURCE),
            "hint": clip_words(hint, 80),
            "talk_slug": obj.get("talk_slug", ""),
            "video": obj.get("video", "")
        }
        
        # Early exit if we found everything
        if len(found) >= len(target):
            break
    
    # Preserve order: top_ids first, then neighbors
    ordered: List[Dict] = []
    seen: set[int] = set()
    
    def maybe_add(xid: int):
        """Helper: add chunk if found and not already added."""
        if xid in seen:
            return
        if xid in found:
            ordered.append(found[xid])
            seen.add(xid)
    
    # Add in order: primary result, then its neighbors
    for cid in top_ids:
        maybe_add(cid)
        if neighbor_range > 0:
            # Add preceding neighbors
            for k in range(1, neighbor_range + 1):
                maybe_add(cid - k)
            # Add following neighbors
            for k in range(1, neighbor_range + 1):
                maybe_add(cid + k)
    
    return ordered

def lookup_chunk_by_id(chunk_id: int) -> Optional[Dict]:
    """
    Find single chunk by ID in master_grand_rounds.ndjson.
    
    Args:
        chunk_id: Chunk ID to find
    
    Returns:
        Dict with id and text, or None if not found
    """
    for obj in iter_ndjson(MASTER_GRAND):
        try:
            cid = int(obj.get("chunk"))
        except Exception:
            continue
        
        if cid == chunk_id:
            return {
                "id": cid,
                "text": obj.get("content") or obj.get("text") or ""
            }
    
    return None

# ═══════════════════════════════════════════════════════════════
# LLM SUMMARIZATION WITH CITATIONS
# ═══════════════════════════════════════════════════════════════
def summarize_with_refs(question: str, sources: List[dict], deep: bool) -> str:
    """
    Generate clinical summary with inline citations using local LLM.
    
    Args:
        question: Rewritten user question
        sources: List of source dicts (id, title, content/hint, talk_slug, video)
        deep: If True, includes full content; if False, only hints
    
    Returns:
        str: Markdown-formatted summary with [id] citations
    
    System Prompt Strategy:
        - Emphasize clinical accuracy and source fidelity
        - Require inline citations [id] for all claims
        - Request structured format (intro + bullet points)
        - Encourage noting conflicting evidence
        - Focus on actionable clinical guidance
    
    Example Output:
        Introduction paragraph summarizing key points.
        
        • First recommendation with decision points [42][51]
        • Second approach with thresholds [51][63]
        • Alternative strategy when applicable [63]
        
        Note: Evidence is mixed regarding X [42] vs Y [51].
    """
    client = get_local_client()
    
    sys_prompt = (
        "You are a careful clinical summarizer. Your task:\n\n"
        "1. Synthesize an answer STRICTLY from the provided sources\n"
        "2. Cite sources with bracketed IDs like [42] inline after each claim\n"
        "3. DO NOT invent facts or add information not in sources\n"
        "4. Prefer stepwise recommendations with decision points, thresholds, alternatives\n"
        "5. If evidence is mixed or conflicting, explicitly note this\n"
        "6. Format: Short intro paragraph + 6-12 bullet points\n"
        "7. Focus on actionable clinical guidance\n\n"
        "Remember: Every specific claim needs a [id] citation immediately after it."
    )
    
    # Build source payload (limit to top N sources)
    srcs = []
    for s in sources[:DEEP_MAX_SOURCES]:
        item = {
            "id": s["id"],
            "title": s.get("title", ""),
            "talk_slug": s.get("talk_slug", ""),
            "video": s.get("video", "")
        }
        
        if deep:
            # Deep mode: include full content (clipped)
            item["content"] = s.get("content", "")
        else:
            # Shallow mode: only hints
            item["hint"] = s.get("hint", "")
        
        srcs.append(item)
    
    # Build prompt
    prompt = (
        f"Question:\n{question}\n\n"
        f"Sources (JSON):\n{json.dumps(srcs, ensure_ascii=False, indent=2)}"
    )
    
    try:
        resp = client.chat.completions.create(
            model=LOCAL_SUMMARY_MODEL,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
        )
        
        return resp.choices[0].message.content.strip()
    
    except Exception as e:
        return f"❌ Summarizer error: {e}\n\nPlease check your local LLM is running and accessible."

# ═══════════════════════════════════════════════════════════════
# FLASK ROUTES
# ═══════════════════════════════════════════════════════════════

@app.get("/")
def home():
    """Render search interface SPA."""
    return render_template_string(
        HTML,
        index_path=str(FAISS_PATH),
        llm_model=LOCAL_SUMMARY_MODEL
    )

@app.get("/chunk/<int:chunk_id>")
def get_chunk(chunk_id: int):
    """
    API endpoint: Get full text for a specific chunk.
    
    Args:
        chunk_id: Chunk ID to retrieve
    
    Returns:
        JSON: {id, full_text} or {error} with 404
    """
    rec = lookup_chunk_by_id(chunk_id)
    if not rec:
        return jsonify({"error": "Chunk not found"}), 404
    
    return jsonify({"id": chunk_id, "full_text": rec["text"]})

# ═══════════════════════════════════════════════════════════════
# SSE PROGRESS STREAMING (for live feedback)
# ═══════════════════════════════════════════════════════════════
_progress_queues: Dict[str, "queue.Queue[Optional[str]]"] = {}

def new_ticket() -> str:
    """Create new SSE ticket for progress streaming."""
    t = str(uuid.uuid4())
    _progress_queues[t] = queue.Queue()
    return t

def push_progress(ticket: Optional[str], msg: str):
    """Push progress message to SSE stream."""
    if not ticket:
        return
    q = _progress_queues.get(ticket)
    if q:
        q.put(msg)

def close_progress(ticket: Optional[str]):
    """Close SSE stream by pushing None."""
    if not ticket:
        return
    q = _progress_queues.pop(ticket, None)
    if q:
        q.put(None)

@app.post("/search_ticket")
def create_ticket():
    """API endpoint: Create SSE ticket for progress streaming."""
    return jsonify({"ticket": new_ticket()})

@app.get("/progress_stream")
def progress_stream():
    """
    SSE endpoint: Stream progress messages to client.
    
    Query params:
        ticket: UUID from /search_ticket
    
    Returns:
        Server-sent events stream
    """
    ticket = request.args.get("ticket", "")
    q = _progress_queues.get(ticket)
    
    if not q:
        return "No ticket found", 404
    
    def gen():
        """Generator for SSE stream."""
        yield "retry: 1000\n\n"  # Reconnect delay
        while True:
            msg = q.get()  # Blocks until message available
            if msg is None:
                break  # Stream closed
            yield f"data: {msg}\n\n"
    
    return Response(stream_with_context(gen()), mimetype="text/event-stream")

# ═══════════════════════════════════════════════════════════════
# MAIN SEARCH API
# ═══════════════════════════════════════════════════════════════
@app.post("/search")
def api_search():
    """
    Main search endpoint (used by SPA).
    
    Request JSON:
        - q: Query string
        - alpha: Vector/fuzzy fusion weight (0-1)
        - topk: Number of results
        - summarize: Boolean, generate LLM summary
        - deep: Boolean, include neighboring chunks
        - nbr: Neighbor range (±k chunks)
        - ticket: Optional SSE ticket for progress
    
    Returns:
        JSON: {hits, answer, kwlog}
    
    Pipeline:
        1. Parse request parameters
        2. AI query rewriting + keyword extraction
        3. Vector search (FAISS)
        4. Fuzzy matching
        5. Hybrid fusion (vector + fuzzy)
        6. Optional: LLM summarization with citations
        7. Return results + answer + keyword log
    """
    body = request.get_json(force=True) or {}
    
    # ────────────────────────────────────────────────────────────
    # STEP 1: Parse request parameters
    # ────────────────────────────────────────────────────────────
    q = (body.get("q") or "").strip()
    alpha = float(body.get("alpha", 0.7))
    topk = int(body.get("topk", 12))
    summarize = bool(body.get("summarize"))
    deep = bool(body.get("deep"))
    
    try:
        nbr = int(body.get("nbr", DEEP_NEIGHBOR_RANGE_DEFAULT))
    except Exception:
        nbr = DEEP_NEIGHBOR_RANGE_DEFAULT
    
    ticket = body.get("ticket")

    # Validate query
    if not q:
        return jsonify({
            "error": "Empty query",
            "hits": [],
            "answer": "",
            "kwlog": ""
        }), 400

    # ────────────────────────────────────────────────────────────
    # STEP 2: Load FAISS index
    # ────────────────────────────────────────────────────────────
    try:
        idx = open_faiss()
    except Exception as e:
        return jsonify({
            "error": str(e),
            "hits": [],
            "answer": "",
            "kwlog": ""
        }), 500

    # Progress helper
    def step(s: str):
        push_progress(ticket, s)

    # ────────────────────────────────────────────────────────────
    # STEP 3: AI query rewriting + keyword extraction
    # ────────────────────────────────────────────────────────────
    step("🤖 Rewriting query with local LLM…")
    
    kw_obj = propose_keywords_and_question(q)
    rq = kw_obj["rewritten_question"]
    ranked = kw_obj["keywords"]
    
    # Build keyword log for debugging/teaching
    kw_lines = [f"Original: {q}", f"Rewritten: {rq}", "", "Ranked keywords:"]
    for i, k in enumerate(ranked, 1):
        kw_lines.append(f"{i:2d}. {k['term']:<30} (w={k['weight']:.3f})  — {k['why']}")
    kwlog = "\n".join(kw_lines)

    # ────────────────────────────────────────────────────────────
    # STEP 4: Vector search (FAISS)
    # ────────────────────────────────────────────────────────────
    step("🔍 Vector search…")
    
    client, emb_model = get_embed_client()
    q_vec = embed_texts(client, emb_model, [rq])

    # Search FAISS (retrieve more than topk for reranking)
    nprobe = min(max(50, topk * 10), max(1, idx.ntotal))
    D, I = idx.search(q_vec, nprobe)

    # Map inner product scores to [0, 1] for smoother fusion
    def _ip01(x: float) -> float:
        """Map inner product from [-1,1] to [0,1]."""
        return max(0.0, min(1.0, 0.5 * (x + 1.0)))
    
    vec_scores = {
        int(doc_id): _ip01(score)
        for score, doc_id in zip(D[0].tolist(), I[0].tolist())
        if doc_id != -1  # FAISS uses -1 for empty slots
    }

    # ────────────────────────────────────────────────────────────
    # STEP 5: Collect candidate documents
    # ────────────────────────────────────────────────────────────
    step("📚 Collecting candidates…")
    
    conn = db_connect()
    
    if idx.ntotal <= 2000:
        # Small corpus: fetch all docs
        docs = fetch_all_docs(conn)
    else:
        # Large corpus: fetch top vector results + margin
        ids = list(vec_scores.keys())[:max(300, topk * 15)]
        docs = fetch_docs(conn, ids)
    
    conn.close()

    # ────────────────────────────────────────────────────────────
    # STEP 6: Weighted fuzzy matching + fusion
    # ────────────────────────────────────────────────────────────
    step("⚖️ Fuzzy re-rank…")
    
    fused = []
    for d in docs:
        # Ensure keywords is a list
        d_kws = d["keywords"]
        if isinstance(d_kws, str):
            try:
                d_kws = json.loads(d_kws)
            except Exception:
                d_kws = [d_kws]
        
        # Compute fuzzy score using weighted keywords
        fuz = weighted_fuzzy_score(d["title"], d_kws, ranked)
        
        # Get vector score (default 0 if not in vector results)
        vec = vec_scores.get(d["id"], 0.0)
        
        # Fuse scores: α×vector + (1-α)×fuzzy
        score = fuse_scores(vec, fuz, alpha)
        
        if score > 0:
            fused.append((score, vec, fuz, {**d, "keywords": d_kws}))
    
    # Sort by fused score descending
    fused.sort(key=lambda x: x[0], reverse=True)

    # ────────────────────────────────────────────────────────────
    # STEP 7: Build result hits (for JSON response)
    # ────────────────────────────────────────────────────────────
    hits = []
    for score, vec, fuz, d in fused[:topk]:
        # Build snippet (truncate hint if too long)
        hint = d.get("hint", "")
        snippet = hint[:300] + ("…" if len(hint) > 300 else "") if hint else ""
        
        hits.append({
            "id": int(d["id"]),
            "title": d["title"],
            "keywords": list(d["keywords"]),
            "snippet": snippet,
            "talk_slug": d.get("talk_slug", ""),
            "video": d.get("video", ""),
            "score": float(f"{score:.3f}"),
            "vec": float(f"{vec:.3f}"),
            "fuz": float(f"{fuz:.3f}")
        })

    # ────────────────────────────────────────────────────────────
    # STEP 8: Optional LLM summarization
    # ────────────────────────────────────────────────────────────
    answer_text = ""
    
    try:
        if summarize and hits:
            step("📝 Preparing sources…")
            top_ids = [h["id"] for h in hits[:DEEP_MAX_SOURCES]]
            
            if deep:
                # Deep mode: gather full text + neighbors
                srcs = gather_full_sources(top_ids, neighbor_range=nbr)
                step("🧠 Synthesizing answer (deep mode)…")
                
                if srcs:
                    answer_text = summarize_with_refs(rq, srcs, deep=True)
                else:
                    answer_text = "(No sources available to summarize.)"
            else:
                # Shallow mode: use only hints
                srcs = []
                for h in hits[:DEEP_MAX_SOURCES]:
                    srcs.append({
                        "id": h["id"],
                        "title": h["title"],
                        "hint": h.get("snippet", ""),
                        "talk_slug": h.get("talk_slug", ""),
                        "video": h.get("video", "")
                    })
                
                step("🧠 Synthesizing answer…")
                
                if srcs:
                    answer_text = summarize_with_refs(rq, srcs, deep=False)
                else:
                    answer_text = "(No sources available to summarize.)"
    
    except Exception as e:
        answer_text = f"❌ Summarization failed: {e}"
        print(f"Summarization error: {e}")
    
    finally:
        step("📦 Packaging results…")
        
        # Gentle delay so client receives final message before close
        threading.Timer(0.2, lambda: close_progress(ticket)).start()

    # ────────────────────────────────────────────────────────────
    # STEP 9: Return results
    # ────────────────────────────────────────────────────────────
    return jsonify({
        "hits": hits,
        "answer": answer_text,
        "kwlog": kwlog
    })

# ═══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Note: debug=False to avoid SSE jitter from auto-reload
    app.run(host="0.0.0.0", port=5052, debug=False)