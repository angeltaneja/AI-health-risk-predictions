import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

UPLOAD_DIR = "uploads"
RAG_STORE_DIR = "rag_store"
CHUNKS_FILE = os.path.join(RAG_STORE_DIR, "chunks.json")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RAG_STORE_DIR, exist_ok=True)

MEDICINE_KEYWORDS = {
    "medicine", "medicines", "medication", "medications", "drug", "drugs",
    "tablet", "tablets", "capsule", "capsules", "syrup", "injection",
    "antibiotic", "antibiotics", "antiviral", "antihistamine", "analgesic",
    "antacid", "paracetamol", "acetaminophen", "ibuprofen", "aspirin",
    "metformin", "insulin", "inhaler", "ors", "oseltamivir", "omeprazole",
    "dose", "dosage", "mg", "ml", "prescribe", "prescribed", "prescription",
    "treatment", "therapy", "supplement", "supplements", "zinc", "vitamin",
}

EAT_KEYWORDS = {
    "eat", "eating", "diet", "food", "foods", "recommended", "include",
    "consume", "drink", "fluids", "water", "soup", "broth", "fruits",
    "fruit", "vegetables", "vegetable", "leafy", "spinach", "whole grain",
    "oats", "oatmeal", "rice", "banana", "yogurt", "curd", "probiotic",
    "protein", "lean", "fish", "lentils", "dal", "hydration", "ors",
    "coconut water", "herbal tea", "ginger", "honey", "fiber", "healthy",
}

AVOID_KEYWORDS = {
    "avoid", "do not eat", "don't eat", "not eat", "limit", "restrict",
    "stay away", "refrain", "cut down", "stop", "spicy", "oily", "fried",
    "junk", "processed", "fast food", "alcohol", "caffeine", "coffee",
    "soda", "sugary", "sugar", "high-sugar", "salty", "salt", "sodium",
    "saturated fat", "fatty", "greasy", "smoking", "tobacco", "raw",
    "cold drinks", "dairy",
}


def _load_chunks() -> List[Dict]:
    if not os.path.exists(CHUNKS_FILE):
        return []
    try:
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_chunks(chunks: List[Dict]) -> None:
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)


def _chunk_text(text: str, chunk_size: int = 550, overlap: int = 120) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            # Try to break at sentence or word boundary
            period = text.rfind(". ", start + chunk_size // 2, end)
            if period != -1:
                end = period + 1
            else:
                space = text.rfind(" ", start + chunk_size // 2, end)
                if space != -1:
                    end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def add_pdf(pdf_path: str, filename: str) -> Tuple[int, int]:
    """Extract text from a PDF, chunk it, and store in chunks.json.
    Returns (num_pages, num_chunks_added).
    """
    reader = PdfReader(pdf_path)
    existing = _load_chunks()
    # Replace old chunks if same filename re-uploaded
    existing = [c for c in existing if c.get("source") != filename]

    new_chunks = []
    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk in _chunk_text(page_text):
            new_chunks.append({
                "source": filename,
                "page": page_idx,
                "text": chunk,
            })

    all_chunks = existing + new_chunks
    _save_chunks(all_chunks)
    return len(reader.pages), len(new_chunks)


def list_documents() -> List[Dict]:
    chunks = _load_chunks()
    docs: Dict[str, Dict] = {}
    for c in chunks:
        src = c.get("source", "Unknown")
        if src not in docs:
            docs[src] = {"filename": src, "chunks": 0, "pages": set()}
        docs[src]["chunks"] += 1
        docs[src]["pages"].add(c.get("page", 1))
    return [
        {"filename": d["filename"], "chunks": d["chunks"], "pages": len(d["pages"])}
        for d in docs.values()
    ]


def delete_document(filename: str) -> None:
    chunks = _load_chunks()
    chunks = [c for c in chunks if c.get("source") != filename]
    _save_chunks(chunks)
    pdf_path = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(pdf_path):
        try:
            os.remove(pdf_path)
        except OSError:
            pass


def retrieve(query: str, top_k: int = 5, source_filter: Optional[str] = None) -> List[Dict]:
    chunks = _load_chunks()
    if source_filter and source_filter != "ALL":
        chunks = [c for c in chunks if c.get("source") == source_filter]
    if not chunks:
        return []

    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
        query_vec = vectorizer.transform([query])
        sims = cosine_similarity(query_vec, tfidf_matrix).flatten()
    except ValueError:
        # Fallback if all tokens were stop words
        sims = np.zeros(len(corpus))

    # Keyword overlap boost so short queries like "dengue medicine" match reliably
    query_terms = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
    boosted_scores = []
    for idx, text in enumerate(corpus):
        text_lower = text.lower()
        term_hits = sum(1 for t in query_terms if len(t) > 2 and t in text_lower)
        score = float(sims[idx]) + 0.05 * term_hits
        boosted_scores.append((score, idx))

    boosted_scores.sort(key=lambda x: x[0], reverse=True)
    results = []
    for score, idx in boosted_scores[:top_k]:
        if score > 0 or len(results) == 0:
            item = dict(chunks[idx])
            item["score"] = round(score, 4)
            results.append(item)
    return results


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 12]


def _extract_structured_offline(chunks: List[Dict], query: str) -> Dict:
    medicines: List[str] = []
    what_to_eat: List[str] = []
    what_to_avoid: List[str] = []
    general_notes: List[str] = []

    seen = set()
    for chunk in chunks:
        for sent in _split_sentences(chunk["text"]):
            key = sent.lower()
            if key in seen:
                continue
            seen.add(key)
            s_lower = key

            is_avoid = any(kw in s_lower for kw in AVOID_KEYWORDS)
            is_eat = any(kw in s_lower for kw in EAT_KEYWORDS)
            is_med = any(kw in s_lower for kw in MEDICINE_KEYWORDS)

            if is_med:
                medicines.append(sent)
            if is_avoid:
                what_to_avoid.append(sent)
            elif is_eat:
                what_to_eat.append(sent)
            elif not is_med:
                general_notes.append(sent)

    return {
        "mode": "Offline PDF RAG (TF-IDF + Structured Extraction)",
        "medicines": medicines[:6],
        "what_to_eat": what_to_eat[:6],
        "what_to_avoid": what_to_avoid[:6],
        "summary_points": general_notes[:4],
    }


def _try_gemini_rag(query: str, chunks: List[Dict], api_key: str) -> Optional[Dict]:
    try:
        from google import genai

        context = "\n\n".join(
            f"[{c['source']} - Page {c['page']}]\n{c['text']}" for c in chunks
        )
        prompt = (
            "You are a careful medical & nutrition assistant. Answer ONLY using the provided PDF excerpts.\n"
            "Return valid JSON with keys: 'summary', 'medicines' (list of strings), "
            "'what_to_eat' (list of strings), 'what_to_avoid' (list of strings).\n"
            "If the PDF does not mention a category, return an empty list for that key.\n\n"
            f"User Question: {query}\n\n"
            f"PDF Context:\n{context}"
        )
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        raw = resp.text.strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            return {
                "mode": "Gemini LLM + PDF RAG",
                "medicines": data.get("medicines", []),
                "what_to_eat": data.get("what_to_eat", []),
                "what_to_avoid": data.get("what_to_avoid", []),
                "summary_points": [data.get("summary", "")] if data.get("summary") else [],
            }
    except Exception:
        return None
    return None


def query_rag(
    query: str,
    disease: Optional[str] = None,
    source_filter: Optional[str] = None,
    api_key: Optional[str] = None,
    top_k: int = 6,
) -> Dict:
    full_query = f"{disease} {query}".strip() if disease else query.strip()
    if not full_query:
        full_query = "medicine treatment diet eat avoid"

    # Expand query slightly so retrieval finds both medicine and diet sections
    retrieval_query = f"{full_query} medicine treatment tablet diet food eat avoid"
    chunks = retrieve(retrieval_query, top_k=top_k, source_filter=source_filter)

    if not chunks:
        return {
            "has_results": False,
            "query": full_query,
            "chunks": [],
            "mode": "None",
            "medicines": [],
            "what_to_eat": [],
            "what_to_avoid": [],
            "summary_points": [],
        }

    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    structured = None
    if key:
        structured = _try_gemini_rag(full_query, chunks, key)

    if structured is None:
        structured = _extract_structured_offline(chunks, full_query)

    return {
        "has_results": True,
        "query": full_query,
        "chunks": chunks,
        **structured,
    }
