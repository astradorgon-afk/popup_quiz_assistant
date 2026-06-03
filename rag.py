"""RAG retrieval layer.

Chunk the loaded knowledge text, build a vector index, and retrieve the few
chunks most relevant to a query (the text read off the screen). This replaces
stuffing the whole knowledge base into every request.

Backends, auto-selected:
  1. fastembed  -> local ONNX embeddings (semantic, best quality)
  2. scikit-learn TF-IDF -> lexical fallback (no model download)
  3. none -> caller falls back to full-context
"""

import logging
import re

import numpy as np

log = logging.getLogger("screen-observer")

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text, size=800, overlap=150):
    """Split text into overlapping chunks, preferring paragraph/sentence breaks."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # Prefer to break on a paragraph, then sentence, then space.
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                idx = window.rfind(sep)
                if idx > size // 2:
                    end = start + idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def chunk_files(file_texts, size=800, overlap=150):
    """file_texts: list of (filename, text) -> list of (source, chunk_text)."""
    out = []
    for name, text in file_texts:
        for ch in chunk_text(text, size, overlap):
            out.append((name, ch))
    return out


# --------------------------------------------------------------------------- #
# Retriever backends
# --------------------------------------------------------------------------- #
class _EmbeddingRetriever:
    name = "fastembed"

    def __init__(self, model=DEFAULT_EMBED_MODEL):
        from fastembed import TextEmbedding
        self._embed = TextEmbedding(model)
        self.sources = []
        self.texts = []
        self.matrix = None

    def _vectors(self, texts):
        vecs = np.array(list(self._embed.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def build(self, chunks):
        self.sources = [s for s, _ in chunks]
        self.texts = [t for _, t in chunks]
        self.matrix = self._vectors(self.texts) if self.texts else None

    def query(self, text, k):
        if self.matrix is None:
            return []
        qv = self._vectors([text])[0]
        sims = self.matrix @ qv
        top = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.sources[i], self.texts[i]) for i in top]


class _TfidfRetriever:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self.sources = []
        self.texts = []
        self.matrix = None

    def build(self, chunks):
        self.sources = [s for s, _ in chunks]
        self.texts = [t for _, t in chunks]
        if self.texts:
            self.matrix = self._vectorizer.fit_transform(self.texts)

    def query(self, text, k):
        if self.matrix is None:
            return []
        from sklearn.metrics.pairwise import linear_kernel
        qv = self._vectorizer.transform([text])
        sims = linear_kernel(qv, self.matrix).ravel()
        top = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.sources[i], self.texts[i]) for i in top]


def make_retriever():
    """Return the best available retriever, or None if no backend is installed."""
    try:
        r = _EmbeddingRetriever()
        log.info("RAG backend: fastembed (semantic embeddings)")
        return r
    except Exception as e:
        log.info("fastembed unavailable (%s); trying TF-IDF", e)
    try:
        r = _TfidfRetriever()
        log.info("RAG backend: TF-IDF (lexical)")
        return r
    except Exception as e:
        log.warning("No RAG backend available (%s); using full-context fallback", e)
        return None


# --------------------------------------------------------------------------- #
# High-level helper
# --------------------------------------------------------------------------- #
def format_context(hits):
    """Turn retrieved (score, source, text) hits into a labeled context block."""
    blocks = []
    for score, source, text in hits:
        blocks.append(f"[from {source} | relevance {score:.2f}]\n{text}")
    return "\n\n".join(blocks)


_WORD_RE = re.compile(r"\w+")


def looks_empty(query):
    """True if the OCR'd query has too little signal to retrieve on."""
    return len(_WORD_RE.findall(query or "")) < 2


# --------------------------------------------------------------------------- #
# Local OCR (optional, for the retrieval query — avoids an extra API call)
# --------------------------------------------------------------------------- #
_local_ocr = None
_local_ocr_tried = False


def local_ocr_text(frame_bgr):
    """Transcribe a frame on-device with RapidOCR. Returns text, or None if
    RapidOCR isn't installed / fails."""
    global _local_ocr, _local_ocr_tried
    if _local_ocr is None:
        if _local_ocr_tried:
            return None
        _local_ocr_tried = True
        try:
            from rapidocr_onnxruntime import RapidOCR
            _local_ocr = RapidOCR()
            log.info("Local OCR: RapidOCR ready")
        except Exception as e:
            log.info("Local OCR unavailable (%s); will use vision-API OCR", e)
            return None
    try:
        result, _ = _local_ocr(frame_bgr)
        if not result:
            return ""
        return " ".join(line[1] for line in result)
    except Exception as e:
        log.warning("Local OCR failed: %s", e)
        return None
