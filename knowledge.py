"""Load a folder of reference files into one text context block.

Supported: .txt .md and code files (read as text), .pdf, .docx, .pptx.
Drop files into the knowledge/ folder; load_knowledge() concatenates their text.
"""

import logging
import os

log = logging.getLogger("screen-observer")

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".log",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".yaml", ".yml",
    ".html", ".css", ".java", ".c", ".cpp", ".h", ".cs", ".go",
    ".rb", ".php", ".sh", ".ps1", ".sql", ".xml",
}


def _read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _read_pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path):
    import docx
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def _read_pptx(path):
    from pptx import Presentation
    prs = Presentation(path)
    chunks = []
    for i, slide in enumerate(prs.slides, 1):
        chunks.append(f"[Slide {i}]")
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in para.runs)
                    if text.strip():
                        chunks.append(text)
    return "\n".join(chunks)


def extract_file(path):
    """Return extracted text for one file, or None if unsupported/failed."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            return _read_pdf(path)
        if ext == ".docx":
            return _read_docx(path)
        if ext == ".pptx":
            return _read_pptx(path)
        if ext in TEXT_EXTS:
            return _read_text(path)
    except Exception as e:
        log.warning("Could not read %s: %s", os.path.basename(path), e)
        return None
    log.info("Skipping unsupported file: %s", os.path.basename(path))
    return None


def load_files(folder):
    """Load all supported files in folder as a list of (filename, text)."""
    if not os.path.isdir(folder):
        return []
    out = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        text = extract_file(path)
        if text and text.strip():
            out.append((name, text.strip()))
            log.info("Loaded knowledge file: %s (%d chars)", name, len(text))
    return out


def load_knowledge(folder, max_chars=0):
    """Load all supported files in folder into one labeled text block.

    max_chars > 0 truncates the combined context (newest-file priority is not
    applied; files are read in sorted order). Returns (text, file_count).
    """
    if not os.path.isdir(folder):
        return "", 0

    parts = []
    count = 0
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        text = extract_file(path)
        if text and text.strip():
            parts.append(f"===== FILE: {name} =====\n{text.strip()}")
            count += 1
            log.info("Loaded knowledge file: %s (%d chars)", name, len(text))

    combined = "\n\n".join(parts)
    if max_chars and len(combined) > max_chars:
        log.warning("Knowledge truncated from %d to %d chars (raise MAX_CONTEXT_CHARS)",
                    len(combined), max_chars)
        combined = combined[:max_chars]
    return combined, count
