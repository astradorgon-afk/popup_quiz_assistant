"""Screen Assistant — press a hotkey to capture your screen, read the text on it,
and answer using your own reference files (knowledge/ folder) as the source.

Pipeline: hotkey -> grab screen -> send image + reference text to a multimodal
LLM -> show the answer in an always-on-top overlay.

Configure via a .env file (copy .env.example) or CLI flags. See README.md.
"""

import argparse
import base64
import logging
import os
import re
import sys
import threading
import time

import cv2
import numpy as np
import requests
from PIL import Image, ImageEnhance, ImageGrab

from knowledge import load_files
from rag import chunk_files, make_retriever, format_context, looks_empty, local_ocr_text

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional; env vars / CLI flags still work.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("screen-observer")

WINDOW_NAME = "Screen Assistant"

# Reused across calls for HTTP keep-alive (skips repeat TLS handshakes).
SESSION = requests.Session()

DEFAULT_PROMPT = (
    "You are a personal assistant looking at a screenshot of the user's screen. "
    "Read any question, task, code, or text visible in the image. Answer it "
    "directly and concisely. Use ONLY the REFERENCE MATERIAL below as your source "
    "of truth when it is relevant; if the answer isn't in the references, say so "
    "and answer from general knowledge. If the screen shows a multiple-choice "
    "question, state the correct option."
)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def get_config():
    """Resolve config from CLI flags, falling back to env vars, then defaults."""
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Screen Assistant — answer screen questions from your files")
    p.add_argument("--source", choices=["screen", "camera"],
                   default=os.getenv("SOURCE", "screen"),
                   help="Frame source: 'screen' = grab this PC's display, "
                        "'camera' = capture card / webcam device")
    p.add_argument("--device", type=int, default=int(os.getenv("CAPTURE_DEVICE", "0")),
                   help="Capture card device index (camera source only)")
    p.add_argument("--mode", choices=["openai", "generic"],
                   default=os.getenv("API_MODE", "openai"),
                   help="API request format")
    p.add_argument("--endpoint", default=os.getenv("API_ENDPOINT", ""),
                   help="LLM API endpoint URL")
    p.add_argument("--api-key", default=os.getenv("API_KEY", ""),
                   help="API key (Bearer token) for openai mode")
    p.add_argument("--model", default=os.getenv("MODEL", "gpt-4o"),
                   help="Model name (openai mode)")
    p.add_argument("--prompt", default=(os.getenv("PROMPT") or DEFAULT_PROMPT),
                   help="Instruction prompt")
    p.add_argument("--resize-width", type=int, default=int(os.getenv("RESIZE_WIDTH", "1536")),
                   help="Downscale frame to this width before sending (0 = off)")
    p.add_argument("--knowledge-dir", default=(os.getenv("KNOWLEDGE_DIR") or "knowledge"),
                   help="Folder of reference files to load")
    p.add_argument("--max-context-chars", type=int, default=int(os.getenv("MAX_CONTEXT_CHARS", "60000")),
                   help="Cap on combined reference text (full-context fallback only)")
    p.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "4")),
                   help="Number of reference chunks to retrieve per query")
    p.add_argument("--no-rag", action="store_true",
                   default=os.getenv("RAG", "on").lower() in ("off", "0", "false", "no"),
                   help="Disable retrieval; send full knowledge text instead")
    p.add_argument("--rag-min-chars", type=int, default=int(os.getenv("RAG_MIN_CHARS", "8000")),
                   help="Below this knowledge size, skip retrieval and send full "
                        "text in one call (faster). Above it, use RAG.")
    p.add_argument("--no-local-ocr", action="store_true",
                   default=os.getenv("LOCAL_OCR", "on").lower() in ("off", "0", "false", "no"),
                   help="Don't use local OCR for the retrieval query (use a vision API call)")
    p.add_argument("--hotkey", default=os.getenv("HOTKEY", "ctrl+alt+a"),
                   help="Global hotkey to capture + answer")
    cfg = p.parse_args()

    # Resolve a relative knowledge dir against the script location, not the cwd.
    if not os.path.isabs(cfg.knowledge_dir):
        cfg.knowledge_dir = os.path.join(here, cfg.knowledge_dir)

    if not cfg.endpoint:
        p.error("No API endpoint set. Use --endpoint or set API_ENDPOINT in .env")
    return cfg


# --------------------------------------------------------------------------- #
# Capture + preprocess
# --------------------------------------------------------------------------- #
def capture_frame(cap):
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to capture frame")
    return frame


def grab_screen():
    """Grab the current display as a BGR frame (no capture card needed)."""
    img = ImageGrab.grab()  # full primary screen, RGB
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def preprocess_frame(frame, resize_width):
    """Downscale + grayscale + contrast boost to cut bandwidth and sharpen text."""
    if resize_width and frame.shape[1] > resize_width:
        scale = resize_width / frame.shape[1]
        new_size = (resize_width, int(frame.shape[0] * scale))
        frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pil_img = Image.fromarray(gray)
    enhanced = ImageEnhance.Contrast(pil_img).enhance(1.5)
    return np.array(enhanced)


# --------------------------------------------------------------------------- #
# LLM calls
# --------------------------------------------------------------------------- #
OCR_PROMPT = (
    "Transcribe the question, task, or main text visible in this screenshot. "
    "Output only the transcribed text, no commentary."
)


def _encode(frame):
    ok, img_encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame")
    return img_encoded.tobytes()


def _chat_vision(text, img_bytes, cfg, max_tokens):
    """One OpenAI-compatible chat-completions vision call. Returns the reply text."""
    b64 = base64.b64encode(img_bytes).decode("ascii")
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    payload = {
        "model": cfg.model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
        "max_tokens": max_tokens,
    }
    r = SESSION.post(cfg.endpoint, headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ocr_screen(img_bytes, cfg):
    """Cheap vision call to transcribe on-screen text — used as the retrieval query."""
    return _chat_vision(OCR_PROMPT, img_bytes, cfg, max_tokens=300)


def answer(img_bytes, cfg, context):
    """Final answer call: instruction + retrieved context + the screenshot."""
    if context:
        text = f"{cfg.prompt}\n\n===== REFERENCE MATERIAL (retrieved) =====\n{context}"
    else:
        text = f"{cfg.prompt}\n\n(No relevant reference material found.)"
    return _chat_vision(text, img_bytes, cfg, max_tokens=800)


def _send_generic(img_bytes, cfg):
    """Multipart upload fallback; expects JSON with a 'description' field."""
    r = SESSION.post(cfg.endpoint, files={"image": img_bytes}, timeout=60)
    r.raise_for_status()
    return r.json().get("description", "(no 'description' field in response)")


# --------------------------------------------------------------------------- #
# Text cleanup (markdown -> plain) for the panel
# --------------------------------------------------------------------------- #
_MD_RE = [
    (re.compile(r"\*\*(.+?)\*\*"), r"\1"),            # **bold**
    (re.compile(r"__(.+?)__"), r"\1"),               # __bold__
    (re.compile(r"(?<!\*)\*(?!\*)(.+?)\*"), r"\1"),  # *italic*
    (re.compile(r"`{1,3}([^`]*)`{1,3}"), r"\1"),     # `code`
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),    # # headings
    (re.compile(r"^\s*[-*]\s+", re.M), "• "),        # bullets
]


def _clean_markdown(text):
    for pattern, repl in _MD_RE:
        text = pattern.sub(repl, text)
    return text.strip()


# --------------------------------------------------------------------------- #
# Pipeline (runs on a worker thread)
# --------------------------------------------------------------------------- #
def build_index(cfg):
    """Load files, chunk, and build a retriever. Returns (retriever, full_text, kcount)."""
    files = load_files(cfg.knowledge_dir)
    kcount = len(files)
    full_text = "\n\n".join(f"===== FILE: {n} =====\n{t}" for n, t in files)
    if cfg.max_context_chars and len(full_text) > cfg.max_context_chars:
        full_text = full_text[:cfg.max_context_chars]

    retriever = None
    if files and not cfg.no_rag:
        chunks = chunk_files(files)
        retriever = make_retriever()
        if retriever is not None:
            retriever.build(chunks)
            log.info("RAG index: %d chunks from %d file(s)", len(chunks), kcount)
    return retriever, full_text, kcount


def run_pipeline(frame, cfg, retriever, full_text):
    """Turn a captured frame into an answer string. Blocking; call off the UI thread."""
    pre = preprocess_frame(frame, cfg.resize_width)
    img_bytes = _encode(pre)

    if cfg.mode == "generic":
        return _send_generic(img_bytes, cfg)

    # RAG only when the library is too big for one call; else a single call is faster.
    if retriever is not None and len(full_text) > cfg.rag_min_chars:
        query = None
        if not cfg.no_local_ocr:
            query = local_ocr_text(frame)
        if query is None:
            query = ocr_screen(img_bytes, cfg)  # extra API call fallback
        log.info("Query: %s", (query or "").replace("\n", " ")[:100])
        context = ""
        if not looks_empty(query):
            hits = retriever.query(query, cfg.top_k)
            context = format_context(hits)
            log.info("Retrieved %d chunk(s): %s", len(hits),
                     ", ".join(f"{s}:{sc:.2f}" for sc, s, _ in hits))
        return answer(img_bytes, cfg, context)

    return answer(img_bytes, cfg, full_text)


# --------------------------------------------------------------------------- #
# Tkinter UI — floating ball (collapsed) + scrollable panel (expanded)
# --------------------------------------------------------------------------- #
import queue
import tkinter as tk
from tkinter.scrolledtext import ScrolledText

BALL_SIZE = 42
BALL_ALPHA = 0.72       # ball is a bit see-through; panel is opaque
PANEL_W = 470
PANEL_H = 540
KEY_COLOR = "#ff00ff"   # transparency key (made see-through on Windows)
BG = "#15151a"
HEADER_BG = "#23232b"
ACCENT = "#7CFC9A"
TEXT_FG = "#d8ffd8"


class AssistantApp:
    def __init__(self, root, cfg, cap, retriever, full_text):
        self.root = root
        self.cfg = cfg
        self.cap = cap
        self.retriever = retriever
        self.full_text = full_text
        self.busy = False
        self._moved = False
        self._topmost_tick = 0

        self.jobs = queue.Queue()
        self.results = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

        root.title("Screen Assistant")
        root.overrideredirect(True)            # borderless: no taskbar, no alt-tab
        root.attributes("-topmost", True)
        root.configure(bg=KEY_COLOR)
        try:
            root.attributes("-transparentcolor", KEY_COLOR)  # Windows: ball corners vanish
        except tk.TclError:
            pass

        sw = root.winfo_screenwidth()
        self._x = sw - PANEL_W - 30
        self._y = 70
        root.geometry(f"+{self._x}+{self._y}")

        self._build_ball()
        self._build_panel()
        self.collapsed = True
        self._show_ball()

        root.bind("<Escape>", lambda e: self.collapse())
        self.root.after(80, self._poll)
        self.root.after(120, self._reassert_topmost)

    # ---- widgets ----
    def _build_ball(self):
        self.ball = tk.Canvas(self.root, width=BALL_SIZE, height=BALL_SIZE,
                              bg=KEY_COLOR, highlightthickness=0)
        self.ball.create_oval(3, 3, BALL_SIZE - 3, BALL_SIZE - 3,
                              fill="#1f6f43", outline=ACCENT, width=2)
        self.ball.create_text(BALL_SIZE // 2, BALL_SIZE // 2, text="WD",
                              fill="white", font=("Segoe UI", 12, "bold"))
        for ev, fn in (("<Button-1>", self._press), ("<B1-Motion>", self._drag),
                       ("<ButtonRelease-1>", self._ball_release)):
            self.ball.bind(ev, fn)

    def _build_panel(self):
        self.panel = tk.Frame(self.root, bg=BG, highlightthickness=1,
                              highlightbackground="#3a3a44")
        header = tk.Frame(self.panel, bg=HEADER_BG, height=30)
        header.pack(fill="x")
        title = tk.Label(header, text="Screen Assistant", bg=HEADER_BG,
                         fg=ACCENT, font=("Segoe UI", 10, "bold"))
        title.pack(side="left", padx=10, pady=4)
        for w in (header, title):
            w.bind("<Button-1>", self._press)
            w.bind("<B1-Motion>", self._drag)

        btn_kw = dict(bg=HEADER_BG, fg="#cccccc", bd=0, relief="flat",
                      activebackground="#333", activeforeground="white",
                      font=("Segoe UI", 11, "bold"), cursor="hand2", padx=8)
        tk.Button(header, text="✕", command=self.quit_app, **btn_kw).pack(side="right")
        tk.Button(header, text="—", command=self.collapse, **btn_kw).pack(side="right")
        tk.Button(header, text="Ask", command=self.start_capture,
                  bg="#2d6a4f", fg="white", bd=0, relief="flat",
                  activebackground="#3d8a6f", activeforeground="white",
                  font=("Segoe UI", 9, "bold"), cursor="hand2", padx=8).pack(side="right", padx=4)

        self.text = ScrolledText(self.panel, wrap="word", bg=BG, fg=TEXT_FG,
                                 insertbackground=TEXT_FG, bd=0,
                                 font=("Segoe UI", 12), padx=12, pady=10,
                                 width=46, height=22)
        self.text.pack(fill="both", expand=True)
        self._set_text(f"Ready. Press {self.cfg.hotkey} anytime, "
                       f"click the ball, or hit Ask.")
        self.text.configure(state="disabled")

    # ---- state ----
    def _show_ball(self):
        self.panel.pack_forget()
        self.ball.pack()
        self.collapsed = True
        try:
            self.root.attributes("-alpha", BALL_ALPHA)
        except tk.TclError:
            pass
        self._keep_pos()

    def expand(self):
        self.ball.pack_forget()
        self.panel.pack(fill="both", expand=True)
        try:
            self.root.attributes("-alpha", 1.0)
        except tk.TclError:
            pass
        self.root.geometry(f"{PANEL_W}x{PANEL_H}+{self._x}+{self._y}")
        self.collapsed = False

    def collapse(self):
        self._show_ball()

    def _keep_pos(self):
        # Let the window shrink-to-fit (ball) but keep its position.
        self.root.geometry(f"+{self._x}+{self._y}")

    def _set_text(self, msg):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", _clean_markdown(msg))
        self.text.see("1.0")
        self.text.configure(state="disabled")

    # ---- drag / click ----
    def _press(self, e):
        self._ox = e.x_root - self.root.winfo_x()
        self._oy = e.y_root - self.root.winfo_y()
        self._moved = False

    def _drag(self, e):
        self._moved = True
        self._x = e.x_root - self._ox
        self._y = e.y_root - self._oy
        self.root.geometry(f"+{self._x}+{self._y}")

    def _ball_release(self, e):
        if not self._moved:        # a click, not a drag -> ask about the screen
            self.start_capture()

    # ---- capture + worker ----
    def start_capture(self):
        if self.busy:
            return
        self.busy = True
        self.expand()
        self._set_text("Reading screen...")
        self.root.update_idletasks()
        # Hide ourselves so we don't screenshot the panel over the question.
        self.root.withdraw()
        self.root.after(120, self._grab)

    def _grab(self):
        try:
            frame = grab_screen() if self.cfg.source == "screen" else capture_frame(self.cap)
            err = None
        except Exception as e:  # capture failure
            frame, err = None, e
        finally:
            self.root.deiconify()
            self.root.overrideredirect(True)
            self.root.attributes("-topmost", True)
            self.root.geometry(f"{PANEL_W}x{PANEL_H}+{self._x}+{self._y}")
        if err is not None:
            self.busy = False
            self._set_text(f"[Capture error] {err}")
            return
        self._set_text("Thinking...")
        self.jobs.put(frame)

    def _worker(self):
        while True:
            frame = self.jobs.get()
            t0 = time.time()
            try:
                result = run_pipeline(frame, self.cfg, self.retriever, self.full_text)
                log.info("Answer (%.1fs): %s", time.time() - t0,
                         result.replace("\n", " ")[:120])
            except requests.RequestException as e:
                log.warning("API call failed: %s", e)
                result = f"[API error] {e}"
            except Exception as e:
                log.warning("Pipeline error: %s", e)
                result = f"[Error] {e}"
            self.results.put(result)

    def _poll(self):
        try:
            while True:
                result = self.results.get_nowait()
                self.busy = False
                self.expand()
                self._set_text(result)
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _reassert_topmost(self):
        # Some apps steal the top spot; nudge it back periodically.
        try:
            self.root.attributes("-topmost", True)
        except tk.TclError:
            pass
        self.root.after(2000, self._reassert_topmost)

    def quit_app(self):
        try:
            self.root.destroy()
        finally:
            os._exit(0)


def main():
    cfg = get_config()

    retriever, full_text, kcount = build_index(cfg)
    log.info("%d reference file(s) loaded", kcount)

    if retriever is not None and len(full_text) > cfg.rag_min_chars and not cfg.no_local_ocr:
        local_ocr_text(np.zeros((8, 8, 3), np.uint8))  # pre-warm local OCR

    cap = None
    if cfg.source == "camera":
        cap = cv2.VideoCapture(cfg.device)
        if not cap.isOpened():
            log.error("Failed to open capture device %s", cfg.device)
            sys.exit(1)

    root = tk.Tk()
    app = AssistantApp(root, cfg, cap, retriever, full_text)

    try:
        import keyboard
        keyboard.add_hotkey(cfg.hotkey, lambda: root.after(0, app.start_capture))
        log.info("Hotkey ready: %s", cfg.hotkey)
    except Exception as e:
        log.warning("Global hotkey unavailable (%s). Click the ball to ask instead.", e)

    log.info("Ready. Ball is top-right, always on top. Click it or press %s.", cfg.hotkey)
    try:
        root.mainloop()
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()
