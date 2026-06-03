# Screen Assistant

A personal assistant that **reads the text on your screen and answers using your
own files as the knowledge base**. Press a hotkey → it screenshots your display,
OCRs the question/text, and answers from the reference files you dropped in the
`knowledge/` folder. The answer appears in an always-on-top overlay.

```
[ your screen ] --hotkey--> screenshot --+
                                          |--> multimodal LLM --> answer overlay
[ knowledge/ files ] --> reference text --+
```

## How to use (quick start)

1. `pip install -r requirements.txt`
2. Drop your reference files into the `knowledge/` folder (PDF, txt, md, docx, pptx, code).
3. Set `API_KEY` / `MODEL` in `.env` (see **Configure**).
4. `python popup.py`
5. Look at any window with a question on it, press **`K+P`** → the answer pops up.
6. Press `q` in the overlay (or `Ctrl+C` in the terminal) to quit.

## Knowledge base

Everything in `knowledge/` is loaded as the assistant's source of truth at
startup. Supported: `.txt .md .pdf .docx .pptx` and common code files
(`.py .js .json .yaml ...`). Restart `popup.py` after adding or changing files.

## RAG retrieval (default)

Instead of stuffing every file into every request, the app builds a **vector
index** of your files at startup and retrieves only the most relevant pieces per
question. This scales to large libraries and keeps token cost low.

Flow on each hotkey press:

1. **OCR** — a quick vision call transcribes the question/text on your screen.
2. **Retrieve** — that text is embedded and matched against your files; the top
   `TOP_K` chunks are selected (semantic similarity).
3. **Answer** — the screenshot **+ only those chunks** go to the model.

Retrieval backend, auto-selected:

- **fastembed** — local ONNX embeddings (`BAAI/bge-small-en-v1.5`, ~130 MB,
  downloaded once, then fully offline). Semantic, best quality. Default.
- **scikit-learn TF-IDF** — lexical fallback if `fastembed` isn't installed
  (`pip install scikit-learn`).
- If neither is available, it falls back to full-context (whole files, capped by
  `MAX_CONTEXT_CHARS`).

Tuning:

- `TOP_K` (default 4) — more chunks = more context, more tokens.
- `RAG=off` (or `--no-rag`) — disable retrieval, send full text instead. Fine for
  a few small files; wasteful for large ones.
- `MAX_CONTEXT_CHARS` — only used by the full-context fallback.

## Two ways to feed it

- **`SOURCE=screen`** (default) — grabs **this PC's own display**. No capture card, no hardware. Simplest. Note: it runs on this machine, so it has a footprint here — use this when you just want to analyze your own screen.
- **`SOURCE=camera`** — reads a capture card / webcam (`CAPTURE_DEVICE` index). Use this for the zero-footprint setup: a second "Observer" PC watching a separate Host machine's HDMI (see *Hardware setup* below).

## Features

- Screen-grab source (Pillow) **or** live capture via OpenCV from any device index.
- Frame preprocessing: downscale + grayscale + contrast boost (saves bandwidth/tokens, sharpens text).
- Two API modes:
  - **`openai`** — OpenAI-compatible chat-completions vision API. Works with OpenAI cloud (GPT-4o) **and** local servers: LM Studio, Ollama, vLLM, LocalAI.
  - **`generic`** — original multipart image upload; expects JSON `{"description": "..."}`.
- On-demand: a **global hotkey** triggers capture + answer (no constant polling/cost).
- Answers from **your files** — PDF / Word / PowerPoint / Markdown / text / code.
- Always-on-top overlay with word-wrapped text.
- Errors (API/capture) are logged and shown without crashing.
- Press **`q`** in the overlay window (or `Ctrl+C`) to quit.

## Requirements

- Python 3.9+
- Dependencies in `requirements.txt`.
- (Optional) a USB HDMI capture card — only for `SOURCE=camera`.

## Install

```powershell
pip install -r requirements.txt
```

## Configure

Copy the example env file and edit it:

```powershell
Copy-Item .env.example .env
```

Then set your values in `.env`:

| Variable        | Meaning                                                        | Example                                       |
|-----------------|----------------------------------------------------------------|-----------------------------------------------|
| `API_MODE`      | `openai` or `generic`                                          | `openai`                                      |
| `API_ENDPOINT`  | Full URL of the LLM endpoint                                   | `https://api.openai.com/v1/chat/completions`  |
| `API_KEY`       | Bearer token (openai mode; blank for most local servers)       | `sk-...`                                       |
| `MODEL`         | Model name (openai mode)                                       | `gpt-4o`                                       |
| `PROMPT`        | Instruction prompt (blank = built-in assistant prompt)         | *(blank)*                                      |
| `SOURCE`        | `screen` (grab this PC) or `camera` (capture card/webcam)      | `screen`                                       |
| `CAPTURE_DEVICE`| Capture card device index (camera source only)                 | `0`                                            |
| `KNOWLEDGE_DIR` | Folder of reference files (relative to the script)             | `knowledge`                                    |
| `RAG`           | `on` = retrieve top chunks, `off` = send full text             | `on`                                           |
| `TOP_K`         | Chunks retrieved per question (RAG on)                         | `4`                                            |
| `RAG_MIN_CHARS` | Below this knowledge size, answer in one call (skip retrieval) | `8000`                                         |
| `LOCAL_OCR`     | `on` = transcribe screen on-device (keeps RAG at 1 API call)   | `on`                                           |
| `MAX_CONTEXT_CHARS` | Cap on text for the full-context fallback (`0` = no cap)   | `60000`                                        |
| `HOTKEY`        | Global hotkey to capture + answer                              | `k+p`                                          |
| `RESIZE_WIDTH`  | Downscale screenshot width before sending (`0` = off)          | `1536`                                         |

### Endpoints for local models

| Server     | Endpoint                                      |
|------------|-----------------------------------------------|
| LM Studio  | `http://localhost:1234/v1/chat/completions`   |
| Ollama     | `http://localhost:11434/v1/chat/completions`  |
| vLLM       | `http://localhost:8000/v1/chat/completions`   |

For local servers, leave `API_KEY` blank (or any dummy value) and set `MODEL`
to a vision model you have pulled (e.g. `llava`, `llama3.2-vision`, `qwen2-vl`).

## Hardware setup

1. **Split the signal** — connect the Host PC's HDMI out to the capture card. Plug the capture card's USB end into the Observer PC.
2. **Clone the display** — on the Host PC set display mode to *Duplicate* (or use an HDMI splitter if you have no spare port).
3. **Find the device index** — usually `0`. If you have multiple cameras/cards, try `1`, `2`, ...

## Run

Using `.env`:

```powershell
python popup.py
```

Then press the hotkey (`K+P`) over whatever you want answered. If the global
hotkey can't register, focus the overlay window and press **SPACE**.

Override anything from the CLI (flags beat `.env`):

```powershell
# Different hotkey + bigger reference budget
python popup.py --hotkey ctrl+shift+space --max-context-chars 120000

# Use a capture card instead of the local screen
python popup.py --source camera --device 1
```

See all options:

```powershell
python popup.py --help
```

## Speed

The slow part is the network round-trip to the model (~2.5s each); on cloud,
model size barely changes this. So the app minimizes round-trips to **one API
call per question**:

- **Small knowledge** (< `RAG_MIN_CHARS`): skip retrieval, send the screenshot +
  all your text in a single call. ~1.3s.
- **Large knowledge**: transcribe the screen with **local OCR** (on-device, no
  API call), retrieve the relevant chunks, then one answer call. ~3.8s.

Measured ~3.4x faster than the naive two-call (OCR-then-answer) approach.
HTTP keep-alive (`requests.Session`) avoids repeat TLS handshakes.

If you want it even leaner for a tiny knowledge base, you're already on the
single-call path. For a very large base, lower `TOP_K` to send fewer chunks.

## How it works

1. You press the hotkey.
2. The app screenshots your display (or grabs a capture-card frame), resizes →
   grayscale → contrast, JPEG-encodes it.
3. If the knowledge base is large: local OCR reads the screen, those words are
   embedded, and the top `TOP_K` chunks are retrieved. (Small base: skipped.)
4. **One answer call** sends the screenshot + context (retrieved chunks or full
   text) to the model.
5. The answer is drawn in the overlay. Repeat anytime; `q` quits.

## Files

- `popup.py` — main app (capture, hotkey, OCR→retrieve→answer, overlay).
- `knowledge.py` — loads/extracts text from `knowledge/` (PDF, docx, pptx, text, code).
- `rag.py` — chunking + vector retrieval (fastembed / TF-IDF backends).
- `knowledge/` — drop your reference files here.
- `list_devices.py` — probe capture-card indices (camera source only).
- `.env` — your config + API key (keep private).

## Troubleshooting

| Symptom                          | Fix                                                                 |
|----------------------------------|---------------------------------------------------------------------|
| `Failed to open capture device`  | Wrong `--device` index, or card in use by another app. Try `1`/`2`. |
| Overlay blank / no text          | Check the log line `Analysis: ...`; verify endpoint + key.          |
| `API call failed` repeating      | Bad endpoint/key, server down, or model isn't vision-capable.       |
| Black/garbled frames             | Host display not set to *Duplicate*, or HDCP-protected source.      |
| High CPU                         | Increase `FRAME_INTERVAL`, lower `RESIZE_WIDTH`.                     |

## Notes

- `.env` holds your API key — do not commit it. Only `.env.example` is meant to be shared.
- The overlay is intended for the Observer screen only; it never touches the host.
