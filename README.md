# VectraLab : [deployed here](https://vectralab.streamlit.app)

AI image editing studio and semantic visual search platform. Upload images, edit them with natural language prompts, one-click presets, quick geometry transforms, or precision tone sliders, track every version non-destructively, and search your library by description.

[![Python](https://img.shields.io/badge/Python-3.12+-38BDF8?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-00E5FF?style=for-the-badge&logo=streamlit&logoColor=white)](https://vectralab.streamlit.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![VectorDB](https://img.shields.io/badge/Vector_Store-Chroma_%7C_FAISS_%7C_JSON-8B5CF6?style=for-the-badge)](https://www.trychroma.com/)
[![Pillow](https://img.shields.io/badge/Imaging-Pillow_%2B_GenAI-10E8A6?style=for-the-badge)](https://python-pillow.org/)

---

## Contents

- [Preview](#preview)
- [Problem & Approach](#problem--approach)
- [Architecture](#architecture)
- [Studio Tabs & Features](#studio-tabs--features)
- [Supported Edit Commands](#supported-edit-commands)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [REST API Reference](#rest-api-reference)
- [Running Tests](#running-tests)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)

---

## Preview

![VectraLab Dashboard](docs/screenshots/dashboard_overview.png)

---

## Problem & Approach

Traditional photo editors demand manual masks, adjustment layers, and steep learning curves. Organizing large visual libraries also breaks down once filenames stop describing what is inside the image.

**VectraLab** combines both workflows in a single dark frosted-glass workspace:
- **Search by meaning**: auto-generates captions, tags, moods, and 384-dim embeddings (or OpenAI/Gemini embeddings when keys are provided) so queries like `"sunset beach"` or `"coffee desk"` find the right asset immediately.
- **Edit with language or sliders**: chains multiple natural language transforms, curated presets, geometry actions, and manual tone sliders into immutable version snapshots with one-click restore.
- **Works offline out-of-the-box**: zero API keys required to launch, search, edit, version, or export.

---

## Architecture

```mermaid
flowchart LR
    A["Client Interfaces<br/>Streamlit (app.py) · Web SPA (frontend/)"] --> B["Core Engine<br/>FastAPI (server.py) · Typed Exceptions"]
    B --> C["Storage Manager<br/>backend/storage.py"]
    B --> D["Search Engine<br/>backend/search.py"]
    B --> E["AI Edit Engine<br/>backend/editor.py"]
    C --> F["data/images/<br/>originals · versions · thumbnails"]
    D --> G["Embeddings<br/>OpenAI · Gemini · Local 384d"]
    G --> H["Vector Store<br/>ChromaDB · FAISS · JSON"]
    E --> I["Prompts · Presets · Tone<br/>DALL-E / Gemini / PIL"]
    I --> F
```

Extended diagrams: [architecture_diagram.md](architecture_diagram.md).

---

## Studio Tabs & Features

| Tab | Features |
| --- | --- |
| **Library** | Natural language search bar with configurable **Min Search Score** threshold slider, matched term reason chips, callback-powered quick-search chips (`Sunset`, `Mountain`, `Beach`, `Coffee`, `Golden Retriever`, `Portrait`), **Sort By**, **Tag Filter**, and 1-click **Open in Studio**. |
| **Studio** | Side-by-side **Original (v0) vs Active** preview, **Quick Transforms** (`Rotate 90°`, `Flip Horizontal`, `Flip Vertical`, `Crop 1:1`, `Crop 16:9`, `Auto Contrast`, `Sharpen+`, `Undo Step`), **Natural Language Edit** console, **6 Curated Presets**, **Precision Tone Controls**, **RGB Tonal Histogram & Telemetry**, **Export Format** (`JPEG`, `PNG`, `WEBP`), and **Version History** restore. |
| **Upload** | Upload `JPG`, `PNG`, or `WEBP` images, optionally set a title, automatically extract dominant color palette, generate metadata, index embeddings, and jump straight into editing. |
| **System** | Live library telemetry (`Total Images`, `Saved Versions`, `Indexed Vectors`, `Storage Used`), dynamic vector backend switcher (`JSON`, `FAISS`, `ChromaDB`), **Sync Search Index (Preserve Captions)** button, and AI provider status cards. |

---

## Supported Edit Commands

### One-Click Presets
| Preset | Effect |
| --- | --- |
| `Studio Cutout` | High-key isolated studio backdrop |
| `Golden Hour` | Warm sunset highlights and amber glow |
| `Neon Split-Tone` | Cyan/magenta shadow-highlight contrast |
| `Vintage 35mm` | Analog film grain and muted matte blacks |
| `Noir B&W` | High-contrast monochrome |
| `HDR Vivid` | Enhanced micro-contrast, clarity, and saturation |

### Chained Natural Language Instructions
Combine phrases in a single prompt — for example, `"make it black and white and brighter"` or `"cool blue tone, sharper, flip horizontal"`:

| Keywords | Transformation |
| --- | --- |
| `cutout`, `remove background`, `studio` | Studio cutout isolation |
| `sunset`, `golden`, `warm`, `amber` | Golden hour warmth |
| `cool`, `cold`, `blue`, `arctic` | Cool cinematic color grade |
| `cyberpunk`, `neon`, `glow`, `cyan` | Neon split-tone contrast |
| `sepia` | Classic warm sepia |
| `vintage`, `retro`, `film`, `grain` | 35mm analog film |
| `black and white`, `b&w`, `noir`, `monochrome` | High-contrast grayscale |
| `sketch`, `edge`, `outline` | Edge sketch rendering |
| `invert`, `negative` | Color inversion |
| `blur`, `soft`, `bokeh` | Gaussian soft blur |
| `sharp`, `crisp`, `clarity` | Sharpness boost |
| `dark`, `moody`, `night` / `bright`, `lighten` | Exposure adjustment |
| `contrast`, `dramatic` / `saturate`, `vivid` | Contrast & color boost |
| `flip horizontal`, `flip vertical`, `rotate`, `crop` | Geometry transforms |

When `OPENAI_API_KEY` is configured, edits can route through DALL-E generation with automatic graceful fallback to the local PIL/NumPy engine.

---

## Tech Stack

| Layer | Technology | Role |
| --- | --- | --- |
| Studio UI | Streamlit + custom CSS | Formal-cyberpunk Apple frosted-glass mirror headbar |
| REST API | FastAPI + Uvicorn | 12 endpoints for images, edits, versioning & search |
| Standalone SPA | HTML5, CSS3, Vanilla JS | Alternative web client in `frontend/` |
| Vector Stores | ChromaDB, FAISS, JSON/NumPy | Switchable semantic retrieval layer |
| Embeddings | OpenAI, Gemini, Local 384d | Hybrid dense cosine + lexical keyword search |
| Image Engine | Pillow (PIL), NumPy | Fast local edits, presets, thumbnails & format export |
| Config & Models | Pydantic v2, `python-dotenv` | Typed schemas and resilient cross-platform paths |

---

## Project Structure

```bash
VectraLab/
├── .streamlit/
│   ├── config.toml                 # Dark obsidian/cyan theme
│   └── secrets.toml.example        # Optional cloud API keys
├── assets/
│   └── samples/                    # Bundled sample photographs
├── backend/
│   ├── config.py                   # Paths, keys, model settings, presets
│   ├── models.py                   # Pydantic schemas
│   ├── exceptions.py               # Typed AppException hierarchy
│   ├── storage.py                  # Cross-platform storage & version lineage
│   ├── embeddings.py               # Multi-provider embeddings
│   ├── vector_store.py             # ChromaDB / FAISS / JSON backends
│   ├── captioner.py                # Captions, tags, colors & mood
│   ├── editor.py                   # Preset, chained-prompt & GenAI edit engine
│   ├── prompts.py                  # Prompt engineering templates
│   └── search.py                   # Hybrid semantic retrieval
├── data/
│   ├── images/                     # originals/, versions/, thumbnails/
│   ├── metadata.json               # Portable relative-path metadata registry
│   └── vector_index.json           # Bundled 384d vector index
├── docs/
│   └── screenshots/
│       └── dashboard_overview.png  # Live studio screenshot
├── frontend/                       # Standalone FastAPI SPA
├── tests/                          # Storage, vector store, search & API tests
├── app.py                          # Streamlit studio (port 8501)
├── server.py                       # FastAPI server (port 8000)
├── architecture_diagram.md
├── Dockerfile
├── Procfile
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/being-hv/VectraLab.git
cd VectraLab

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt

# Optional: enable cloud APIs in .env (offline local engine works without keys)
cp .env.example .env

# Run Streamlit Studio
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

Optional FastAPI backend + standalone Web SPA:

```bash
python server.py                 # http://localhost:8000
```

---

## REST API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health, active vector engine, indexed count |
| `GET` | `/api/stats` | Total images, versions, storage usage, vector stats |
| `GET` | `/api/presets` | List curated editing presets |
| `GET` | `/api/images` | List all library images |
| `GET` | `/api/images/{id}` | Image metadata and full version history |
| `POST` | `/api/images/upload` | Upload, auto-caption, tag, and index image |
| `POST` | `/api/images/{id}/edit` | Apply preset or prompt and save new version |
| `POST` | `/api/images/{id}/revert` | Restore any prior version |
| `DELETE` | `/api/images/{id}` | Remove image, versions, and embedding |
| `POST` | `/api/search` | Hybrid semantic search |
| `POST` | `/api/vector-backend` | Switch between `chroma`, `faiss`, and `json` |
| `POST` | `/api/reindex` | Rebuild embeddings and vector index |

---

## Running Tests

```bash
python -m unittest discover tests -v
```

---

## Deployment

- **Live App**: [https://vectralab.streamlit.app](https://vectralab.streamlit.app) — Streamlit Community Cloud (`being-hv/VectraLab`, `main`, `app.py`, Python `3.12`).
- **Docker**:
  ```bash
  docker build -t vectralab .
  docker run -p 8501:8501 vectralab
  ```

---

## Troubleshooting

| Issue | Fix |
| --- | --- |
| Vector store shows `0 Vectors` | Open **System** tab and click **Sync Search Index (Preserve Captions)** (also runs automatically on cold start). |
| Optional `chromadb` / `faiss-cpu` missing | Switch backend to `JSON Vector Index (NumPy)` in the **System** tab. |
| Port already in use | Run `streamlit run app.py --server.port 8502`. |

---

## Final Note

Make visual editing and image discovery feel as natural as describing what you want.
