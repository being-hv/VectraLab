"""
VectraLab — AI Image Editing & Semantic Search Studio.
Formal-cyberpunk Apple frosted-glass mirror interface with working natural
language search, real-time preset/prompt editing, quick transforms,
precision tone adjustments, and non-destructive version history.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import streamlit as st

from backend.config import GEMINI_API_KEY, OPENAI_API_KEY, PRESET_EDITS
from backend.editor import edit_engine
from backend.embeddings import embedding_engine
from backend.search import search_engine
from backend.storage import storage_manager
from backend.vector_store import vector_store

st.set_page_config(
    page_title="VectraLab",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _sync_vectors_without_overwriting_captions() -> None:
    """Populate the active vector store using existing rich metadata."""
    storage_manager.seed_samples_if_empty()
    if vector_store.count() == 0:
        for meta in storage_manager.list_images():
            text = embedding_engine.create_image_search_text(
                title=meta.title or meta.short_title,
                caption=meta.caption,
                tags=meta.tags,
                mood=meta.dominant_mood,
                colors=meta.primary_colors,
            )
            vec, provider = embedding_engine.generate_embedding(text)
            vector_store.index_image(
                meta.id,
                vec,
                {
                    "title": meta.title,
                    "tags": meta.tags,
                    "mood": meta.dominant_mood,
                    "provider": provider,
                },
            )
            storage_manager.update_metadata(
                meta.id,
                has_embedding=True,
                embedding_provider=provider,
            )


_sync_vectors_without_overwriting_captions()

# ---------------------------------------------------------------------------
# Formal-Cyberpunk x Apple Frosted Mirror Headbar Design System (Zero Emojis)
# ---------------------------------------------------------------------------
CYBER_APPLE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #05070c;
    --surface: rgba(14, 19, 32, 0.72);
    --border: rgba(0, 229, 255, 0.16);
    --border-subtle: rgba(255, 255, 255, 0.10);
    --text: #eef2f8;
    --muted: #8a99b3;
    --cyan: #00e5ff;
    --violet: #8b5cf6;
    --emerald: #10e8a6;
    --rose: #ff3b6b;
}

.stApp {
    background-color: var(--bg);
    background-image:
        linear-gradient(rgba(0, 229, 255, 0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 229, 255, 0.025) 1px, transparent 1px),
        radial-gradient(ellipse 65% 42% at 15% -5%, rgba(0, 229, 255, 0.12), transparent 62%),
        radial-gradient(ellipse 50% 35% at 88% 8%, rgba(139, 92, 246, 0.11), transparent 60%);
    background-size: 36px 36px, 36px 36px, 100% 100%, 100% 100%;
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding-top: 1.05rem;
    padding-bottom: 3rem;
    max-width: 1340px;
}

/* Apple Frosted-Glass Mirror Headbar with Cyberpunk Hairline */
.vl-headbar {
    position: sticky;
    top: 0.65rem;
    z-index: 99;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.72rem 1.25rem;
    margin-bottom: 1.15rem;
    border-radius: 18px;
    background: linear-gradient(180deg, rgba(28, 36, 56, 0.60) 0%, rgba(11, 16, 28, 0.56) 100%);
    backdrop-filter: blur(26px) saturate(190%);
    -webkit-backdrop-filter: blur(26px) saturate(190%);
    border: 1px solid rgba(0, 229, 255, 0.24);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.24),
        inset 0 -1px 0 rgba(0, 229, 255, 0.12),
        0 18px 42px rgba(0, 0, 0, 0.52),
        0 0 28px rgba(0, 229, 255, 0.08);
    flex-wrap: wrap;
}

.vl-brand-group {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.vl-mark {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(145deg, #00e5ff 0%, #8b5cf6 100%);
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.55), 0 0 14px rgba(0, 229, 255, 0.4);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #05070c;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
}

.vl-brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: 0.01em;
}

.vl-brand-sep {
    color: rgba(0, 229, 255, 0.4);
}

.vl-brand-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
}

.vl-stats-pills {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.vl-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #d7e2f2;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 999px;
    padding: 0.27rem 0.72rem;
}

.vl-pill-live {
    color: var(--emerald);
    border-color: rgba(16, 232, 166, 0.36);
    background: rgba(16, 232, 166, 0.09);
}

/* Segmented Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: rgba(14, 19, 32, 0.72);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.25rem;
    margin-bottom: 1.2rem;
    width: fit-content;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
    border-radius: 9px;
    padding: 0.44rem 1.05rem;
    border: 1px solid transparent !important;
    background: transparent;
}

.stTabs [aria-selected="true"] {
    color: var(--cyan) !important;
    background: rgba(0, 229, 255, 0.10) !important;
    border: 1px solid rgba(0, 229, 255, 0.35) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12), 0 0 14px rgba(0, 229, 255, 0.12);
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Cards */
.vl-card {
    background: linear-gradient(180deg, rgba(16, 22, 38, 0.78) 0%, rgba(10, 14, 24, 0.88) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 0.88rem 1rem;
    margin-top: 0.42rem;
    margin-bottom: 0.6rem;
}

.vl-card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--text);
    margin: 0 0 0.22rem 0;
}

.vl-card-desc {
    font-size: 0.8rem;
    color: var(--muted);
    line-height: 1.42;
    margin: 0;
}

.vl-meta-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--muted);
}

.vl-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    font-weight: 600;
    color: var(--cyan);
    background: rgba(0, 229, 255, 0.10);
    border: 1px solid rgba(0, 229, 255, 0.34);
    border-radius: 999px;
    padding: 0.13rem 0.52rem;
}

.vl-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    color: #c9d6e8;
    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(139, 92, 246, 0.28);
    border-radius: 999px;
    padding: 0.12rem 0.5rem;
    margin: 0.22rem 0.22rem 0 0;
}

.vl-swatch {
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 1px solid rgba(255, 255, 255, 0.25);
    margin-right: 5px;
    vertical-align: middle;
}

.vl-section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 0.5rem;
}

.vl-stat-box {
    background: linear-gradient(180deg, rgba(16, 22, 38, 0.85) 0%, rgba(10, 14, 24, 0.94) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-left: 3px solid var(--accent, var(--cyan));
    border-radius: 12px;
    padding: 1rem 1.15rem;
}

.vl-stat-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
}

.vl-stat-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 0.18rem;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    letter-spacing: 0.04em;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(255, 255, 255, 0.05);
    color: var(--text);
    padding: 0.45rem 0.9rem;
    transition: all 0.16s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(0, 229, 255, 0.12);
    border-color: rgba(0, 229, 255, 0.48);
    color: #ffffff;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00e5ff 0%, #0ea5e9 100%);
    border-color: #00e5ff;
    color: #05070c;
    font-weight: 600;
}

.stButton > button[kind="primary"]:hover {
    box-shadow: 0 0 18px rgba(0, 229, 255, 0.35);
    color: #05070c;
}

/* Inputs */
.stTextInput input, .stTextArea textarea {
    background: rgba(12, 16, 28, 0.9) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 11px !important;
    color: var(--text) !important;
}

.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 2px rgba(0, 229, 255, 0.18) !important;
}

[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.10);
}
</style>
"""

st.markdown(CYBER_APPLE_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State & Safe Widget Callbacks
# ---------------------------------------------------------------------------
all_images_boot = storage_manager.list_images()
if "selected_image_id" not in st.session_state or (
    st.session_state.selected_image_id
    and st.session_state.selected_image_id not in {i.id for i in all_images_boot}
):
    st.session_state.selected_image_id = all_images_boot[0].id if all_images_boot else None
if "search_query" not in st.session_state:
    st.session_state.search_query = ""


def _set_search_query(value: str) -> None:
    """Safe on_click callback — mutates widget key before rerun instantiation."""
    st.session_state["search_query"] = value


def _clear_search_query() -> None:
    st.session_state["search_query"] = ""


def _resolve_img_path(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    fname = raw_path.replace("\\", "/").split("/")[-1]
    for folder in ("originals", "versions", "thumbnails"):
        cand = Path("data/images") / folder / fname
        if cand.exists():
            return cand
    return None


def _center_aspect_crop(img: Image.Image, ratio_w: int, ratio_h: int) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    target_ratio = ratio_w / ratio_h
    curr_ratio = w / max(h, 1)
    if curr_ratio > target_ratio:
        new_w = int(h * target_ratio)
        dx = (w - new_w) // 2
        return rgb.crop((dx, 0, dx + new_w, h))
    new_h = int(w / target_ratio)
    dy = (h - new_h) // 2
    return rgb.crop((0, dy, w, dy + new_h))


def _render_rgb_histogram(img_path: Path) -> Image.Image:
    """Render a crisp dark-cyberpunk RGB tonal histogram using Pillow + NumPy."""
    with Image.open(img_path) as im:
        arr = np.array(im.convert("RGB"))
    w, h = 768, 220
    pad_x, pad_top, pad_bot = 14, 28, 16
    plot_w = w - 2 * pad_x
    plot_h = h - pad_top - pad_bot
    canvas = Image.new("RGBA", (w, h), (13, 19, 34, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")
    for gy in range(4):
        y = pad_top + int(gy * plot_h / 3)
        draw.line([(pad_x, y), (w - pad_x, y)], fill=(30, 41, 59, 170), width=1)
    draw.text((pad_x, 8), "RGB TONAL HISTOGRAM   (R / G / B)", fill=(238, 242, 248, 230))
    bins = np.arange(257)
    hists = [np.histogram(arr[:, :, ch].ravel(), bins=bins, density=True)[0] for ch in (0, 1, 2)]
    peak = max(float(max(h_i.max() for h_i in hists)), 1e-6)
    styles = [
        (0, (255, 59, 107, 235), (255, 59, 107, 36)),
        (1, (16, 232, 166, 235), (16, 232, 166, 32)),
        (2, (0, 229, 255, 235), (0, 229, 255, 34)),
    ]
    base_y = h - pad_bot
    for ch, stroke, fill in styles:
        vals = hists[ch]
        pts = [
            (
                pad_x + int(i / 255.0 * plot_w),
                int(base_y - (float(vals[i]) / peak) * (plot_h - 4)),
            )
            for i in range(256)
        ]
        poly = [(pts[0][0], base_y), *pts, (pts[-1][0], base_y)]
        draw.polygon(poly, fill=fill)
        draw.line(pts, fill=stroke, width=2)
    return canvas.convert("RGB")


def _save_edited_version(
    image_id: str,
    pil_img: Image.Image,
    prompt_label: str,
    engine_name: str,
    preset_id: str | None = None,
) -> None:
    meta = storage_manager.get_image(image_id)
    active = meta.get_active_version()
    parent_id = active.version_id if active else "v0"
    storage_manager.save_edited_version(
        image_id=image_id,
        edited_image=pil_img,
        parent_version_id=parent_id,
        prompt=prompt_label,
        preset_id=preset_id,
        engine=engine_name,
    )
    search_engine.index_image(image_id, force=False)


def _image_to_bytes(img_path: Path, fmt: str = "JPEG") -> bytes:
    with Image.open(img_path) as im:
        buf = io.BytesIO()
        rgb = im.convert("RGB")
        if fmt == "PNG":
            rgb.save(buf, format="PNG")
        elif fmt == "WEBP":
            rgb.save(buf, format="WEBP", quality=92)
        else:
            rgb.save(buf, format="JPEG", quality=95)
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Apple Frosted-Glass Mirror Headbar
# ---------------------------------------------------------------------------
stats = storage_manager.get_stats(vector_backend=vector_store.backend_type)
engine_mode = "Cloud AI" if (OPENAI_API_KEY or GEMINI_API_KEY) else "Local Engine"

st.markdown(
    f"""
    <div class="vl-headbar">
        <div class="vl-brand-group">
            <span class="vl-mark">V</span>
            <span class="vl-brand-name">VectraLab</span>
            <span class="vl-brand-sep">/</span>
            <span class="vl-brand-sub">AI Image Editing &amp; Vector Search</span>
        </div>
        <div class="vl-stats-pills">
            <span class="vl-pill">{stats.total_images} Images</span>
            <span class="vl-pill">{stats.total_versions} Versions</span>
            <span class="vl-pill">{vector_store.count()} Vectors</span>
            <span class="vl-pill vl-pill-live">{engine_mode}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_library, tab_studio, tab_upload, tab_system = st.tabs(
    ["Library", "Studio", "Upload", "System"]
)

# ---------------------------------------------------------------------------
# TAB 1: Library & Natural Language Search
# ---------------------------------------------------------------------------
with tab_library:
    s_col, b_col, c_col = st.columns([5.2, 1, 0.9])
    with s_col:
        st.text_input(
            "Search library",
            key="search_query",
            placeholder="Search by scene, mood, or object — e.g. sunset beach, mountain, coffee desk",
            label_visibility="collapsed",
        )
    with b_col:
        st.button("Search", type="primary", width="stretch")
    with c_col:
        st.button("Clear", width="stretch", on_click=_clear_search_query)

    quick_terms = ["Sunset", "Mountain", "Beach", "Coffee", "Golden Retriever", "Portrait"]
    q_cols = st.columns(len(quick_terms))
    for col, term in zip(q_cols, quick_terms):
        with col:
            st.button(
                term,
                key=f"q_{term}",
                width="stretch",
                on_click=_set_search_query,
                args=(term,),
            )

    # Sort, Tag & Relevance Filters
    all_tags = sorted({t for im in storage_manager.list_images() for t in (im.tags or [])})
    f_col1, f_col2, f_col3 = st.columns([1.1, 2.0, 1.3])
    with f_col1:
        sort_by = st.selectbox("Sort By", ["Newest First", "Most Edited", "Title A-Z"])
    with f_col2:
        selected_tags = st.multiselect("Filter by Tags", options=all_tags, placeholder="All tags")
    with f_col3:
        min_score = st.slider("Min Search Score", 0.0, 0.90, 0.50, 0.05)

    active_query = st.session_state.get("search_query", "").strip()
    score_map: dict[str, float] = {}
    matched_terms_map: dict[str, list[str]] = {}
    if active_query:
        results = search_engine.search(active_query, limit=24, min_score=min_score)
        display_images = [r.image for r in results]
        score_map = {r.image_id: r.score for r in results}
        matched_terms_map = {r.image_id: r.matched_terms for r in results}
        st.caption(f"Showing {len(display_images)} results for \"{active_query}\" (score >= {min_score:.2f})")
    else:
        display_images = storage_manager.list_images()

    if selected_tags:
        tag_set = set(selected_tags)
        display_images = [im for im in display_images if tag_set.intersection(set(im.tags or []))]

    if sort_by == "Most Edited":
        display_images = sorted(display_images, key=lambda im: len(im.versions), reverse=True)
    elif sort_by == "Title A-Z":
        display_images = sorted(display_images, key=lambda im: (im.title or "").lower())

    if not display_images:
        st.info("No images match the active search or tag filter.")
    else:
        grid_cols = st.columns(3)
        for idx, img_meta in enumerate(display_images):
            active_ver = img_meta.get_active_version()
            img_path = _resolve_img_path(active_ver.file_path if active_ver else None)
            with grid_cols[idx % 3]:
                if img_path:
                    st.image(str(img_path), width="stretch")
                title = img_meta.title or img_meta.short_title or "Untitled"
                desc = (img_meta.caption or "No caption available.")[:108]
                if len(img_meta.caption or "") > 108:
                    desc += "..."
                terms_txt = ", ".join(matched_terms_map.get(img_meta.id, [])[:3])
                match_suffix = f" ({terms_txt})" if terms_txt else ""
                badge_html = (
                    f"<span class='vl-badge'>{int(round(score_map[img_meta.id] * 100))}% match{match_suffix}</span>"
                    if img_meta.id in score_map
                    else f"<span class='vl-badge'>v{active_ver.version_number if active_ver else 0}</span>"
                )
                tags_html = "".join(f"<span class='vl-tag'>{t}</span>" for t in (img_meta.tags or [])[:4])
                v_label = "version" if len(img_meta.versions) == 1 else "versions"
                st.markdown(
                    f"""
                    <div class="vl-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                            <p class="vl-card-title">{title}</p>
                            {badge_html}
                        </div>
                        <p class="vl-card-desc">{desc}</p>
                        <div style="margin-top:0.35rem;">{tags_html}</div>
                        <div class="vl-meta-row">
                            <span>{len(img_meta.versions)} {v_label}</span>
                            <span>{(img_meta.dominant_mood or 'neutral').title()}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Open in Studio", key=f"open_{img_meta.id}", width="stretch"):
                    st.session_state["selected_image_id"] = img_meta.id
                    st.toast(f"Loaded {title} — switch to the Studio tab to edit.")

# ---------------------------------------------------------------------------
# TAB 2: Studio Editor & Version History
# ---------------------------------------------------------------------------
with tab_studio:
    images = storage_manager.list_images()
    if not images:
        st.info("Upload an image in the Upload tab to start editing.")
    else:
        id_to_label = {im.id: f"{im.title} ({len(im.versions)} versions)" for im in images}
        ids = list(id_to_label.keys())
        current_idx = ids.index(st.session_state.selected_image_id) if st.session_state.selected_image_id in ids else 0

        sel_col, fmt_col, dl_col = st.columns([3.3, 1.0, 1.2])
        with sel_col:
            chosen_id = st.selectbox(
                "Active Image",
                options=ids,
                index=current_idx,
                format_func=lambda x: id_to_label[x],
                label_visibility="collapsed",
            )
            st.session_state["selected_image_id"] = chosen_id

        meta = storage_manager.get_image(chosen_id)
        active_ver = meta.get_active_version()
        orig_ver = meta.versions[0] if meta.versions else None
        active_path = _resolve_img_path(active_ver.file_path if active_ver else None)
        orig_path = _resolve_img_path(orig_ver.file_path if orig_ver else None)

        with fmt_col:
            export_fmt = st.selectbox("Format", ["JPEG", "PNG", "WEBP"], label_visibility="collapsed")
        with dl_col:
            if active_path:
                mime_map = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
                ext_map = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
                safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", meta.title)
                st.download_button(
                    f"Export {export_fmt}",
                    data=_image_to_bytes(active_path, export_fmt),
                    file_name=f"{safe_name}_{active_ver.version_id}.{ext_map[export_fmt]}",
                    mime=mime_map[export_fmt],
                    width="stretch",
                )

        # Side-by-side Comparison
        st.markdown("<div class='vl-section-label'>Original vs Active Preview</div>", unsafe_allow_html=True)
        cmp_l, cmp_r = st.columns(2)
        with cmp_l:
            st.caption("Original (v0)")
            if orig_path:
                st.image(str(orig_path), width="stretch")
        with cmp_r:
            dims = f"{active_ver.dimensions[0]}x{active_ver.dimensions[1]}" if active_ver and active_ver.dimensions else ""
            st.caption(f"Active ({active_ver.version_id if active_ver else 'v0'}) · {active_ver.prompt or 'Original'} · {dims}")
            if active_path:
                st.image(str(active_path), width="stretch")

        # Quick Geometry / Aspect Crop / One-Click Undo Bar
        st.markdown("<div class='vl-section-label' style='margin-top:0.8rem;'>Quick Transforms, Aspect Crops &amp; Undo</div>", unsafe_allow_html=True)
        qt1, qt2, qt3, qt4, qt5, qt6, qt7 = st.columns(7)
        with qt1:
            if st.button("Rotate 90°", width="stretch") and active_path:
                with Image.open(active_path) as im:
                    out = im.convert("RGB").rotate(-90, expand=True)
                _save_edited_version(chosen_id, out, "Rotate 90 deg", "geometry_engine")
                st.rerun()
        with qt2:
            if st.button("Flip H", width="stretch") and active_path:
                with Image.open(active_path) as im:
                    out = ImageOps.mirror(im.convert("RGB"))
                _save_edited_version(chosen_id, out, "Flip Horizontal", "geometry_engine")
                st.rerun()
        with qt3:
            if st.button("Crop 1:1", width="stretch") and active_path:
                with Image.open(active_path) as im:
                    out = _center_aspect_crop(im, 1, 1)
                _save_edited_version(chosen_id, out, "Crop 1:1 Square", "geometry_engine")
                st.rerun()
        with qt4:
            if st.button("Crop 16:9", width="stretch") and active_path:
                with Image.open(active_path) as im:
                    out = _center_aspect_crop(im, 16, 9)
                _save_edited_version(chosen_id, out, "Crop 16:9 Wide", "geometry_engine")
                st.rerun()
        with qt5:
            if st.button("Auto Contrast", width="stretch") and active_path:
                with Image.open(active_path) as im:
                    out = ImageOps.autocontrast(im.convert("RGB"), cutoff=1)
                _save_edited_version(chosen_id, out, "Auto Contrast", "geometry_engine")
                st.rerun()
        with qt6:
            if st.button("Sharpen+", width="stretch") and active_path:
                with Image.open(active_path) as im:
                    out = ImageEnhance.Sharpness(im.convert("RGB")).enhance(1.75)
                _save_edited_version(chosen_id, out, "Crisp Sharpen", "geometry_engine")
                st.rerun()
        with qt7:
            can_undo = active_ver is not None and bool(active_ver.parent_version_id)
            if st.button("Undo Step", disabled=not can_undo, width="stretch") and active_ver and active_ver.parent_version_id:
                storage_manager.revert_version(chosen_id, active_ver.parent_version_id)
                st.toast(f"Reverted to {active_ver.parent_version_id}.")
                st.rerun()

        if active_path:
            with st.expander("RGB Tonal Histogram & File Telemetry"):
                h_col1, h_col2 = st.columns([2.2, 1])
                with h_col1:
                    st.image(_render_rgb_histogram(active_path), width="stretch")
                with h_col2:
                    kb = active_path.stat().st_size / 1024.0
                    st.markdown(
                        f"""
                        <div class='vl-card' style='margin-top:0;'>
                            <p class='vl-card-title'>Active Artifact Telemetry</p>
                            <p class='vl-card-desc'>
                                <strong>Version:</strong> {active_ver.version_id if active_ver else 'v0'}<br/>
                                <strong>Engine:</strong> {active_ver.engine if active_ver else 'upload'}<br/>
                                <strong>Resolution:</strong> {active_ver.dimensions[0] if active_ver and active_ver.dimensions else '?'}&times;{active_ver.dimensions[1] if active_ver and active_ver.dimensions else '?'} px<br/>
                                <strong>Payload Size:</strong> {kb:.1f} KB
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

        # Prompt + Presets + Precision Sliders
        ctrl_l, ctrl_r = st.columns([1.25, 1])
        with ctrl_l:
            st.markdown("<div class='vl-section-label'>Natural Language Edit</div>", unsafe_allow_html=True)
            custom_prompt = st.text_area(
                "Edit instruction",
                placeholder="Examples: make it black and white and brighter · warm sunset glow · cool blue cinematic · sepia vintage · blur · sharpen · invert",
                height=90,
                label_visibility="collapsed",
            )
            if st.button("Apply Prompt Edit", type="primary", width="stretch"):
                if not custom_prompt.strip():
                    st.warning("Enter an editing instruction first.")
                elif active_path:
                    with st.spinner("Applying edit..."):
                        edited_img, _, eng = edit_engine.execute_edit(
                            base_image_path=active_path,
                            prompt=custom_prompt.strip(),
                            existing_caption=meta.caption,
                        )
                        _save_edited_version(chosen_id, edited_img, custom_prompt.strip(), eng)
                    st.success(f"Saved new version using {eng}.")
                    st.rerun()

            st.markdown("<div class='vl-section-label' style='margin-top:0.9rem;'>Curated Presets</div>", unsafe_allow_html=True)
            preset_list = list(PRESET_EDITS.values())
            p_row1 = st.columns(3)
            p_row2 = st.columns(3)
            for idx, preset in enumerate(preset_list):
                target_col = p_row1[idx] if idx < 3 else p_row2[idx - 3]
                with target_col:
                    if st.button(preset["label"], key=f"preset_{preset['id']}", help=preset["description"], width="stretch"):
                        if active_path:
                            with st.spinner(f"Applying {preset['label']}..."):
                                edited_img, _, eng = edit_engine.execute_edit(
                                    base_image_path=active_path,
                                    preset_id=preset["id"],
                                    existing_caption=meta.caption,
                                )
                                _save_edited_version(chosen_id, edited_img, preset["label"], eng, preset_id=preset["id"])
                            st.success(f"Applied {preset['label']}.")
                            st.rerun()

        with ctrl_r:
            st.markdown("<div class='vl-section-label'>Precision Tone Controls</div>", unsafe_allow_html=True)
            brightness = st.slider("Brightness", 0.4, 1.8, 1.0, 0.05)
            contrast = st.slider("Contrast", 0.4, 1.8, 1.0, 0.05)
            saturation = st.slider("Saturation", 0.0, 2.0, 1.0, 0.05)
            sharpness = st.slider("Sharpness", 0.0, 2.5, 1.0, 0.1)
            blur_radius = st.slider("Soft Blur Radius", 0.0, 10.0, 0.0, 0.5)
            if st.button("Apply Adjustments", width="stretch"):
                if active_path:
                    with Image.open(active_path) as im:
                        out = im.convert("RGB")
                        out = ImageEnhance.Brightness(out).enhance(brightness)
                        out = ImageEnhance.Contrast(out).enhance(contrast)
                        out = ImageEnhance.Color(out).enhance(saturation)
                        out = ImageEnhance.Sharpness(out).enhance(sharpness)
                        if blur_radius > 0:
                            out = out.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                    summary = f"Tone B:{brightness:.2f} C:{contrast:.2f} S:{saturation:.2f} Sh:{sharpness:.1f} Bl:{blur_radius:.1f}"
                    _save_edited_version(chosen_id, out, summary, "precision_tone_engine")
                    st.success("Applied tone adjustments.")
                    st.rerun()

        # Metadata & Delete
        with st.expander("Image Metadata & Danger Zone"):
            st.write(f"**Caption:** {meta.caption}")
            if meta.primary_colors:
                swatches = "".join(f"<span class='vl-swatch' style='background:{c};'></span>" for c in meta.primary_colors)
                st.markdown(f"**Palette:** {swatches}", unsafe_allow_html=True)
            st.write(f"**Tags:** {', '.join(meta.tags or [])}")
            if st.button("Delete This Image", key=f"del_{chosen_id}"):
                vector_store.delete_image(chosen_id)
                storage_manager.delete_image(chosen_id)
                st.session_state["selected_image_id"] = None
                st.rerun()

        # Version History Timeline
        st.divider()
        st.markdown("<div class='vl-section-label'>Version History</div>", unsafe_allow_html=True)
        v_cols = st.columns(min(len(meta.versions), 5) or 1)
        for idx, ver in enumerate(reversed(meta.versions)):
            col = v_cols[idx % len(v_cols)]
            v_path = _resolve_img_path(ver.thumbnail_path or ver.file_path)
            is_active = ver.version_id == meta.active_version_id
            with col:
                if v_path:
                    st.image(str(v_path), width="stretch")
                label = ver.prompt or "Original"
                st.caption(f"{ver.version_id} {'(Active)' if is_active else ''} · {label[:32]}")
                if not is_active:
                    if st.button("Restore", key=f"rev_{ver.version_id}", width="stretch"):
                        storage_manager.revert_version(chosen_id, ver.version_id)
                        st.success(f"Restored {ver.version_id}.")
                        st.rerun()

# ---------------------------------------------------------------------------
# TAB 3: Upload
# ---------------------------------------------------------------------------
with tab_upload:
    st.markdown("<div class='vl-section-label'>Import Image to Library</div>", unsafe_allow_html=True)
    up_file = st.file_uploader("Upload JPG, PNG, or WEBP image", type=["jpg", "jpeg", "png", "webp"])
    up_title = st.text_input("Optional Title", placeholder="Leave blank to infer from filename")
    if up_file is not None:
        st.image(up_file, width=420)
        if st.button("Import & Index Image", type="primary"):
            with st.spinner("Saving image, generating caption, and indexing vector..."):
                new_meta = storage_manager.save_uploaded_image(
                    file_bytes=up_file.getvalue(),
                    original_filename=up_file.name,
                    title=up_title or None,
                )
                search_engine.index_image(new_meta.id, force=True)
                st.session_state["selected_image_id"] = new_meta.id
            st.success(f"Imported \"{new_meta.title}\" and indexed into {vector_store.backend_type}.")
            st.caption(f"Caption: {new_meta.caption}")
            if new_meta.primary_colors:
                swatches = "".join(f"<span class='vl-swatch' style='background:{c};'></span>" for c in new_meta.primary_colors)
                st.markdown(f"Palette: {swatches}", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 4: System & Vector Engine
# ---------------------------------------------------------------------------
with tab_system:
    st.markdown("<div class='vl-section-label'>Library Telemetry</div>", unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"<div class='vl-stat-box' style='--accent:#00e5ff;'><div class='vl-stat-value'>{stats.total_images}</div><div class='vl-stat-label'>Total Images</div></div>", unsafe_allow_html=True)
    with s2:
        st.markdown(f"<div class='vl-stat-box' style='--accent:#8b5cf6;'><div class='vl-stat-value'>{stats.total_versions}</div><div class='vl-stat-label'>Saved Versions</div></div>", unsafe_allow_html=True)
    with s3:
        st.markdown(f"<div class='vl-stat-box' style='--accent:#10e8a6;'><div class='vl-stat-value'>{vector_store.count()}</div><div class='vl-stat-label'>Indexed Vectors</div></div>", unsafe_allow_html=True)
    with s4:
        st.markdown(f"<div class='vl-stat-box' style='--accent:#ff3b6b;'><div class='vl-stat-value'>{stats.total_size_mb:.2f} MB</div><div class='vl-stat-label'>Storage Used</div></div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    cfg_l, cfg_r = st.columns(2)
    with cfg_l:
        st.markdown("<div class='vl-section-label'>Vector Database Backend</div>", unsafe_allow_html=True)
        current_backend = vector_store.backend_type
        choice = st.selectbox(
            "Active Backend",
            options=["json", "faiss", "chroma"],
            index=["json", "faiss", "chroma"].index(current_backend) if current_backend in ["json", "faiss", "chroma"] else 0,
            format_func=lambda x: {
                "json": "JSON Vector Index (NumPy)",
                "faiss": "FAISS (Flat IP Cosine)",
                "chroma": "ChromaDB (Local Persistent)",
            }[x],
        )
        if choice != current_backend:
            msg = vector_store.switch_backend(choice)
            st.success(msg)
        if st.button("Sync Search Index (Preserve Captions)"):
            with st.spinner("Rebuilding vector index..."):
                for meta in storage_manager.list_images():
                    text = embedding_engine.create_image_search_text(
                        title=meta.title or meta.short_title,
                        caption=meta.caption,
                        tags=meta.tags,
                        mood=meta.dominant_mood,
                        colors=meta.primary_colors,
                    )
                    vec, provider = embedding_engine.generate_embedding(text)
                    vector_store.index_image(meta.id, vec, {"title": meta.title, "tags": meta.tags, "mood": meta.dominant_mood, "provider": provider})
                    storage_manager.update_metadata(meta.id, has_embedding=True, embedding_provider=provider)
            st.success("Search index synced with preserved captions.")

    with cfg_r:
        st.markdown("<div class='vl-section-label'>AI Provider Status</div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="vl-card">
                <p class="vl-card-title">OpenAI API: {"Connected" if OPENAI_API_KEY else "Offline (Local Mode)"}</p>
                <p class="vl-card-desc">Used for DALL-E generation and text-embedding-3-small when configured.</p>
            </div>
            <div class="vl-card">
                <p class="vl-card-title">Gemini API: {"Connected" if GEMINI_API_KEY else "Offline (Local Mode)"}</p>
                <p class="vl-card-desc">Used for vision captioning and embeddings when configured.</p>
            </div>
            <div class="vl-card">
                <p class="vl-card-title">Local Engine: Active</p>
                <p class="vl-card-desc">Zero-dependency PIL/NumPy editing engine and 384-dim semantic vectorizer always available.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
