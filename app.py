"""Streamlit app: emotion predictions and trends for a transcribed Urdu podcast episode.

Run locally:  streamlit run app.py
"""

import io
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import charts
import model_def as md

REQUIRED = ["start_s", "transcript"]
LARGE_FILE_ROWS = 2000

st.set_page_config(
    page_title="Urdu Podcast Emotion Analyser",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_dark_theme() -> None:
    """Inject dark aesthetic styling, typography, and smooth UI transitions."""
    plt.rcParams.update({
        "figure.facecolor": "#111827",
        "axes.facecolor": "#0B1120",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": "#F1F5F9",
        "grid.color": "#1E293B",
        "grid.alpha": 0.7,
        "legend.facecolor": "#111827",
        "legend.edgecolor": "#334155",
    })

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        @keyframes fadeSlideUp {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #F1F5F9;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(99, 102, 241, 0.16), transparent 36%),
                radial-gradient(circle at 88% 14%, rgba(236, 72, 153, 0.11), transparent 34%),
                radial-gradient(circle at 50% 100%, rgba(14, 165, 233, 0.10), transparent 45%),
                #090D16;
            color: #F1F5F9;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            animation: fadeSlideUp 0.45s ease-out;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0E1525 0%, #090D16 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        [data-testid="stSidebar"] * {
            transition: color 0.2s ease, background-color 0.2s ease, border-color 0.2s ease;
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.78));
            border: 1px solid rgba(129, 140, 248, 0.25);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 14px 34px -12px rgba(0, 0, 0, 0.65);
            backdrop-filter: blur(12px);
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            animation: fadeSlideUp 0.35s ease-out;
        }

        .hero-card:hover {
            transform: translateY(-2px);
            border-color: rgba(129, 140, 248, 0.48);
            box-shadow: 0 18px 40px -12px rgba(79, 70, 229, 0.28);
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #A5B4FC;
            background: rgba(99, 102, 241, 0.16);
            border: 1px solid rgba(129, 140, 248, 0.35);
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }

        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
            background: linear-gradient(90deg, #F8FAFC 0%, #C7D2FE 55%, #F472B6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            color: #94A3B8;
            font-size: 0.98rem;
            line-height: 1.55;
            margin: 0;
        }

        /* Section cards */
        .section-card {
            background: rgba(17, 24, 39, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            margin-top: 1rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 26px -10px rgba(0, 0, 0, 0.55);
            backdrop-filter: blur(10px);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            animation: fadeSlideUp 0.4s ease-out;
        }

        .section-card:hover {
            border-color: rgba(129, 140, 248, 0.34);
            box-shadow: 0 14px 30px -10px rgba(0, 0, 0, 0.7);
        }

        /* KPI cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.85rem;
            margin: 0.9rem 0 1.2rem 0;
        }

        .kpi-card {
            background: linear-gradient(160deg, rgba(30, 41, 59, 0.75), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            transition: transform 0.22s ease, border-color 0.22s ease, background 0.22s ease;
            animation: fadeSlideUp 0.4s ease-out;
        }

        .kpi-card:hover {
            transform: translateY(-3px);
            border-color: rgba(129, 140, 248, 0.45);
            background: linear-gradient(160deg, rgba(30, 41, 59, 0.92), rgba(17, 24, 39, 0.95));
        }

        .kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }

        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.25;
        }

        .kpi-sub {
            font-size: 0.8rem;
            color: #818CF8;
            margin-top: 0.2rem;
        }

        /* Emotion pill strip */
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.65rem;
        }

        .emotion-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: rgba(30, 41, 59, 0.85);
            color: #E2E8F0;
            border: 1px solid rgba(148, 163, 184, 0.22);
            transition: transform 0.18s ease, border-color 0.18s ease, background-color 0.18s ease;
        }

        .emotion-pill:hover {
            transform: translateY(-1px) scale(1.02);
            border-color: rgba(129, 140, 248, 0.55);
            background: rgba(49, 46, 129, 0.42);
        }

        /* Urdu script support */
        .urdu-text, [data-testid="stDataFrame"] td, [data-testid="stDataFrame"] div {
            font-family: 'Noto Nastaliq Urdu', 'Plus Jakarta Sans', sans-serif;
        }

        /* File uploader & buttons & expanders transitions */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(17, 24, 39, 0.75) !important;
            border: 1.5px dashed rgba(129, 140, 248, 0.42) !important;
            border-radius: 14px !important;
            transition: border-color 0.22s ease, background-color 0.22s ease, transform 0.22s ease !important;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(244, 114, 182, 0.65) !important;
            background: rgba(30, 41, 59, 0.85) !important;
            transform: translateY(-1px);
        }

        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(165, 180, 252, 0.3) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1.05rem !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 10px 24px -6px rgba(99, 102, 241, 0.55) !important;
            filter: brightness(1.08);
        }

        .stButton > button:active, .stDownloadButton > button:active {
            transform: translateY(0px) scale(0.99) !important;
        }

        [data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.7) !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            border-radius: 12px !important;
            transition: border-color 0.2s ease !important;
        }

        [data-testid="stExpander"]:hover {
            border-color: rgba(129, 140, 248, 0.38) !important;
        }

        [data-testid="stDataFrame"] {
            border-radius: 12px !important;
            overflow: hidden !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            transition: border-color 0.2s ease !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_dark_theme()


@st.cache_resource(show_spinner="Loading text encoder and emotion model ...")
def get_models():
    """Loaded once per server process and shared by all sessions."""
    md.set_threads()
    cfg, clf = md.load_classifier()
    tok, enc = md.load_encoder(cfg["encoder"])
    return cfg, clf, tok, enc


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎛️ Model & Input Guide")
    st.markdown(
        """
        <div class="section-card" style="padding: 1rem; margin-top: 0.4rem;">
            <p style="margin: 0 0 0.75rem 0; color: #E2E8F0; font-size: 0.9rem; line-height: 1.55;">
                Predicts the emotion of every clip in a transcribed Urdu podcast episode.
            </p>
            <p style="margin: 0 0 0.4rem 0; color: #A5B4FC; font-weight: 700; font-size: 0.8rem; text-transform: uppercase;">
                Architecture
            </p>
            <p style="margin: 0 0 0.75rem 0; color: #94A3B8; font-size: 0.85rem; line-height: 1.5;">
                <code>paraphrase-multilingual-MiniLM-L12-v2</code> (mean pooling) + PyTorch classifier trained on human-labelled Urdu podcast clips.
            </p>
            <p style="margin: 0 0 0.4rem 0; color: #A5B4FC; font-weight: 700; font-size: 0.8rem; text-transform: uppercase;">
                12 Emotion Classes
            </p>
            <p style="margin: 0 0 0.75rem 0; color: #CBD5E1; font-size: 0.84rem; line-height: 1.5;">
                neutral, anger, happy, hopeful, sad, sarcastic, contempt, excited, surprise, sympathetic, disgust, fear.
            </p>
            <p style="margin: 0 0 0.4rem 0; color: #A5B4FC; font-weight: 700; font-size: 0.8rem; text-transform: uppercase;">
                Required CSV Columns
            </p>
            <p style="margin: 0; color: #94A3B8; font-size: 0.84rem; line-height: 1.5;">
                <code>start_s</code> (seconds) and <code>transcript</code> (Urdu text). Text-only inference; vocal tone is not used.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------------------
# Header & Input
# --------------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Urdu Speech Transcript Analytics</div>
        <h1 class="hero-title">Urdu Podcast Emotion Analyser</h1>
        <p class="hero-subtitle">
            Upload a transcribed podcast CSV to inspect clip-level emotions, confidence scores,
            temporal trends, and emotional shifts across the episode.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded = st.file_uploader("Upload Episode CSV", type=["csv"])
if uploaded is None:
    st.info("Waiting for a CSV file containing `start_s` and `transcript` (or `human_transcript` / `text`).")
    st.stop()

try:
    raw = pd.read_csv(uploaded, encoding="utf-8-sig")
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

raw.columns = [str(c).strip() for c in raw.columns]
if "transcript" not in raw.columns:  # course CSVs name the column human_transcript
    for alt in ["human_transcript", "text"]:
        if alt in raw.columns:
            raw = raw.rename(columns={alt: "transcript"})
            break

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error(
        "Missing required column(s): "
        + ", ".join(f"`{c}`" for c in missing)
        + f". Found columns: {', '.join(map(str, raw.columns)) or '(none)'}."
    )
    st.stop()

df = raw.copy()
df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
bad = int(df["start_s"].isna().sum())
if bad:
    st.warning(f"{bad} row(s) have a non-numeric `start_s` and were dropped.")
    df = df[df["start_s"].notna()]
if df.empty:
    st.error("The file has no usable rows.")
    st.stop()

df["transcript"] = df["transcript"].fillna("").astype(str)
df = df.sort_values("start_s", kind="stable").reset_index(drop=True)

if len(df) > LARGE_FILE_ROWS:
    st.warning(
        f"The file has {len(df):,} rows (more than {LARGE_FILE_ROWS:,}). "
        "Processing will take longer on a free CPU, but it will still run."
    )

# --------------------------------------------------------------------------------------
# Prediction (cached per uploaded file in the session so widgets do not re-run it)
# --------------------------------------------------------------------------------------
cfg, clf, tok, enc = get_models()
if cfg.get("placeholder"):
    st.warning("Placeholder model loaded (random weights): predictions are not meaningful.")
labels = list(cfg["labels"])

key = (uploaded.name, uploaded.size, len(df))
if st.session_state.get("pred_key") != key:
    bar = st.progress(0.0, text="Embedding clips ...")
    t0 = time.time()

    def _progress(done, total):
        bar.progress(done / max(total, 1), text=f"Embedding clips ... {done}/{total}")

    emb = md.embed_texts(
        df["transcript"].tolist(),
        tok,
        enc,
        max_len=int(cfg.get("max_len", 128)),
        batch_size=32,
        progress=_progress,
    )
    pred, conf = md.predict_labels(emb, clf, cfg)
    bar.progress(1.0, text=f"Done: {len(df)} clips in {time.time() - t0:.1f} s")
    st.session_state["pred_key"] = key
    st.session_state["pred"] = (pred, conf)

pred, conf = st.session_state["pred"]

out = df.copy()
out["pred_emotion"] = pred
out["pred_confidence"] = np.round(conf, 4)

# --------------------------------------------------------------------------------------
# Episode Overview KPIs
# --------------------------------------------------------------------------------------
dist = out["pred_emotion"].value_counts()
top_emotion = dist.index[0] if not dist.empty else "N/A"
top_share = (dist.iloc[0] / len(out)) if not dist.empty else 0.0
avg_conf = float(out["pred_confidence"].mean()) if len(out) else 0.0
span_label = charts.mmss(out["start_s"].max()) if len(out) else "00:00"

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Total Clips</div>
            <div class="kpi-value">{len(out):,}</div>
            <div class="kpi-sub">Up to {span_label}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Dominant Emotion</div>
            <div class="kpi-value">{top_emotion}</div>
            <div class="kpi-sub">{top_share:.0%} of clips</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Mean Confidence</div>
            <div class="kpi-value">{avg_conf:.2f}</div>
            <div class="kpi-sub">Scale 0.00 – 1.00</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Emotions Detected</div>
            <div class="kpi-value">{len(dist)} / {len(labels)}</div>
            <div class="kpi-sub">Active classes</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pills_html = "".join(
    f'<span class="emotion-pill">{k} <strong>{v / len(out):.0%}</strong></span>'
    for k, v in dist.items()
)
st.markdown(f'<div class="pill-row">{pills_html}</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# 1. Table + download
# --------------------------------------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("🎯 Predicted Emotion per Clip")

filter_col1, filter_col2 = st.columns([2, 1])
with filter_col1:
    selected_emotions = st.multiselect(
        "Filter by emotion",
        options=list(dist.index),
        default=[],
        placeholder="Show all emotions",
    )
with filter_col2:
    min_conf = st.slider("Minimum confidence", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

filtered_out = out[out["pred_confidence"] >= min_conf]
if selected_emotions:
    filtered_out = filtered_out[filtered_out["pred_emotion"].isin(selected_emotions)]

view = pd.DataFrame({
    "start": filtered_out["start_s"].map(charts.mmss),
    "transcript": filtered_out["transcript"].map(charts.shorten),
    "predicted emotion": filtered_out["pred_emotion"],
    "confidence": filtered_out["pred_confidence"],
})
st.dataframe(
    view,
    width="stretch",
    hide_index=True,
    column_config={
        "confidence": st.column_config.ProgressColumn(
            "confidence", min_value=0.0, max_value=1.0, format="%.2f"
        )
    },
)

buf = io.StringIO()
out.to_csv(buf, index=False)
st.download_button(
    "⬇️ Download Predictions (CSV)",
    buf.getvalue().encode("utf-8-sig"),
    file_name="predictions.csv",
    mime="text/csv",
)
st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# 2. Trend graph
# --------------------------------------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("📈 Emotion Trend Over the Episode")
fig_t, share = charts.trend_figure(out, labels)
st.pyplot(fig_t)
plt.close(fig_t)

with st.expander("Trend values (share per bin)"):
    tbl = share.copy()
    tbl.index = [f"{i}-{i + charts.BIN_MIN} min" for i in tbl.index]
    st.dataframe(tbl.loc[:, (tbl > 0).any()].round(3), width="stretch")
st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# 3. Timeline
# --------------------------------------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("🕒 Per-Clip Emotion Timeline")
fig_l = charts.timeline_figure(out, labels)
st.pyplot(fig_l)
plt.close(fig_l)
st.markdown("</div>", unsafe_allow_html=True)
