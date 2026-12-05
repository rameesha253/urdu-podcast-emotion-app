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

st.set_page_config(page_title="Urdu Podcast Emotion Analyser", layout="wide")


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
    st.header("About")
    st.markdown(
        "This app predicts the emotion of every clip of a transcribed Urdu podcast episode.\n\n"
        "**Model:** a multilingual sentence encoder "
        "(`paraphrase-multilingual-MiniLM-L12-v2`, mean pooling) followed by a small "
        "PyTorch classifier trained on human-labelled Urdu podcast clips.\n\n"
        "**Emotions (12):** neutral, anger, happy, hopeful, sad, sarcastic, contempt, "
        "excited, surprise, sympathetic, disgust, fear.\n\n"
        "**Input:** a CSV with one row per clip and at least the columns `start_s` "
        "(seconds from the start) and `transcript` (Urdu text).\n\n"
        "Predictions use the text only; tone of voice is not used."
    )

# --------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------
st.title("Urdu Podcast Emotion Analyser")
st.write("Upload a transcribed podcast episode (CSV) to get per-clip emotions and how they "
         "change over the episode.")

uploaded = st.file_uploader("Episode CSV", type=["csv"])
if uploaded is None:
    st.info("Waiting for a CSV file with columns `start_s` and `transcript`.")
    st.stop()

try:
    raw = pd.read_csv(uploaded, encoding="utf-8-sig")
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

raw.columns = [str(c).strip() for c in raw.columns]
if "transcript" not in raw.columns:          # course CSVs name the column human_transcript
    for alt in ["human_transcript", "text"]:
        if alt in raw.columns:
            raw = raw.rename(columns={alt: "transcript"}); break
missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error("Missing required column(s): " + ", ".join(f"`{c}`" for c in missing)
             + f". Found columns: {', '.join(map(str, raw.columns)) or '(none)'}.")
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
    st.warning(f"The file has {len(df):,} rows (more than {LARGE_FILE_ROWS:,}). "
               "Processing will take longer on a free CPU, but it will still run.")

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

    emb = md.embed_texts(df["transcript"].tolist(), tok, enc,
                         max_len=int(cfg.get("max_len", 128)), batch_size=32,
                         progress=_progress)
    pred, conf = md.predict_labels(emb, clf, cfg)
    bar.progress(1.0, text=f"Done: {len(df)} clips in {time.time() - t0:.1f} s")
    st.session_state["pred_key"] = key
    st.session_state["pred"] = (pred, conf)
pred, conf = st.session_state["pred"]

out = df.copy()
out["pred_emotion"] = pred
out["pred_confidence"] = np.round(conf, 4)

# --------------------------------------------------------------------------------------
# 1. Table + download
# --------------------------------------------------------------------------------------
st.subheader("Predicted emotion per clip")
view = pd.DataFrame({
    "start": out["start_s"].map(charts.mmss),
    "transcript": out["transcript"].map(charts.shorten),
    "predicted emotion": out["pred_emotion"],
    "confidence": out["pred_confidence"],
})
st.dataframe(view, width="stretch", hide_index=True,
             column_config={"confidence": st.column_config.ProgressColumn(
                 "confidence", min_value=0.0, max_value=1.0, format="%.2f")})
buf = io.StringIO()
out.to_csv(buf, index=False)
st.download_button("Download predictions (CSV)", buf.getvalue().encode("utf-8-sig"),
                   file_name="predictions.csv", mime="text/csv")

dist = out["pred_emotion"].value_counts()
st.caption("Overall: " + ", ".join(f"{k} {v / len(out):.0%}" for k, v in dist.items()))

# --------------------------------------------------------------------------------------
# 2. Trend graph
# --------------------------------------------------------------------------------------
st.subheader("Emotion trend over the episode")
fig_t, share = charts.trend_figure(out, labels)
st.pyplot(fig_t)
plt.close(fig_t)
with st.expander("Trend values (share per bin)"):
    tbl = share.copy()
    tbl.index = [f"{i}-{i + charts.BIN_MIN} min" for i in tbl.index]
    st.dataframe(tbl.loc[:, (tbl > 0).any()].round(3), width="stretch")

# --------------------------------------------------------------------------------------
# 3. Timeline
# --------------------------------------------------------------------------------------
st.subheader("Per-clip emotion timeline")
fig_l = charts.timeline_figure(out, labels)
st.pyplot(fig_l)
plt.close(fig_l)
