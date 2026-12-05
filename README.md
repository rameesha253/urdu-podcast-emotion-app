# Urdu Podcast Emotion Analyser (Streamlit app)

Upload a transcribed Urdu podcast episode (CSV) and get:

1. a table with the predicted emotion and confidence for every clip (downloadable as CSV),
2. the emotion trend over the episode (share of each emotion in each 5-minute bin),
3. a per-clip emotion timeline.

The model is a frozen multilingual sentence encoder
(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, mean pooling, max 128 tokens)
followed by a small PyTorch classifier over 12 emotions: neutral, anger, happy, hopeful, sad,
sarcastic, contempt, excited, surprise, sympathetic, disgust, fear.

The trained classifier in `model/` is the best MiniLM model of the experiments (MLP, 12 human
emotion classes, selected on validation macro-F1); its test macro-F1 is 0.17 (12 classes) and 0.24
when collapsed to 7 classes.

## Input format

A CSV, one row per clip, UTF-8, with at least:

| column       | meaning                                   |
|--------------|-------------------------------------------|
| `start_s`    | start of the clip in seconds from the start of the episode |
| `transcript` | Urdu transcript of the clip               |

Other columns (e.g. `end_s`, `speaker`, `segment_id`) are kept and returned in the download.
If `end_s` is present it is used for the timeline segment lengths. Empty transcripts are
treated as empty strings; rows are sorted by `start_s`. Files above 2,000 rows trigger a
warning but are still processed.

`sample_episode.csv` is a tiny synthetic 3-clip file (made-up Urdu sentences) for a quick test.

## Files

```
app.py              Streamlit app
model_def.py        classifier classes (LinearClf, MLPClf, ContextAttention), loading, embedding, prediction
charts.py           trend and timeline plots, fixed colour per emotion
test_smoke.py       loads the model, embeds sample_episode.csv, checks output shapes and timing
check_app.py        runs the app headless with the sample CSV and checks the server starts
requirements.txt    pinned, CPU-only
model/config.json   model description (encoder, arch, sizes, labels, optional standardisation)
model/weights.pt    classifier state_dict
```

## Model files

`model/config.json`:

```json
{
  "encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "pooling": "mean",
  "max_len": 128,
  "arch": "mlp",
  "in_dim": 384,
  "hidden": 256,
  "dropout": 0.3,
  "context": 0,
  "labels": ["neutral","anger","happy","hopeful","sad","sarcastic","contempt",
             "excited","surprise","sympathetic","disgust","fear"]
}
```

* `arch`: `"linear"` (`LinearClf`), `"mlp"` (`MLPClf`) or `"context"` (`ContextAttention`, which
  predicts the whole episode at once; `context` is the window size k).
* Optional `"standardize": {"mean": [...], "std": [...]}` is applied as `(x - mean) / std`
  before the classifier.
* `weights.pt` is `torch.save(model.state_dict(), "weights.pt")` for the matching class in
  `model_def.py`.

The encoder itself is **not** stored in the repository; it is downloaded from Hugging Face
(~470 MB) the first time the app starts and then cached.

## Run locally

```bash
cd app
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a CSV (for example `sample_episode.csv`).

Optional checks without a browser:

```bash
python test_smoke.py     # model + embedding + shape checks, prints a timing estimate
python check_app.py      # runs the app with the sample CSV and starts the server briefly
```

To keep the Hugging Face cache on another drive, set `HF_HOME` before running
(Windows: `set HF_HOME=D:\hf_cache`).

## Deploy on Streamlit Community Cloud (step by step)

1. **Check the model.** The trained `config.json` and `weights.pt` are already in `model/`.
   Run `python test_smoke.py` once to confirm they load.
2. **Create a GitHub repository** (public, or private if your Streamlit account is linked to
   it), e.g. `urdu-podcast-emotion-app`.
3. **Add only the contents of this `app/` folder** to the repository root:
   `app.py`, `model_def.py`, `charts.py`, `requirements.txt`, `README.md`,
   `model/config.json`, `model/weights.pt`.
   **Do not add any project data**: no episode CSVs, audio, labels, embeddings or notebooks.
   The MLP weights are about 0.4 MB, well under GitHub's 100 MB file limit.
4. **CPU torch.** `requirements.txt` already contains, at the top,
   ```
   --extra-index-url https://download.pytorch.org/whl/cpu
   torch==2.15.0+cpu
   ```
   Keep the `--extra-index-url` line **above** the `torch` line. Without it pip installs the
   much larger CUDA build, which can exceed the free tier's disk/memory limits.
5. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app** →
   **Deploy a public app from GitHub**.
6. Choose the repository, branch `main`, and main file path **`app.py`**.
7. Open **Advanced settings** and pick **Python 3.11**. No secrets are needed.
8. Click **Deploy**. The first build installs the requirements (a few minutes); the first
   page load then downloads the encoder from Hugging Face (about 1 minute). Later loads use
   the cache (`st.cache_resource`), so the model is loaded only once per server.
9. Copy the public URL (`https://<your-app>.streamlit.app`) for the report and the viva.
10. **Test with an episode that was NOT used for training** (one of the held-out test
    episodes): upload its CSV, check that the table, trend graph and timeline appear, note the
    processing time shown under the progress bar (should be well under 2 minutes for ~150
    clips), and **take a screenshot** of the full page for the report
    (save it as `report/figures/app.png`). Do not commit that CSV to the repository.

### Troubleshooting

* *"Missing required column(s)"*: the CSV must contain `start_s` and `transcript` exactly.
* *App sleeps*: free apps go to sleep after inactivity; open the link before the demo to wake it.
* *Memory errors on the free tier*: make sure the CPU torch wheel is used (step 4).
