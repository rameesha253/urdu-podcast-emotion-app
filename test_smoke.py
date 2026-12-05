"""Smoke test without the browser.

Usage (Windows, encoder cached on D:):
    set HF_HOME=D:\\hf_cache
    python test_smoke.py
"""
import os
import time
from pathlib import Path

# Local machine keeps the encoder cache on D:; never download to C:.
if "HF_HOME" not in os.environ and os.path.isdir(r"D:\hf_cache"):
    os.environ["HF_HOME"] = r"D:\hf_cache"

import numpy as np
import pandas as pd

import model_def as md

HERE = Path(__file__).resolve().parent


def main():
    md.set_threads()
    cfg, clf = md.load_classifier()
    t0 = time.time()
    tok, enc = md.load_encoder(cfg["encoder"])
    print(f"encoder loaded in {time.time() - t0:.1f} s")

    df = pd.read_csv(HERE / "sample_episode.csv", encoding="utf-8-sig")
    df["transcript"] = df["transcript"].fillna("").astype(str)
    df = df.sort_values("start_s").reset_index(drop=True)

    t0 = time.time()
    emb = md.embed_texts(df["transcript"].tolist(), tok, enc, max_len=cfg["max_len"])
    assert emb.shape == (len(df), cfg["in_dim"]), emb.shape
    assert emb.dtype == np.float32
    proba = md.predict_proba(emb, clf, cfg)
    assert proba.shape == (len(df), len(cfg["labels"])), proba.shape
    assert np.allclose(proba.sum(1), 1.0, atol=1e-4)
    labels, conf = md.predict_labels(emb, clf, cfg)
    assert len(labels) == len(df) and all(l in cfg["labels"] for l in labels)
    print(f"embedded + predicted {len(df)} clips in {time.time() - t0:.2f} s")
    print("embedding shape", emb.shape, "proba shape", proba.shape)
    print(list(zip(df["start_s"], labels, np.round(conf, 3))))

    # Empty transcript must not crash.
    e2 = md.embed_texts(["", "سلام"], tok, enc)
    assert e2.shape == (2, cfg["in_dim"])

    # Other architectures build and run with the same contract.
    import torch
    for arch, extra in [("linear", {}), ("context", {"context": 2})]:
        c2 = dict(cfg, arch=arch, **extra)
        m = md.build_classifier(c2).eval()
        p = md.predict_proba(emb, m, c2)
        assert p.shape == proba.shape, (arch, p.shape)
        # state_dict round trip
        m2 = md.build_classifier(c2)
        m2.load_state_dict(m.state_dict())
    # standardize path
    # standardize path: pre-standardising by hand with an identity transform gives the same result
    st = cfg.get("standardize")
    if st:
        emb_std = ((emb - np.array(st["mean"])) / np.array(st["std"])).astype(np.float32)
        c3 = dict(cfg, standardize={"mean": [0.0] * cfg["in_dim"], "std": [1.0] * cfg["in_dim"]})
        assert np.allclose(md.predict_proba(emb_std, clf, c3), proba, atol=1e-4)

    # Timing estimate for ~150 clips of realistic length.
    long_text = " ".join(df["transcript"].tolist()) * 2
    t0 = time.time()
    md.embed_texts([long_text] * 64, tok, enc, max_len=cfg["max_len"])
    dt = time.time() - t0
    print(f"64 clips at max length: {dt:.1f} s -> ~{dt * 150 / 64:.0f} s for 150 clips")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
