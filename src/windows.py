"""Stage 2 - windowing and tokenization.

HDFS        : session windows keyed by block id; a session is anomalous if its
              block id is labelled Anomaly in anomaly_label.csv.
BGL / Tbird : sliding window of length ell, stride s over the time-ordered
              template-id stream; a window is anomalous if ANY line in it is
              tagged.

Writes data/proc/<dataset>_windows.npz with:
  X : int32 array [N, ell]  (template ids, right-padded with 0)
  y : int8  array [N]       (1 anomaly / 0 normal)
and prints #windows, anomaly ratio, and vocab size.

Usage:
    python -m src.windows --dataset hdfs
"""
import argparse
import csv

import numpy as np

import config as C

PAD = 0  # reserve 0 for padding; template ids are >= 1


def _load_parsed(dataset):
    rows = []
    with open(C.PROC / f"{dataset}_parsed.csv") as f:
        r = csv.DictReader(f)
        for d in r:
            rows.append((d["group"], int(d["tid"]), int(d["label"])))
    return rows


def _sessionize_hdfs(rows):
    labels = {}
    with open(C.RAW / C.DATASETS["hdfs"]["label_csv"]) as f:
        for d in csv.DictReader(f):
            labels[d["BlockId"]] = 1 if d["Label"].strip().lower() == "anomaly" else 0
    sessions = {}
    for group, tid, _ in rows:
        if not group:
            continue
        sessions.setdefault(group, []).append(tid)
    X, y = [], []
    for blk, seq in sessions.items():
        X.append(seq)
        y.append(labels.get(blk, 0))
    return X, y


def _slide(rows, ell, stride):
    tids = [t for _, t, _ in rows]
    labs = [l for _, _, l in rows]
    X, y = [], []
    for start in range(0, max(1, len(tids) - ell + 1), stride):
        win = tids[start:start + ell]
        if len(win) < ell:
            break
        X.append(win)
        y.append(1 if any(labs[start:start + ell]) else 0)
    return X, y


def _pad(seqs, ell):
    out = np.full((len(seqs), ell), PAD, dtype=np.int32)
    for i, s in enumerate(seqs):
        s = s[:ell]
        out[i, :len(s)] = s
    return out


def build(dataset, force: bool = False):
    out = C.PROC / f"{dataset}_windows.npz"
    if out.exists() and not force:
        print(f"[windows] {dataset}: {out} already exists -- skipping "
              f"(use --force to rebuild).")
        return out
    rows = _load_parsed(dataset)
    if C.DATASETS[dataset]["label_mode"] == "session":
        X, y = _sessionize_hdfs(rows)
    else:
        X, y = _slide(rows, C.WINDOW_LEN, C.STRIDE)
    Xp = _pad(X, C.WINDOW_LEN)
    y = np.asarray(y, dtype=np.int8)
    vocab = int(Xp.max()) if Xp.size else 1
    out = C.PROC / f"{dataset}_windows.npz"
    np.savez_compressed(out, X=Xp, y=y, vocab=vocab)
    ratio = 100.0 * y.mean() if len(y) else 0.0
    print(f"[windows] {dataset}: N={len(y)}  anomaly={ratio:.2f}%  vocab={vocab} -> {out}")
    print(f"[windows] {dataset}: paper macros  Win={len(y)}  Ano={ratio:.2f}%")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(C.DATASETS))
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    a = ap.parse_args()
    build(a.dataset, a.force)
