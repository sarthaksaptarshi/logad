"""Stage 5 - evaluation: accuracy + systems cost for one precision.

Precisions:
  fp32     full-precision PyTorch
  amp      FP16/BF16 autocast (BF16 on CPU)
  int8     static INT8 via ONNX Runtime (recommended full-graph INT8)
  int8dyn  dynamic INT8 via PyTorch (Linear layers)
  qat      INT8 quantization-aware-trained model

Reports: F1 / precision / recall, p50 & p99 per-window latency (ms), throughput
(logs/s), peak RAM (MB), model size (MB). Appends a row to results/results.csv
and prints the matching LaTeX \renewcommand lines for main.tex.

Usage:
    python -m src.evaluate --dataset hdfs --precision fp32
    python -m src.evaluate --dataset hdfs --precision all
"""
import argparse
import csv
import json
import os
import resource
import time

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support

import config as C
from src.dataset import load_splits
from src.model import LogTransformer

# The TransformerEncoder eval fast-path introspects module attributes in a way
# that breaks once Linear layers are dynamically quantized; disable it so every
# precision runs the same (portable) attention path.
try:
    torch.backends.mha.set_fastpath_enabled(False)
except Exception:
    pass

MODELS = C.ROOT / "models"
MACRO_DS = {"hdfs": "Hdfs", "bgl": "Bgl", "thunderbird": "Tbird"}
MACRO_PREC = {"fp32": "Fp", "amp": "Mx", "int8": "In", "int8dyn": "In", "qat": "Qt"}
LAT_CAP = 3000  # cap windows used for timing to keep eval quick


def _peak_ram_mb():
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 1024.0  # Linux reports KB


def _size_mb(path):
    return os.path.getsize(path) / 1e6 if os.path.exists(path) else float("nan")


def _build_runner(dataset, precision, vocab):
    """Return (predict_one, predict_batch, size_path).
      predict_one([1,ell])  -> class int        (used for per-window latency)
      predict_batch([N,ell]) -> np.ndarray[N]    (used for fast accuracy)
    """
    if precision in ("fp32", "amp"):
        m = LogTransformer(vocab)
        m.load_state_dict(torch.load(MODELS / f"{dataset}_fp32.pt"))
        m.eval()
        ctx = (torch.autocast("cpu", dtype=torch.bfloat16) if precision == "amp"
               else _nullctx())
        def fb(X):
            with torch.no_grad(), ctx:
                return m(torch.as_tensor(X)).argmax(1).numpy()
        return (lambda x: int(fb(x)[0])), fb, MODELS / f"{dataset}_fp32.pt"

    if precision == "int8dyn":
        m = LogTransformer(vocab)
        m.load_state_dict(torch.load(MODELS / f"{dataset}_fp32.pt"))
        m.eval()
        q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        def fb(X):
            with torch.no_grad():
                return q(torch.as_tensor(X)).argmax(1).numpy()
        return (lambda x: int(fb(x)[0])), fb, MODELS / f"{dataset}_int8_dynamic.pt"

    if precision == "qat":
        from src.train import qat_skeleton
        import torch.ao.quantization as tq
        m = qat_skeleton(vocab)
        m.load_state_dict(torch.load(MODELS / f"{dataset}_qat.pt"))
        m.apply(tq.disable_observer)
        m.eval()
        def fb(X):
            with torch.no_grad():
                return m(torch.as_tensor(X)).argmax(1).numpy()
        onnx_int8 = MODELS / f"{dataset}_int8.onnx"
        size = onnx_int8 if onnx_int8.exists() else MODELS / f"{dataset}_qat.pt"
        return (lambda x: int(fb(x)[0])), fb, size

    if precision == "int8":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(MODELS / f"{dataset}_int8.onnx"),
                                    providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        def fb(X):
            out = sess.run(None, {name: np.ascontiguousarray(X, dtype=np.int64)})[0]
            return out.argmax(1)
        return (lambda x: int(fb(x)[0])), fb, MODELS / f"{dataset}_int8.onnx"

    raise ValueError(precision)


class _nullctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _batched_predict(predict_batch, X, bs=4096):
    """Score all rows of X in chunks -> np.ndarray[N] of class predictions."""
    out = np.empty(len(X), dtype=np.int64)
    for i in range(0, len(X), bs):
        out[i:i+bs] = predict_batch(X[i:i+bs])
    return out


def evaluate(dataset, precision):
    _, _, te, vocab = load_splits(dataset)
    X = te.X.numpy()
    y = te.y.numpy()
    predict, predict_batch, size_path = _build_runner(dataset, precision, vocab)

    # accuracy (batched -- far faster than per-window; QAT uses its fake-quant model)
    y_pred = _batched_predict(predict_batch, X)
    p, r, f1, _ = precision_recall_fscore_support(
        y, y_pred, average="binary", zero_division=0)

    # latency source: QAT is served by the INT8 integer kernels, so time those
    lat_predict = predict
    if precision == "qat" and (MODELS / f"{dataset}_int8.onnx").exists():
        lat_predict, _, _ = _build_runner(dataset, "int8", vocab)

    # latency / throughput (per-window, warm)
    cap = min(LAT_CAP, len(X))
    for i in range(min(50, cap)):          # warmup
        lat_predict(X[i:i+1])
    lat = np.empty(cap)
    for i in range(cap):
        t0 = time.perf_counter(); lat_predict(X[i:i+1]); lat[i] = (time.perf_counter()-t0)*1e3
    p50, p99 = float(np.percentile(lat, 50)), float(np.percentile(lat, 99))
    throughput = cap * C.WINDOW_LEN / (lat.sum() / 1e3)

    row = dict(dataset=dataset, precision=precision,
               f1=round(100*f1, 2), precision_pct=round(100*p, 2), recall=round(100*r, 2),
               p50_ms=round(p50, 3), p99_ms=round(p99, 3),
               throughput=round(throughput, 1),
               peak_ram_mb=round(_peak_ram_mb(), 1), size_mb=round(_size_mb(size_path), 3))

    # persist
    out = C.RESULTS / "results.csv"
    write_header = not out.exists()
    with open(out, "a", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(row))
        if write_header:
            w.writeheader()
        w.writerow(row)

    # report
    print("\n[eval] " + " | ".join(f"{k}={v}" for k, v in row.items()))
    ds, pr = MACRO_DS[dataset], MACRO_PREC[precision]
    print(f"[eval] LaTeX macros for main.tex:")
    print(f"  \\renewcommand{{\\{ds}{pr}F}}{{{row['f1']}}}   "
          f"\\renewcommand{{\\{ds}{pr}P}}{{{row['precision_pct']}}}   "
          f"\\renewcommand{{\\{ds}{pr}R}}{{{row['recall']}}}")
    print(f"  \\renewcommand{{\\{ds}{pr}Lo}}{{{row['p50_ms']}}}  "
          f"\\renewcommand{{\\{ds}{pr}Hi}}{{{row['p99_ms']}}}  "
          f"\\renewcommand{{\\{ds}{pr}Tp}}{{{int(row['throughput'])}}}  "
          f"\\renewcommand{{\\{ds}{pr}Ram}}{{{int(row['peak_ram_mb'])}}}")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(C.DATASETS))
    ap.add_argument("--precision", default="fp32",
                    choices=["fp32", "amp", "int8", "int8dyn", "qat", "all"])
    a = ap.parse_args()
    precs = ["fp32", "amp", "int8dyn", "int8", "qat"] if a.precision == "all" else [a.precision]
    for pr in precs:
        try:
            evaluate(a.dataset, pr)
        except FileNotFoundError as e:
            print(f"[eval] skip {pr}: {e}")
