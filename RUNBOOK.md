# Reproducibility Runbook — Low-Precision Small Transformers for Streaming Log Anomaly Detection

Step-by-step instructions to run every experiment in the paper **inside Visual
Studio Code**, on a commodity Intel Core i7 x86-64 CPU (16 GB RAM), using only
publicly available, non-licensed Loghub datasets. Fill the measured numbers back
into `main.tex` at the end.

---

## 0. Datasets (public, non-licensed)

All three corpora are distributed for research by the LogPAI **Loghub**
collection — free to download, no commercial license required (cite Loghub in
the paper, which `refs.bib` already does):

- Landing page / download links: `https://github.com/logpai/loghub`
- Mirror with DOIs: Loghub on Zenodo (linked from the GitHub README)

Datasets used:

| Dataset | File you need | Label source |
|---|---|---|
| HDFS | `HDFS_v1` (`HDFS.log` + `anomaly_label.csv`) | block-session labels |
| BGL | `BGL.log` | per-line alert tag (non-`-` = anomaly) |
| Thunderbird | `Thunderbird.log` (use a time-ordered subset, e.g. first 10–20 M lines) | per-line alert tag |

> Start with HDFS — it is the smallest and has clean session-level labels.

---

## 1. Prerequisites

1. Install **Python 3.10+** and **VS Code**.
2. In VS Code, install the extensions: **Python**, **Pylance**, and **Jupyter**
   (Extensions panel, `Ctrl+Shift+X`).
3. Optional but recommended: **Error Lens** and **Even Better TOML**.

---

## 2. Project layout

Open an empty folder in VS Code (`File > Open Folder`) and create:

```
logad/
├── data/
│   ├── raw/          # put downloaded *.log + anomaly_label.csv here
│   └── proc/         # parsed/windowed artifacts (generated)
├── src/
│   ├── parse.py      # Drain3 online parsing
│   ├── windows.py    # sliding / session windowing
│   ├── dataset.py    # torch Dataset + tokenizer
│   ├── model.py      # compact Transformer encoder
│   ├── train.py      # FP32 + AMP + QAT training
│   ├── quantize_ptq.py  # INT8 post-training quantization
│   └── evaluate.py   # F1/P/R + latency/throughput/memory/size
├── requirements.txt
└── .vscode/launch.json
```

---

## 3. Virtual environment

Open the VS Code terminal (`Ctrl+``) and run:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
```

Then press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.

`requirements.txt`:

```
torch>=2.2
onnx>=1.15
onnxruntime>=1.17
drain3>=0.9.11
scikit-learn>=1.3
numpy
pandas
psutil
tqdm
```

Install:

```bash
pip install -r requirements.txt
```

(CPU-only PyTorch is fine — there is no GPU at serving time by design.)

---

## 4. Step 1 — Online parsing with Drain3 (`src/parse.py`)

Drain3 assigns each raw line a template id in a single streaming pass.

```python
import sys, json
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

def parse(in_path, out_path):
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = 0.4          # similarity threshold
    cfg.drain_depth = 4             # fixed-depth tree
    tm = TemplateMiner(config=cfg)
    with open(in_path, errors="ignore") as f, open(out_path, "w") as g:
        for line in f:
            r = tm.add_log_message(line.rstrip("\n"))
            g.write(f"{r['cluster_id']}\n")   # template id stream
    print("num templates:", len(tm.drain.clusters))

if __name__ == "__main__":
    parse(sys.argv[1], sys.argv[2])
```

Run (Terminal):

```bash
python src/parse.py data/raw/HDFS.log data/proc/hdfs_ids.txt
```

Record the printed **template count** → paper macro `\HdfsTpl` (and `\BglTpl`,
`\TbirdTpl`).

---

## 5. Step 2 — Windowing (`src/windows.py`)

- **HDFS:** session windows keyed by `blk_<id>` extracted from each line; label a
  session anomalous if its block id is anomalous in `anomaly_label.csv`.
- **BGL / Thunderbird:** sliding window of length `ℓ=50`, stride `s=1` over the
  time-ordered id stream; a window is anomalous if any line in it is tagged.

Emit `X` (list of id-sequences) and `y` (0/1) to `data/proc/<ds>_windows.npz`.
Record **#windows** and **anomaly %** → macros `\HdfsWin`/`\HdfsAno`, etc.

---

## 6. Step 3 — Model (`src/model.py`)

Compact Transformer encoder matching the paper
(`L=3`, `d_model=128`, `heads=4`, `FFN=256`):

```python
import torch, torch.nn as nn

class LogTransformer(nn.Module):
    def __init__(self, vocab, d=128, heads=4, ff=256, layers=3, ell=50):
        super().__init__()
        self.emb = nn.Embedding(vocab + 2, d)         # +OOV, +PAD
        self.pos = nn.Parameter(torch.zeros(1, ell, d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 2)
    def forward(self, x):
        h = self.emb(x) + self.pos[:, :x.size(1)]
        h = self.enc(h).mean(dim=1)                    # mean-pool window
        return self.head(h)
```

Report the parameter count → macro `\ParamFp`
(`sum(p.numel() for p in model.parameters())/1e6`).

---

## 7. Step 4 — Train the FP32 baseline (`src/train.py`)

Standard training loop with `CrossEntropyLoss` (weight the anomaly class to
handle imbalance), Adam, early stopping on validation F1. Save `fp32.pt`. This is
the reference accuracy for all variants.

---

## 8. Step 5 — FP16/BF16 mixed precision (AMP)

No retraining of weights — run inference under autocast:

```python
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits = model(x)
```

(On CPU, BF16 is the stable half type; use FP16 if you also evaluate on a GPU.)

---

## 9. Step 6 — INT8 post-training quantization (`src/quantize_ptq.py`)

**Dynamic PTQ (simplest, linear layers):**

```python
import torch
q = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
torch.save(q.state_dict(), "int8_dynamic.pt")
```

**Static PTQ via ONNX Runtime (calibrated):**

```bash
python -c "import torch; m=...; torch.onnx.export(m, dummy, 'fp32.onnx', opset_version=17)"
```

```python
from onnxruntime.quantization import quantize_static, CalibrationDataReader
# feed ~200 calibration windows through a CalibrationDataReader
quantize_static("fp32.onnx", "int8.onnx", calibration_data_reader=reader)
```

Serve INT8 with `onnxruntime.InferenceSession("int8.onnx")`.

---

## 10. Step 7 — INT8 quantization-aware training (QAT)

Insert fake-quant nodes, fine-tune a few epochs from the FP32 weights, then
convert:

```python
import torch.ao.quantization as tq
model.qconfig = tq.get_default_qat_qconfig("x86")
tq.prepare_qat(model, inplace=True)
# ... fine-tune for 2–3 epochs ...
model.eval(); int8_qat = tq.convert(model)
```

Same integer kernels as PTQ at serving time → same size/latency, higher recall.

---

## 11. Step 8 — Measure accuracy + systems cost (`src/evaluate.py`)

For each `(dataset, precision)`:

**Accuracy** — on the held-out test split:

```python
from sklearn.metrics import precision_recall_fscore_support
p, r, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average="binary", pos_label=1)
```

**Latency (p50/p99) and throughput** — time single-window inference, warm cache:

```python
import time, numpy as np
lat = []
for w in test_windows:                 # one window at a time (streaming)
    t = time.perf_counter(); _ = infer(w); lat.append((time.perf_counter()-t)*1e3)
lat = np.array(lat)
p50, p99 = np.percentile(lat, 50), np.percentile(lat, 99)      # ms
throughput = (len(test_windows) * WINDOW_LEN) / (lat.sum()/1e3) # logs/sec
```

**Peak memory** — run the eval under `psutil`:

```python
import psutil, os
peak_mb = psutil.Process(os.getpid()).memory_info().rss / 1e6
```

(or launch with `python -m memory_profiler src/evaluate.py` for a tighter peak.)

**Model size on disk** — `os.path.getsize("int8.onnx")/1e6` (MB).

---

## 12. Step 9 — Fill the paper

Map each measured number to its macro at the top of `main.tex`:

- Accuracy/latency table → `\<Dataset><Precision><Metric>`
  (e.g. `\renewcommand{\HdfsInF}{91.2}`)
- Footprint → `\SizeFp \SizeMx \SizeIn \SizeQt`, `\ParamFp`
- Dataset stats → `\HdfsTpl \HdfsWin \HdfsAno`, etc.
- Pareto plot coordinates → `\HdfsInLatN`/`\HdfsInFN`, … (bare numbers)
- Headline → `\HeadSpeedup \HeadMemCut \HeadFoneDelta`

Any value left as `\tbd{...}` renders **red** in the PDF, so nothing unfilled can
slip into submission. Recompile with `latexmk -pdf main.tex`.

---

## 13. VS Code run/debug config (`.vscode/launch.json`)

Lets you run each stage with F5 and set breakpoints:

```json
{
  "version": "0.2.0",
  "configurations": [
    {"name": "Parse HDFS", "type": "debugpy", "request": "launch",
     "program": "src/parse.py", "args": ["data/raw/HDFS.log", "data/proc/hdfs_ids.txt"]},
    {"name": "Train FP32", "type": "debugpy", "request": "launch",
     "program": "src/train.py", "args": ["--dataset", "hdfs", "--precision", "fp32"]},
    {"name": "PTQ INT8", "type": "debugpy", "request": "launch",
     "program": "src/quantize_ptq.py", "args": ["--dataset", "hdfs"]},
    {"name": "Evaluate", "type": "debugpy", "request": "launch",
     "program": "src/evaluate.py", "args": ["--dataset", "hdfs", "--precision", "int8"]}
  ]
}
```

**Tip:** prototype in a Jupyter notebook (`# %%` cells) inside VS Code for the
parsing/windowing exploration, then move stable code into `src/` for the timed
runs — timing must be measured from scripts, not notebooks, to avoid interpreter
overhead.

---

## 14. Suggested run order

```
HDFS:  parse → windows → train(fp32) → eval(fp32,amp) → ptq → eval(int8) → qat → eval(qat)
BGL:   (repeat)
Thunderbird: (repeat, on a 10–20 M-line subset)
```

Run HDFS end-to-end first to validate the pipeline, then batch BGL and
Thunderbird. Each full dataset × 4 precisions is one block of Table II.
