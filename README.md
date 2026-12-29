# Low-Precision Small Transformers for Streaming Log Anomaly Detection

Reference implementation and IEEE HPEC paper studying the **accuracy vs. systems-cost
trade-off** of quantizing a compact Transformer log anomaly detector (FP32 →
FP16/BF16 → INT8 PTQ → INT8 QAT) for real-time streaming on a commodity CPU.

Pipeline: **Drain3 online parsing → sliding/session windowing → compact Transformer
encoder (3 layers, d=128) → anomaly classification**, evaluated on the public Loghub
corpora **HDFS, BGL, Thunderbird**.

## Headline results (full run, commodity x86-64 CPU)

See [`results/results.csv`](results/results.csv) for all 15 rows; the paper is in
[`paper/`](paper/) ([main.pdf](paper/main.pdf)).

| Finding | Evidence |
|---|---|
| **Quantization is accuracy-free** | INT8 changes F1 by <0.3 pts on all 3 corpora; identical on HDFS |
| **QAT improves anomaly recall** | BGL 99.3→99.72, Thunderbird 99.49→99.83 at the INT8 footprint |
| **INT8 shrinks the model 2.6–3.3×** | e.g. Thunderbird 4.38→1.32 MB; grows with template vocabulary |
| **FP16/BF16 is ~3.4× slower on CPU** | BGL throughput 17,208→4,867 logs/s, same accuracy — avoid on CPU |
| **INT8 = footprint win, not speed** | at this model scale p50 is flat/slightly higher; ONNX session overhead dominates |

## Reproduce

**Easiest — run headless on Kaggle** (no disconnects): open
[`notebooks/Log_Anomaly_LowPrecision_Kaggle.ipynb`](notebooks), turn on Internet +
CPU, then **Save & Run All (Commit)**. It downloads the corpora, runs all three
datasets, and writes `results/results.csv`. A Google Colab version is alongside it.

**Locally:**
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make selftest        # smoke test on synthetic data (no downloads)
# then put the real Loghub logs in data/raw/ and:
make run DS=bgl      # repeat for hdfs, thunderbird
```
Download HDFS/BGL/Thunderbird from https://github.com/logpai/loghub (cite Loghub).
`evaluate` prints ready-to-paste `\renewcommand` lines for the paper macros.

## Layout

```
config.py              paths + hyperparameters (matches the paper)
src/                   parse, windows, dataset, model, train, quantize_ptq, evaluate
notebooks/             Kaggle + Colab notebooks (self-contained, headless-ready)
results/results.csv    the full measured results (3 datasets x 5 precisions)
paper/                 IEEE HPEC paper (main.tex, refs.bib, IEEEtran.*, main.pdf)
Makefile, requirements.txt
```

## Notes on methodology

- HDFS and Thunderbird use time-ordered prefixes (3M / 2M lines); BGL is full.
  Sliding windows use stride 25 to avoid redundant near-duplicate windows.
- INT8 QAT is evaluated from its fake-quant model (faithful INT8 numerics);
  serving size/latency are taken from the INT8 artifact (same integer kernels).
- Timing is single-process, warm-cache, CPU only (no GPU at serving time).

## License / data

Code: add your preferred license (e.g. MIT) as `LICENSE`. Datasets belong to the
Loghub project and are not redistributed here — download them from the link above.
