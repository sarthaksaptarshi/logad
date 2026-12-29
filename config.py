"""Central configuration for the log anomaly-detection experiments.

All paths and hyperparameters live here so every stage (parse -> windows ->
train -> quantize -> evaluate) stays consistent and matches the paper.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "proc"
RESULTS = ROOT / "results"
for d in (RAW, PROC, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

# ---- windowing (matches main.tex: ell=50, stride=1) ----
WINDOW_LEN = 50
STRIDE = 1

# ---- compact Transformer encoder (matches main.tex) ----
D_MODEL = 128
N_HEADS = 4
FFN_DIM = 256
N_LAYERS = 3

# ---- training ----
EPOCHS = 10
BATCH = 256
LR = 1e-3
VAL_FRAC = 0.1
TEST_FRAC = 0.2
SEED = 1337

# Per-dataset parsing metadata.
#   label_mode = "inline"  -> label comes from the first whitespace token of the
#                             raw line ('-' means normal; anything else anomaly)
#                             [BGL, Thunderbird]
#   label_mode = "session" -> label comes from an external anomaly_label.csv keyed
#                             by a block id matched in the line [HDFS]
DATASETS = {
    "hdfs": {
        "log": "HDFS.log",
        "label_mode": "session",
        "label_csv": "anomaly_label.csv",   # columns: BlockId,Label
        "block_regex": r"blk_-?\d+",
    },
    "bgl": {
        "log": "BGL.log",
        "label_mode": "inline",
    },
    "thunderbird": {
        "log": "Thunderbird.log",
        "label_mode": "inline",
    },
}
