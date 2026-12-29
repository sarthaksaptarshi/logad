"""Stage 1 - online log parsing with Drain3 (fixed-depth parse tree).

Reads a raw Loghub .log file one line at a time (streaming) and emits a parsed
CSV with one row per line:  idx, group, tid, label

  tid    : Drain3 template/cluster id (1..V)
  group  : block id for HDFS session windowing (empty for inline datasets)
  label  : per-line label (1 anomaly / 0 normal) for inline datasets; for HDFS
           the real label is resolved later from anomaly_label.csv, so 0 here.

Usage:
    python -m src.parse --dataset hdfs
    python -m src.parse --dataset bgl
"""
import argparse
import csv
import re

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

import config as C


def build_miner():
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = 0.4
    cfg.drain_depth = 4
    return TemplateMiner(config=cfg)


def parse(dataset: str, force: bool = False, max_lines: int = 0):
    meta = C.DATASETS[dataset]
    out = C.PROC / f"{dataset}_parsed.csv"
    if out.exists() and not force:
        print(f"[parse] {dataset}: {out} already exists -- skipping "
              f"(use --force to re-parse). This saves the full-corpus reparse.")
        return None
    src = C.RAW / meta["log"]
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found. Download from https://github.com/logpai/loghub "
            f"or run `python -m src.make_synthetic` for a smoke test."
        )
    tm = build_miner()
    blk_re = re.compile(meta["block_regex"]) if meta.get("block_regex") else None

    n = 0
    with open(src, errors="ignore") as f, open(out, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["idx", "group", "tid", "label"])
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break   # time-ordered subset to keep the parse fast on free Colab
            line = line.rstrip("\n")
            if not line:
                continue
            group, label, msg = "", 0, line
            if meta["label_mode"] == "inline":
                parts = line.split(maxsplit=1)
                tag = parts[0] if parts else "-"
                label = 0 if tag == "-" else 1
                msg = parts[1] if len(parts) > 1 else ""
            elif meta["label_mode"] == "session" and blk_re:
                m = blk_re.search(line)
                group = m.group(0) if m else ""
            r = tm.add_log_message(msg)
            w.writerow([i, group, r["cluster_id"], label])
            n += 1

    n_templates = len(tm.drain.clusters)
    print(f"[parse] {dataset}: {n} lines -> {out}")
    print(f"[parse] {dataset}: num_templates = {n_templates}   "
          f"(paper macro: \\{dataset.capitalize().replace('Thunderbird','Tbird')}Tpl)")
    return n_templates


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(C.DATASETS))
    ap.add_argument("--force", action="store_true", help="re-parse even if cached")
    ap.add_argument("--max-lines", type=int, default=0,
                    help="parse only the first N lines (0 = full corpus); "
                         "e.g. 3000000 keeps HDFS parse to a few minutes")
    a = ap.parse_args()
    parse(a.dataset, a.force, a.max_lines)
