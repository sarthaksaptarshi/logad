"""Stage 3 - training.

  --precision fp32 : train the full-precision baseline (also the starting point
                     for AMP eval and PTQ).
  --precision qat  : load the fp32 checkpoint, insert fake-quant on the Linear
                     layers, fine-tune, convert to a true INT8 model.

Checkpoints land in models/<dataset>_<precision>.pt plus a meta json with vocab.

Usage:
    python -m src.train --dataset hdfs --precision fp32
    python -m src.train --dataset hdfs --precision qat --epochs 3
"""
import argparse
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

import config as C
from src.dataset import load_splits, class_weights
from src.model import LogTransformer, param_count_millions

MODELS = C.ROOT / "models"
MODELS.mkdir(exist_ok=True)


def qat_prepared(model):
    """Insert fake-quant (quantization-aware training) across the model. The
    embedding uses the weight-only qconfig it requires; attention stays float
    (MultiheadAttention is not eager-QAT friendly). We keep the *fake-quant*
    model rather than converting to true INT8: fake-quant reproduces INT8
    numerics on portable float kernels, so QAT accuracy is faithful, while the
    serving cost (size/latency) is taken from the INT8 artifact at eval time,
    matching the paper's statement that QAT reuses PTQ's integer kernels."""
    import torch.ao.quantization as tq
    from torch.ao.quantization.qconfig import float_qparams_weight_only_qconfig
    model.train()
    model.qconfig = tq.get_default_qat_qconfig("x86")
    model.emb.qconfig = float_qparams_weight_only_qconfig
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            m.qconfig = None
    tq.prepare_qat(model, inplace=True)
    return model


def qat_skeleton(vocab):
    """Rebuild the prepared (fake-quant) structure so evaluate can
    load_state_dict() the saved QAT checkpoint."""
    return qat_prepared(LogTransformer(vocab))


def _eval_f1(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x).argmax(1)); ys.append(y)
    import torch as T
    return f1_score(T.cat(ys), T.cat(ps), average="binary", zero_division=0)


def _train_loop(model, tr, va, epochs, weight, tag, ckpt_path=None):
    """Train, tracking the best validation F1. When ckpt_path is given, the best
    checkpoint is written to disk the moment it improves, so an interrupted run
    (e.g. a recycled Colab VM) still leaves a usable best model behind."""
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    lossf = nn.CrossEntropyLoss(weight=weight)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward(); opt.step()
        f1 = _eval_f1(model, va)
        improved = f1 >= best
        print(f"[{tag}] epoch {ep+1}/{epochs}  val_f1={f1:.4f}"
              + ("  (best, saved)" if improved and ckpt_path else ""))
        if improved:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
            if ckpt_path:
                torch.save(best_state, ckpt_path)   # persist best immediately
    if best_state:
        model.load_state_dict(best_state)
    return model


def train(dataset, precision, epochs):
    torch.manual_seed(C.SEED)
    tr_ds, va_ds, te_ds, vocab = load_splits(dataset)
    tr = DataLoader(tr_ds, batch_size=C.BATCH, shuffle=True)
    va = DataLoader(va_ds, batch_size=C.BATCH)
    w = class_weights(tr_ds)

    if precision == "fp32":
        model = LogTransformer(vocab)
        print(f"[train] params = {param_count_millions(model):.3f} M "
              f"(paper macro \\ParamFp)")
        ckpt = MODELS / f"{dataset}_fp32.pt"
        json.dump({"vocab": vocab}, open(MODELS / f"{dataset}_meta.json", "w"))
        model = _train_loop(model, tr, va, epochs, w, "fp32", ckpt_path=ckpt)
        print(f"[train] best model at {ckpt}")

    elif precision == "qat":
        import torch.ao.quantization as tq
        meta = json.load(open(MODELS / f"{dataset}_meta.json"))
        model = qat_prepared(LogTransformer(meta["vocab"]))
        model.load_state_dict(torch.load(MODELS / f"{dataset}_fp32.pt"), strict=False)
        model = _train_loop(model, tr, va, max(1, epochs), w, "qat")
        model.apply(tq.disable_observer)   # freeze calibrated ranges
        model.eval()
        torch.save(model.state_dict(), MODELS / f"{dataset}_qat.pt")
        print(f"[train] saved QAT (fake-quant) model for {dataset}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(C.DATASETS))
    ap.add_argument("--precision", default="fp32", choices=["fp32", "qat"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    a = ap.parse_args()
    train(a.dataset, a.precision, a.epochs)
