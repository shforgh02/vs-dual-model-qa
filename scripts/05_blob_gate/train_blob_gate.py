"""Train the blob gate (5 folds, folds = nnU-Net folds of the source scan).

Hyper-parameters (as used for the released weights): 35 epochs, batch 16, AdamW (lr 1e-3,
weight decay 1e-4), cosine annealing, BCE-with-logits, mixed precision on CUDA, seed 42.
Augmentation: left-right flip of the crop (axis x) with norm_x -> 1 - norm_x; MRI contrast
(x0.9-1.1) and brightness (+-0.05) jitter. The checkpoint with the lowest validation-fold loss
is kept for each fold.

Writes blob_gate_fold_{k}.pth and model1_oof_predictions.csv.

Usage: python train_blob_gate.py --meta training_meta.csv --crops-dir blob_crops --out-dir models/blob_gate
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg.blob_gate import AnatomicalBlobGate  # noqa: E402

EPOCHS, BATCH, LR, WD, SEED = 35, 16, 1e-3, 1e-4, 42


class CandidateDataset(Dataset):
    def __init__(self, df, tensors, train: bool):
        self.df, self.t, self.train = df.reset_index(drop=True), tensors, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self.t[r["crop_path"]].astype(np.float32).copy()
        nx, ny, nz = float(r["norm_x"]), float(r["norm_y"]), float(r["norm_z"])
        if self.train:
            if random.random() > 0.5:
                x = np.flip(x, axis=1).copy()
                nx = 1.0 - nx
            if random.random() > 0.5:
                c, b = random.uniform(0.9, 1.1), random.uniform(-0.05, 0.05)
                x[0] = np.clip((x[0] - 0.5) * c + 0.5 + b, 0.0, 1.0)
        f = np.array([nx, ny, nz, r["log_vol"] / 10.0, r["mean_prob"]], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(f), torch.tensor(float(r["is_true_tumor"]))


def main(argv=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--crops-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)  # noqa: E702
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.meta)
    files = {p.name: p for p in Path(args.crops_dir).rglob("*.npz")}
    tensors = {}
    for cp in df["crop_path"].unique():
        name = cp.replace("\\", "/").split("/")[-1]
        if name in files:
            tensors[cp] = np.load(files[name])["tensor"][:3].astype(np.float16)
    df = df[df["crop_path"].isin(tensors)].reset_index(drop=True)
    loss_fn = nn.BCEWithLogitsLoss()
    oof = []
    for k in range(5):
        tr, va = df[df["fold"] != k], df[df["fold"] == k].copy()
        dl_tr = DataLoader(CandidateDataset(tr, tensors, True), batch_size=BATCH, shuffle=True, num_workers=2)
        dl_va = DataLoader(CandidateDataset(va, tensors, False), batch_size=BATCH, shuffle=False, num_workers=2)
        model = AnatomicalBlobGate().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        best, ckpt = float("inf"), out / f"blob_gate_fold_{k}.pth"
        for ep in range(1, EPOCHS + 1):
            model.train()
            for x, f, y in dl_tr:
                x, f, y = x.to(dev), f.to(dev), y.to(dev)
                opt.zero_grad()
                with torch.amp.autocast(dev.type, enabled=amp):
                    loss = loss_fn(model(x, f), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()
            model.eval()
            vl = 0.0
            with torch.no_grad():
                for x, f, y in dl_va:
                    with torch.amp.autocast(dev.type, enabled=amp):
                        vl += loss_fn(model(x.to(dev), f.to(dev)), y.to(dev)).item()
            vl /= len(dl_va)
            if vl < best:
                best = vl
                torch.save(model.state_dict(), ckpt)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()
        probs = []
        with torch.no_grad():
            for x, f, _ in dl_va:
                with torch.amp.autocast(dev.type, enabled=amp):
                    probs += torch.sigmoid(model(x.to(dev), f.to(dev))).float().cpu().tolist()
        va["model1_p_tumor"] = probs
        oof.append(va)
        print(f"fold {k}: best val loss {best:.4f}")
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(out / "model1_oof_predictions.csv", index=False)
    print(f"OOF AUROC {roc_auc_score(oof.is_true_tumor, oof.model1_p_tumor):.4f}  "
          f"AP {average_precision_score(oof.is_true_tumor, oof.model1_p_tumor):.4f}")


if __name__ == "__main__":
    main()
