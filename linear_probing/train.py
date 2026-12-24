"""EchoNext 线性探针训练：冻结对齐模型 ECG 编码器，仅训练多标签线性头。

EchoNext:
python linear_probing/train.py --gpu 0

子集:
python linear_probing/train.py --gpu 0 --subset_ratio 0.1

# 默认输出: outputs/EchoNext/linear_probing/best_linear_head.pth
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.dataset import EchoTextDataset
from engine.model import EchoBridgeModel


def parse_args():
    p = argparse.ArgumentParser(description="Linear probing on frozen EchoBridge ECG encoder (EchoNext)")
    p.add_argument("--data_path", type=str, default="")
    p.add_argument("--labels_csv", type=str, default="")
    p.add_argument("--labels_json", type=str, default=os.path.join(_ROOT, "data", "echonext_labels.json"))
    p.add_argument(
        "--align_checkpoint",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "align", "best_model.pth"),
    )
    p.add_argument("--text_model", type=str, default="ncbi/MedCPT-Article-Encoder")
    p.add_argument("--proj_hidden", type=int, default=256)
    p.add_argument("--proj_out", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--max_epochs", type=int, default=30)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--subset_ratio",
        type=float,
        default=1.0,
        help="Use a fixed subset of train split. 1.0 means full train set; e.g. 0.01 or 0.1",
    )
    p.add_argument(
        "--subset_seed",
        type=int,
        default=0,
        help="Seed for choosing the fixed subset indices (does NOT affect model init seed)",
    )
    p.add_argument("--min_pos", type=int, default=20)
    p.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "linear_probing"),
    )
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_auroc(y_true, y_score):
    try:
        if np.unique(y_true).size < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_score)) * 100.0
    except ValueError:
        return float("nan")


def safe_auprc(y_true, y_score):
    try:
        if np.unique(y_true).size < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_score)) * 100.0
    except ValueError:
        return float("nan")


def load_split(ds: EchoTextDataset, class_names: list[str], split_name: str):
    class_index = [ds.prototype_cols.index(c) for c in class_names]
    xs, ys = [], []
    for i in tqdm(range(len(ds)), desc=f"load {split_name}"):
        sample = ds[i]
        xs.append(sample["ecg"])
        ys.append(sample["prototype_label"][class_index].numpy().astype(np.float32))
    if not xs:
        raise RuntimeError(f"No samples loaded for split={split_name}")
    return torch.stack(xs, dim=0), torch.from_numpy(np.stack(ys, axis=0)).float()


def maybe_subset_tensors(x: torch.Tensor, y: torch.Tensor, ratio: float, seed: int):
    if ratio is None or float(ratio) >= 1.0:
        return x, y, None
    if ratio <= 0:
        raise ValueError(f"subset_ratio must be in (0, 1], got {ratio}")

    n = int(x.shape[0])
    if n != int(y.shape[0]):
        raise ValueError(f"x/y length mismatch: {n} vs {int(y.shape[0])}")

    k = int(n * float(ratio))
    k = max(1, min(n, k))
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(n)[:k]
    idx = np.sort(idx)
    idx_t = torch.from_numpy(idx.astype(np.int64))
    return x.index_select(0, idx_t), y.index_select(0, idx_t), idx


@torch.no_grad()
def encode_ecg_proj(model: EchoBridgeModel, ecg: torch.Tensor) -> torch.Tensor:
    h_e = model.ecg_encoder(ecg)
    return F.normalize(model.g_e_shared(h_e), dim=-1)


def infer_num_prototypes(state: dict, fallback: int) -> int:
    prototypes = state.get("prototypes")
    if isinstance(prototypes, torch.Tensor) and prototypes.ndim >= 1:
        return int(prototypes.shape[0])
    return int(fallback)


def find_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """在验证集上搜索最大化 F1 的二值化阈值，返回 (max_f1_percent, best_threshold)。"""
    valid = ~np.isnan(y_true) & ~np.isnan(y_score)
    y_t = (y_true[valid] >= 0.5).astype(np.int32)
    y_s = y_score[valid]
    if y_t.size == 0 or np.unique(y_t).size < 2:
        return float("nan"), 0.5
    precision, recall, thresholds = precision_recall_curve(y_t, y_s)
    denom = recall + precision
    f1 = np.divide(2 * recall * precision, denom, out=np.zeros_like(denom), where=(denom != 0))
    if thresholds.size == 0:
        best_thr = 0.5
        best_f1 = float(f1_score(y_t, (y_s >= best_thr).astype(np.int32), zero_division=0)) * 100.0
        return best_f1, best_thr
    j = int(np.argmax(f1[:-1]))
    best_thr = float(thresholds[j])
    best_f1 = float(f1_score(y_t, (y_s >= best_thr).astype(np.int32), zero_division=0)) * 100.0
    return best_f1, best_thr


def eval_model(model, head, loader, device, min_pos, class_names: list[str]):
    model.eval()
    head.eval()
    all_gt, all_pr = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            feat = encode_ecg_proj(model, xb)
            logit = head(feat)
            prob = torch.sigmoid(logit)
            all_gt.append(yb.cpu().numpy())
            all_pr.append(prob.cpu().numpy())

    gt = np.concatenate(all_gt, axis=0)
    pr = np.concatenate(all_pr, axis=0)
    aurocs, auprcs, f1s = [], [], []
    val_thresholds: dict[str, float] = {}
    for i, cname in enumerate(class_names):
        y_true = gt[:, i]
        y_score = pr[:, i]
        valid = ~np.isnan(y_true) & ~np.isnan(y_score)
        y_true = y_true[valid]
        y_score = y_score[valid]
        n_pos = int((y_true >= 0.5).sum())
        if n_pos < min_pos:
            val_thresholds[cname] = 0.5
            continue
        aurocs.append(safe_auroc(y_true, y_score))
        auprcs.append(safe_auprc(y_true, y_score))
        f1m, best_thr = find_optimal_threshold(y_true, y_score)
        val_thresholds[cname] = best_thr
        f1s.append(f1m)

    def nanmean(x):
        return float(np.nanmean(np.asarray(x, dtype=np.float64))) if x else float("nan")

    return {
        "auroc": nanmean(aurocs),
        "auprc": nanmean(auprcs),
        "f1": nanmean(f1s),
    }, val_thresholds


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = EchoTextDataset(
        data_path=args.data_path,
        mode="train",
        csv_path=args.labels_csv,
        labels_schema_path=args.labels_json,
    )
    val_ds = EchoTextDataset(
        data_path=args.data_path,
        mode="val",
        csv_path=args.labels_csv,
        labels_schema_path=args.labels_json,
    )
    class_names = [c for c in train_ds.prototype_cols if c.strip().lower() not in {"normal", "正常"}]

    x_train, y_train = load_split(train_ds, class_names, "train")
    x_val, y_val = load_split(val_ds, class_names, "val")

    full_n_train = int(x_train.shape[0])
    x_train, y_train, subset_idx = maybe_subset_tensors(
        x_train, y_train, ratio=args.subset_ratio, seed=args.subset_seed
    )
    if subset_idx is not None:
        print(
            f"[train subset] ratio={args.subset_ratio} seed={args.subset_seed} "
            f"n_train={len(subset_idx)} (from full={full_n_train})"
        )

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    state = torch.load(args.align_checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    num_prototypes = infer_num_prototypes(state, len(train_ds.prototype_cols))
    print(f"[EchoBridge] num_prototypes={num_prototypes} (inferred from checkpoint)")

    model = EchoBridgeModel(
        text_model_name=args.text_model,
        proj_hidden=args.proj_hidden,
        proj_out=args.proj_out,
        num_prototypes=num_prototypes,
    )
    incompatible = model.load_state_dict(state, strict=False)
    missing_ecg = [
        k for k in incompatible.missing_keys if k.startswith(("ecg_encoder.", "g_e_shared."))
    ]
    if missing_ecg:
        raise RuntimeError(
            f"Align checkpoint missing critical ECG weights ({len(missing_ecg)} keys), e.g.: {missing_ecg[:3]}"
        )
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    head = nn.Linear(args.proj_out, len(class_names)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_auroc = -1.0
    for epoch in range(1, args.max_epochs + 1):
        head.train()
        losses = []
        for xb, yb in tqdm(train_loader, desc=f"train {epoch}/{args.max_epochs}"):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.no_grad():
                feat = encode_ecg_proj(model, xb)
            logit = head(feat)
            loss = criterion(logit, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        metrics, val_thresholds = eval_model(model, head, val_loader, device, args.min_pos, class_names)
        print(
            f"epoch={epoch} loss={np.mean(losses):.4f} "
            f"AUROC={metrics['auroc']:.2f} AUPRC={metrics['auprc']:.2f} "
            f"F1={metrics['f1']:.2f}"
        )
        if not np.isnan(metrics["auroc"]) and metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            torch.save(
                {
                    "head_state_dict": head.state_dict(),
                    "class_names": class_names,
                    "val_thresholds": val_thresholds,
                    "args": vars(args),
                    "best_val_metrics": metrics,
                },
                os.path.join(args.output_dir, "best_linear_head.pth"),
            )


if __name__ == "__main__":
    main()
