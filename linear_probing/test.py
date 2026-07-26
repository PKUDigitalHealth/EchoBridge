"""EchoNext 线性探针测试。

python linear_probing/test.py --gpu 0

# 默认读 outputs/EchoNext/align/best_model.pth 与 outputs/EchoNext/linear_probing/best_linear_head.pth
# 默认写 outputs/EchoNext/linear_probing/linear_probing_eval.txt
"""

import argparse
import os
import random
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.dataset import EchoTextDataset
from engine.model import EchoBridgeModel


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate linear probing head on frozen EchoBridge ECG encoder (EchoNext)")
    p.add_argument("--data_path", type=str, default="")
    p.add_argument("--labels_csv", type=str, default="")
    p.add_argument("--labels_json", type=str, default=os.path.join(_ROOT, "data", "echonext_labels.json"))
    p.add_argument(
        "--align_checkpoint",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "align", "best_model.pth"),
    )
    p.add_argument(
        "--head_checkpoint",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "linear_probing", "best_linear_head.pth"),
    )
    p.add_argument("--text_model", type=str, default="ncbi/MedCPT-Article-Encoder")
    p.add_argument("--proj_hidden", type=int, default=256)
    p.add_argument("--proj_out", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min_pos", type=int, default=20)
    p.add_argument(
        "--bootstrap_iterations",
        type=int,
        default=1000,
        help="Bootstrap 重采样次数；设为 0 可关闭 95%% CI",
    )
    p.add_argument(
        "--output_file",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "linear_probing", "linear_probing_eval.txt"),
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


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray):
    auroc = safe_auroc(y_true, y_score)
    auprc = safe_auprc(y_true, y_score)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    denom = recall + precision
    f1 = np.divide(2 * recall * precision, denom, out=np.zeros_like(denom), where=(denom != 0))
    if thresholds.size == 0:
        f1m = float(np.nanmax(f1)) * 100.0 if f1.size else 0.0
    else:
        j = int(np.argmax(f1[:-1]))
        f1m = float(f1[j]) * 100.0
    return auroc, auprc, f1m


def bootstrap_macro_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_indices: list[int],
    iterations: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    n_samples = y_true.shape[0]
    values = np.full((iterations, 3), np.nan, dtype=np.float64)
    for b in tqdm(range(iterations), desc="bootstrap 95% CI"):
        sample_idx = rng.integers(0, n_samples, size=n_samples)
        class_metrics = []
        for i in class_indices:
            gt = y_true[sample_idx, i]
            if np.unique(gt).size < 2:
                continue
            class_metrics.append(compute_metrics(gt, y_score[sample_idx, i]))
        if class_metrics:
            values[b] = np.nanmean(np.asarray(class_metrics, dtype=np.float64), axis=0)
    return np.nanpercentile(values, [2.5, 97.5], axis=0)


def load_split(ds: EchoTextDataset, class_names: list[str], split_name: str):
    class_index = [ds.prototype_cols.index(c) for c in class_names]
    xs, ys = [], []
    for i in tqdm(range(len(ds)), desc=f"load {split_name}"):
        sample = ds[i]
        xs.append(sample["ecg"])
        ys.append(sample["prototype_label"][class_index].numpy().astype(np.float32))
    if not xs:
        raise RuntimeError(f"No samples loaded for split={split_name}")
    return torch.stack(xs, dim=0), np.stack(ys, axis=0)


def _infer_num_prototypes(state: dict) -> Optional[int]:
    t = state.get("prototypes")
    if isinstance(t, torch.Tensor) and t.ndim >= 1:
        return int(t.shape[0])
    return None


@torch.no_grad()
def encode_ecg_proj(model: EchoBridgeModel, ecg: torch.Tensor) -> torch.Tensor:
    h_e = model.ecg_encoder(ecg)
    return F.normalize(model.g_e_shared(h_e), dim=-1)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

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
    test_ds = EchoTextDataset(
        data_path=args.data_path,
        mode="test",
        csv_path=args.labels_csv,
        labels_schema_path=args.labels_json,
    )
    class_names = [c for c in train_ds.prototype_cols if c.strip().lower() not in {"normal", "正常"}]

    ckpt = torch.load(args.head_checkpoint, map_location="cpu")
    saved_classes = ckpt.get("class_names")
    if saved_classes is not None and saved_classes != class_names:
        raise RuntimeError("Class names mismatch between labels schema and head checkpoint")
    head_sd = ckpt["head_state_dict"]
    w, b = head_sd["weight"], head_sd["bias"]

    x_test, y_test = load_split(test_ds, class_names, "test")
    loader = DataLoader(
        TensorDataset(x_test),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    align_state = torch.load(args.align_checkpoint, map_location="cpu")
    if isinstance(align_state, dict) and "model_state_dict" in align_state:
        align_state = align_state["model_state_dict"]
    num_prototypes = _infer_num_prototypes(align_state) or len(train_ds.prototype_cols)

    model = EchoBridgeModel(
        text_model_name=args.text_model,
        proj_hidden=args.proj_hidden,
        proj_out=args.proj_out,
        num_prototypes=num_prototypes,
    )
    model.load_state_dict(align_state, strict=False)
    model = model.to(device)
    model.eval()

    if w.shape[1] != args.proj_out:
        raise RuntimeError(
            f"Head input dim mismatch: checkpoint={w.shape[1]}, expected={args.proj_out}"
        )
    head = nn.Linear(args.proj_out, len(class_names))
    with torch.no_grad():
        head.weight.copy_(w)
        head.bias.copy_(b)
    head = head.to(device)
    head.eval()

    preds = []
    with torch.no_grad():
        for (xb,) in tqdm(loader, desc="test inference"):
            xb = xb.to(device, non_blocking=True)
            feat = encode_ecg_proj(model, xb)
            prob = torch.sigmoid(head(feat))
            preds.append(prob.cpu().numpy())
    pr = np.concatenate(preds, axis=0)

    lines = [
        f"data_path: {args.data_path}",
        f"labels_csv: {args.labels_csv}",
        f"labels_json: {args.labels_json}",
        f"align_checkpoint: {args.align_checkpoint}",
        f"head_checkpoint: {args.head_checkpoint}",
        f"num_prototypes: {num_prototypes}",
        f"n_samples: {len(y_test)}",
        f"n_classes: {len(class_names)}",
        f"min_pos_threshold: {args.min_pos}",
        f"bootstrap_iterations: {args.bootstrap_iterations}",
        "",
    ]

    aurocs, auprcs, f1s = [], [], []
    included_class_indices = []
    n_included = 0
    for i, cname in enumerate(class_names):
        gt = y_test[:, i]
        score = pr[:, i]
        n_pos = int(np.sum(gt >= 0.5))
        n_neg = int(gt.shape[0] - n_pos)
        if n_pos < args.min_pos:
            lines.append(f"{cname}: 阳性={n_pos} 阴性={n_neg} | SKIP (n_pos < {args.min_pos})")
            continue

        n_included += 1
        included_class_indices.append(i)
        auroc, auprc, f1m = compute_metrics(gt, score)
        aurocs.append(auroc)
        auprcs.append(auprc)
        f1s.append(f1m)
        lines.append(
            f"{cname}: 阳性={n_pos} 阴性={n_neg} | "
            f"AUROC={auroc:.2f} AUPRC={auprc:.2f} F1@thresh={f1m:.2f}"
        )

    def nanmean(x):
        return float(np.nanmean(np.asarray(x, dtype=np.float64))) if x else float("nan")

    lines.extend(["---", f"included_classes (n_pos >= {args.min_pos}): {n_included}/{len(class_names)}"])
    mean_metrics = [nanmean(aurocs), nanmean(auprcs), nanmean(f1s)]
    metric_names = ["AUROC", "AUPRC", "F1"]
    if args.bootstrap_iterations > 0 and included_class_indices:
        ci = bootstrap_macro_ci(
            y_test,
            pr,
            included_class_indices,
            args.bootstrap_iterations,
            args.seed,
        )
        for name, mean, bounds in zip(metric_names, mean_metrics, ci.T):
            lines.append(f"mean {name}: {mean:.2f} (95% CI: {bounds[0]:.2f}-{bounds[1]:.2f})")
    else:
        for name, mean in zip(metric_names, mean_metrics):
            lines.append(f"mean {name}: {mean:.2f}")

    for line in lines:
        print(line)
    with open(args.output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[saved] {args.output_file}")


if __name__ == "__main__":
    main()
