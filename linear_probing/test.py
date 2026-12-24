"""EchoNext 线性探针测试（固定验证集阈值评测，避免测试集阈值泄漏）。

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
    p = argparse.ArgumentParser(description="Evaluate linear probing head on frozen EchoBridge ECG encoder (EchoNext)")
    p.add_argument("--data_path", type=str, default="")
    p.add_argument("--labels_csv", type=str, default="")
    p.add_argument("--labels_json", type=str, default=os.path.join(_ROOT, "data", "echonext_labels.json"))
    p.add_argument(
        "--val_data_path",
        type=str,
        default="",
        help="Optional validation data root used ONLY if head_checkpoint lacks saved val_thresholds",
    )
    p.add_argument(
        "--val_labels_csv",
        type=str,
        default="",
        help="Optional validation label CSV (defaults to --labels_csv)",
    )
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
        default=0,
        help="Bootstrap 重采样次数；默认 0（不计算 CI），设为正整数（如 1000）可输出 95%% CI",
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


def find_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """在验证集上搜索最大化 F1 的固定阈值。"""
    valid = ~np.isnan(y_true) & ~np.isnan(y_score)
    y_t = (y_true[valid] >= 0.5).astype(np.int32)
    y_s = y_score[valid]
    if y_t.size == 0 or np.unique(y_t).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_t, y_s)
    denom = recall + precision
    f1 = np.divide(2 * recall * precision, denom, out=np.zeros_like(denom), where=(denom != 0))
    if thresholds.size == 0:
        return 0.5
    j = int(np.argmax(f1[:-1]))
    return float(thresholds[j])


def compute_metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float):
    """在固定验证集阈值下计算测试集 AUROC、AUPRC 与 F1（不在测试集上重搜阈值）。"""
    valid = ~np.isnan(y_true) & ~np.isnan(y_score)
    y_t = (y_true[valid] >= 0.5).astype(np.int32)
    y_s = y_score[valid]
    if y_t.size == 0 or np.unique(y_t).size < 2:
        return float("nan"), float("nan"), float("nan")
    auroc = safe_auroc(y_t, y_s)
    auprc = safe_auprc(y_t, y_s)
    y_pred = (y_s >= float(threshold)).astype(np.int32)
    f1m = float(f1_score(y_t, y_pred, zero_division=0)) * 100.0
    return auroc, auprc, f1m


def bootstrap_macro_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_indices: list[int],
    thresholds: list[float],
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
            sc = y_score[sample_idx, i]
            valid = ~np.isnan(gt) & ~np.isnan(sc)
            gt_v = (gt[valid] >= 0.5).astype(np.int32)
            if np.unique(gt_v).size < 2:
                continue
            class_metrics.append(compute_metrics_at_threshold(gt_v, sc[valid], thresholds[i]))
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


@torch.no_grad()
def predict_probs(model: EchoBridgeModel, head: nn.Module, x_tensor: torch.Tensor, batch_size: int, num_workers: int, device, desc: str) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(x_tensor),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    preds = []
    for (xb,) in tqdm(loader, desc=desc):
        xb = xb.to(device, non_blocking=True)
        feat = encode_ecg_proj(model, xb)
        prob = torch.sigmoid(head(feat))
        preds.append(prob.cpu().numpy())
    return np.concatenate(preds, axis=0)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = EchoTextDataset(
        data_path=args.data_path,
        mode="test",
        csv_path=args.labels_csv,
        labels_schema_path=args.labels_json,
    )
    target_classes = [c for c in test_ds.prototype_cols if c.strip().lower() not in {"normal", "正常"}]

    ckpt = torch.load(args.head_checkpoint, map_location="cpu")
    head_sd = ckpt["head_state_dict"]
    w, b = head_sd["weight"], head_sd["bias"]
    saved_classes = ckpt.get("class_names")

    if saved_classes is not None:
        saved_idx_map = {c: idx for idx, c in enumerate(saved_classes)}
        class_names = [c for c in target_classes if c in saved_idx_map]
        if not class_names:
            raise RuntimeError("No shared classes between target labels schema and head checkpoint.")
        head_row_indices = [saved_idx_map[c] for c in class_names]
        if class_names != saved_classes:
            print(
                f"[info] Evaluating shared subset ({len(class_names)}/{len(saved_classes)} classes) "
                f"between target schema and head checkpoint."
            )
    else:
        class_names = target_classes
        if w.shape[0] != len(class_names):
            raise RuntimeError(
                f"Head output dim mismatch: checkpoint={w.shape[0]}, expected={len(class_names)}"
            )
        head_row_indices = list(range(len(class_names)))

    x_test, y_test = load_split(test_ds, class_names, "test")

    align_state = torch.load(args.align_checkpoint, map_location="cpu")
    if isinstance(align_state, dict) and "model_state_dict" in align_state:
        align_state = align_state["model_state_dict"]
    num_prototypes = _infer_num_prototypes(align_state) or len(test_ds.prototype_cols)

    model = EchoBridgeModel(
        text_model_name=args.text_model,
        proj_hidden=args.proj_hidden,
        proj_out=args.proj_out,
        num_prototypes=num_prototypes,
    )
    incompatible = model.load_state_dict(align_state, strict=False)
    missing_ecg = [
        k for k in incompatible.missing_keys if k.startswith(("ecg_encoder.", "g_e_shared."))
    ]
    if missing_ecg:
        raise RuntimeError(
            f"Align checkpoint missing critical ECG weights ({len(missing_ecg)} keys), e.g.: {missing_ecg[:3]}"
        )
    model = model.to(device)
    model.eval()

    if w.shape[1] != args.proj_out:
        raise RuntimeError(
            f"Head input dim mismatch: checkpoint={w.shape[1]}, expected={args.proj_out}"
        )
    head = nn.Linear(args.proj_out, len(class_names))
    row_idx_t = torch.tensor(head_row_indices, dtype=torch.long)
    with torch.no_grad():
        head.weight.copy_(w.index_select(0, row_idx_t))
        head.bias.copy_(b.index_select(0, row_idx_t))
    head = head.to(device)
    head.eval()

    # 优先使用训练阶段保存在 checkpoint 中的验证集阈值；若为旧版 checkpoint，则在验证集上计算固定阈值。
    saved_val_thresholds = ckpt.get("val_thresholds")
    if isinstance(saved_val_thresholds, dict) and all(c in saved_val_thresholds for c in class_names):
        thresholds = [float(saved_val_thresholds[c]) for c in class_names]
        threshold_source = "head_checkpoint (saved val_thresholds)"
    else:
        val_data_path = args.val_data_path or args.data_path
        val_labels_csv = args.val_labels_csv or args.labels_csv
        print(
            "[info] head_checkpoint has no saved val_thresholds; "
            f"selecting class-specific F1 thresholds on val split ({val_data_path})."
        )
        val_ds = EchoTextDataset(
            data_path=val_data_path,
            mode="val",
            csv_path=val_labels_csv,
            labels_schema_path=args.labels_json,
        )
        x_val, y_val = load_split(val_ds, class_names, "val")
        pr_val = predict_probs(
            model, head, x_val, args.batch_size, args.num_workers, device, desc="val threshold calibration"
        )
        thresholds = [find_optimal_threshold(y_val[:, i], pr_val[:, i]) for i in range(len(class_names))]
        threshold_source = f"val split ({val_data_path})"

    pr = predict_probs(
        model, head, x_test, args.batch_size, args.num_workers, device, desc="test inference"
    )

    lines = [
        f"data_path: {args.data_path}",
        f"labels_csv: {args.labels_csv}",
        f"labels_json: {args.labels_json}",
        f"align_checkpoint: {args.align_checkpoint}",
        f"head_checkpoint: {args.head_checkpoint}",
        f"threshold_source: {threshold_source}",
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
        valid = ~np.isnan(gt) & ~np.isnan(score)
        gt_v = gt[valid]
        score_v = score[valid]
        n_pos = int(np.sum(gt_v >= 0.5))
        n_neg = int(gt_v.shape[0] - n_pos)
        if n_pos < args.min_pos:
            lines.append(f"{cname}: 阳性={n_pos} 阴性={n_neg} | SKIP (n_pos < {args.min_pos})")
            continue

        n_included += 1
        included_class_indices.append(i)
        thr = thresholds[i]
        auroc, auprc, f1m = compute_metrics_at_threshold(gt_v, score_v, thr)
        aurocs.append(auroc)
        auprcs.append(auprc)
        f1s.append(f1m)
        lines.append(
            f"{cname}: 阳性={n_pos} 阴性={n_neg} | "
            f"AUROC={auroc:.2f} AUPRC={auprc:.2f} F1@val_thr({thr:.4f})={f1m:.2f}"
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
            thresholds,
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
