"""EchoNext ECG 提示词无分类器评测（验证集定阈值 + 固定阈值测试集评测）。

python zeroshot/zeroshot.py \
  --val_npz_path <VAL_NPZ> \
  --npz_path <TEST_NPZ> \
  --labels_csv <ECHO_NEXT_LABEL_CSV> \
  --checkpoint outputs/EchoNext/align/best_model.pth \
  --gpu 0

# 也支持 --data_path <DATA_ROOT> 自动读取 val/test（兼容单 NPZ、分片 manifest、LMDB）
# 默认报告: outputs/EchoNext/zeroshot/zeroshot_eval.txt
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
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
    p = argparse.ArgumentParser(description="EchoNext ECG prompt-based classifier-free evaluation (fixed val thresholds)")
    p.add_argument(
        "--data_path",
        type=str,
        default="",
        help="Optional data root supporting train/val/test NPZ, sharded manifest, or LMDB (alternative to --val_npz_path/--npz_path)",
    )
    p.add_argument(
        "--val_npz_path",
        type=str,
        default="",
        help="Path to validation npz for selecting class-specific F1 thresholds (auto-infers sibling val.npz if omitted)",
    )
    p.add_argument(
        "--npz_path",
        type=str,
        default="",
        help="Path to test npz",
    )
    p.add_argument(
        "--labels_csv",
        type=str,
        default="",
    )
    p.add_argument(
        "--val_labels_csv",
        type=str,
        default="",
        help="Optional validation label CSV (defaults to --labels_csv)",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "align", "best_model.pth"),
    )
    p.add_argument("--labels_json", type=str, default=os.path.join(_ROOT, "data", "echonext_labels.json"))
    p.add_argument(
        "--prompt_json",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"),
    )
    p.add_argument(
        "--thresholds_json",
        type=str,
        default="",
        help="Optional JSON path to load precomputed validation thresholds (or save them when --val_npz_path/--data_path is used)",
    )
    p.add_argument("--text_model", type=str, default="ncbi/MedCPT-Article-Encoder")
    p.add_argument("--proj_hidden", type=int, default=256)
    p.add_argument("--proj_out", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--min_pos",
        type=int,
        default=20,
        help="每类最小阳性样本阈值，低于该值该类不参与均值统计",
    )
    p.add_argument(
        "--out_report",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "zeroshot", "zeroshot_eval.txt"),
    )
    p.add_argument(
        "--bootstrap_iterations",
        type=int,
        default=0,
        help="Bootstrap 重采样次数；默认 0（不计算 CI），设为正整数（如 1000）可输出 95%% CI",
    )
    return p.parse_args()


def _filename_to_str(fn):
    if isinstance(fn, bytes):
        return fn.decode("utf-8", errors="replace")
    return str(fn)


def ecg_id_from_filename(fn):
    s = os.path.basename(_filename_to_str(fn).strip())
    if s.endswith("ECG.npy"):
        return s[: -len("ECG.npy")]
    if s.endswith(".npy"):
        return s[: -len(".npy")]
    return s


def preprocess_ecg(raw: np.ndarray) -> torch.Tensor:
    ecg = np.asarray(raw, dtype=np.float32)
    if ecg.ndim != 2:
        raise ValueError(f"Expected 2D ECG, got shape={ecg.shape}")

    # 同时兼容 (5000, 12) 和 (12, 5000)，统一为 (12, 5000)。
    if ecg.shape[0] != 12 and ecg.shape[1] == 12:
        ecg = ecg.T
    elif ecg.shape[0] != 12 and ecg.shape[1] != 12:
        raise ValueError(f"Invalid ECG shape={ecg.shape}, expected one dimension to be 12 leads")

    if ecg.shape[1] > 5000:
        ecg = ecg[:, :5000]
    elif ecg.shape[1] < 5000:
        pad_width = 5000 - ecg.shape[1]
        ecg = np.pad(ecg, ((0, 0), (0, pad_width)), mode="constant")
    ecg_min = np.min(ecg)
    ecg_max = np.max(ecg)
    if ecg_max > ecg_min:
        ecg = (ecg - ecg_min) / (ecg_max - ecg_min + 1e-8)
    else:
        ecg = np.zeros_like(ecg)
    t = torch.from_numpy(ecg).float()
    t[[4, 5]] = t[[5, 4]]
    return t


def load_npz_split(npz_path: str, df: pd.DataFrame, class_names: list[str], desc: str):
    data = np.load(npz_path, allow_pickle=True)
    filenames = data["filename"]
    ecg_arr = data["ecg"]

    xs, ys = [], []
    n_no_csv = 0
    for i in tqdm(range(len(filenames)), desc=desc):
        eid = ecg_id_from_filename(filenames[i])
        if eid not in df.index:
            n_no_csv += 1
            continue
        row = df.loc[eid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        lab = np.array([float(row[c]) for c in class_names], dtype=np.float32)
        xs.append(preprocess_ecg(ecg_arr[i]))
        ys.append(lab)

    if n_no_csv:
        print(f"[warn] {n_no_csv} npz rows missing from CSV index ({npz_path})")
    if not xs:
        raise RuntimeError(f"No samples aligned between {npz_path} and CSV.")

    return torch.stack(xs, dim=0), np.stack(ys, axis=0)


def load_dataset_split(data_path: str, mode: str, labels_csv: str, labels_json: str, class_names: list[str]):
    ds = EchoTextDataset(
        data_path=data_path,
        mode=mode,
        csv_path=labels_csv,
        labels_schema_path=labels_json,
    )
    class_index = [ds.prototype_cols.index(c) for c in class_names]
    xs, ys = [], []
    for i in tqdm(range(len(ds)), desc=f"load {mode}"):
        sample = ds[i]
        xs.append(sample["ecg"])
        ys.append(sample["prototype_label"][class_index].numpy().astype(np.float32))
    if not xs:
        raise RuntimeError(f"No samples loaded for split={mode} from {data_path}")
    return torch.stack(xs, dim=0), np.stack(ys, axis=0)


@torch.no_grad()
def encode_ecg_proj(model: EchoBridgeModel, ecg: torch.Tensor) -> torch.Tensor:
    h_e = model.ecg_encoder(ecg)
    return F.normalize(model.g_e_shared(h_e), dim=-1)


@torch.no_grad()
def build_class_weight_matrix(model: EchoBridgeModel, class_names, prompts: dict, device) -> torch.Tensor:
    """用文本编码器和 token gate 将各类别 prompt 编码为单位球面上的文本原型向量（直接计算余弦相似度）。"""
    vecs = []
    for name in tqdm(class_names, desc="text prototypes"):
        text = prompts[name].lower()
        tok = model._tokenize([text])
        input_ids = tok.input_ids.to(device)
        attention_mask = tok.attention_mask.to(device)

        text_outputs = model.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        u_i = text_outputs.last_hidden_state
        gate_logits = model.token_gate(u_i).squeeze(-1)
        gate_logits = gate_logits.masked_fill(~attention_mask.bool(), -1e4)
        alpha = torch.softmax(gate_logits, dim=-1)
        h_t_shared_base = torch.sum(alpha.unsqueeze(-1) * u_i, dim=1)

        z_t_s = model.g_t_shared(h_t_shared_base)
        z_t_s_norm = F.normalize(z_t_s, dim=-1)
        vecs.append(z_t_s_norm.squeeze(0))
    return torch.stack(vecs, dim=1)


@torch.no_grad()
def score_ecgs(model: EchoBridgeModel, x_tensor: torch.Tensor, class_w: torch.Tensor, batch_size: int, num_workers: int, device, desc: str) -> np.ndarray:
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
        z = encode_ecg_proj(model, xb)
        scores = torch.matmul(z, class_w)
        preds.append(scores.cpu().numpy())
    return np.concatenate(preds, axis=0)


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
        return 0.0
    precision, recall, thresholds = precision_recall_curve(y_t, y_s)
    denom = recall + precision
    f1 = np.divide(2 * recall * precision, denom, out=np.zeros_like(denom), where=(denom != 0))
    if thresholds.size == 0:
        return 0.0
    j = int(np.argmax(f1[:-1]))
    return float(thresholds[j])


def compute_class_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float):
    """在固定验证集阈值下计算测试集 AUROC、AUPRC 与 F1（不在测试集上重搜阈值）。"""
    valid = ~np.isnan(y_true) & ~np.isnan(y_score)
    y_t = (y_true[valid] >= 0.5).astype(np.int32)
    y_s = y_score[valid]
    if y_t.size == 0 or np.unique(y_t).size < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "f1": float("nan")}
    auroc = safe_auroc(y_t, y_s)
    auprc = safe_auprc(y_t, y_s)
    y_pred = (y_s >= float(threshold)).astype(np.int32)
    f1m = float(f1_score(y_t, y_pred, zero_division=0)) * 100.0
    return {"auroc": auroc, "auprc": auprc, "f1": f1m}


def bootstrap_macro_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    include_indices: list[int],
    thresholds: list[float],
    iterations: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    n_samples = y_true.shape[0]
    values = np.full((iterations, 3), np.nan, dtype=np.float64)
    metric_names = ("auroc", "auprc", "f1")

    for b in tqdm(range(iterations), desc="bootstrap 95% CI"):
        sample_idx = rng.integers(0, n_samples, size=n_samples)
        class_metrics = []
        for i in include_indices:
            gt = y_true[sample_idx, i]
            sc = y_score[sample_idx, i]
            valid = ~np.isnan(gt) & ~np.isnan(sc)
            gt_v = (gt[valid] >= 0.5).astype(np.int32)
            if np.unique(gt_v).size < 2:
                continue
            metrics = compute_class_metrics(gt_v, sc[valid], thresholds[i])
            class_metrics.append([metrics[name] for name in metric_names])
        if class_metrics:
            values[b] = np.nanmean(np.asarray(class_metrics, dtype=np.float64), axis=0)

    return np.nanpercentile(values, [2.5, 97.5], axis=0)


def main():
    args = parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 取 schema、CSV、prompt 三者的类别交集。
    with open(args.prompt_json, "r", encoding="utf-8") as f:
        prompts = json.load(f)
    with open(args.labels_json, "r", encoding="utf-8") as f:
        schema = json.load(f)
    prototype_cols = list(schema["prototype_cols"])

    df = pd.read_csv(args.labels_csv)
    df["ECG_Id"] = df["ECG_Id"].astype(str)
    csv_cols = set(df.columns)
    class_names = []
    for c in prototype_cols:
        if c not in csv_cols:
            print(f"[warn] prototype column missing in CSV (skip): {c}")
            continue
        if c not in prompts:
            print(f"[warn] prototype column has no prompt (skip): {c}")
            continue
        class_names.append(c)
    if not class_names:
        raise RuntimeError("No eval classes after schema x CSV x prompts intersection.")

    df = df.set_index("ECG_Id", drop=False)

    # 加载测试集
    if args.data_path:
        x_test, y_test = load_dataset_split(
            args.data_path, "test", args.labels_csv, args.labels_json, class_names
        )
        test_source = f"{args.data_path} (test)"
    elif args.npz_path:
        x_test, y_test = load_npz_split(args.npz_path, df, class_names, desc="align+preprocess test")
        test_source = args.npz_path
    else:
        raise ValueError("Please specify either --npz_path or --data_path.")

    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if "prototypes" not in state:
        raise RuntimeError("Invalid EchoBridgeModel checkpoint: missing key 'prototypes'.")
    num_prototypes = int(state["prototypes"].shape[0])

    model = EchoBridgeModel(
        text_model_name=args.text_model,
        proj_hidden=args.proj_hidden,
        proj_out=args.proj_out,
        num_prototypes=num_prototypes,
    )
    incompatible = model.load_state_dict(state, strict=False)
    critical_prefixes = ("ecg_encoder.", "g_e_shared.", "text_encoder.", "token_gate.", "g_t_shared.")
    missing_critical = [k for k in incompatible.missing_keys if k.startswith(critical_prefixes)]
    if missing_critical:
        raise RuntimeError(
            f"Checkpoint missing critical weights ({len(missing_critical)} keys), e.g.: {missing_critical[:3]}"
        )
    model = model.to(device)
    model.eval()

    class_w = build_class_weight_matrix(model, class_names, prompts, device)

    # 在验证集上确定固定类别阈值，或从 --thresholds_json 读取已有验证集阈值（禁止在测试集上调阈值）。
    val_npz_path = args.val_npz_path
    if not args.data_path and not val_npz_path and args.npz_path:
        candidate_val = os.path.join(os.path.dirname(os.path.abspath(args.npz_path)), "val.npz")
        if os.path.exists(candidate_val) and os.path.abspath(candidate_val) != os.path.abspath(args.npz_path):
            val_npz_path = candidate_val

    if args.thresholds_json and os.path.exists(args.thresholds_json) and not args.val_npz_path and not args.data_path:
        with open(args.thresholds_json, "r", encoding="utf-8") as f:
            thr_map = json.load(f)
        missing_thr = [c for c in class_names if c not in thr_map]
        if missing_thr:
            raise KeyError(f"thresholds_json missing classes: {missing_thr}")
        thresholds = [float(thr_map[c]) for c in class_names]
        threshold_source = f"thresholds_json ({args.thresholds_json})"
    elif args.data_path:
        val_csv = args.val_labels_csv or args.labels_csv
        x_val, y_val = load_dataset_split(
            args.data_path, "val", val_csv, args.labels_json, class_names
        )
        pred_val = score_ecgs(
            model, x_val, class_w, args.batch_size, args.num_workers, device, desc="val ECG inference"
        )
        thresholds = [find_optimal_threshold(y_val[:, i], pred_val[:, i]) for i in range(len(class_names))]
        threshold_source = f"{args.data_path} (val)"
    elif val_npz_path:
        if args.val_labels_csv and args.val_labels_csv != args.labels_csv:
            val_df = pd.read_csv(args.val_labels_csv)
            val_df["ECG_Id"] = val_df["ECG_Id"].astype(str)
            val_df = val_df.set_index("ECG_Id", drop=False)
        else:
            val_df = df
        x_val, y_val = load_npz_split(val_npz_path, val_df, class_names, desc="align+preprocess val")
        pred_val = score_ecgs(
            model, x_val, class_w, args.batch_size, args.num_workers, device, desc="val ECG inference"
        )
        thresholds = [find_optimal_threshold(y_val[:, i], pred_val[:, i]) for i in range(len(class_names))]
        threshold_source = val_npz_path
    else:
        raise ValueError(
            "Validation split is required to select fixed class-specific F1 thresholds without test-set leakage. "
            "Provide --val_npz_path, --data_path, or an existing --thresholds_json."
        )

    if args.thresholds_json and (args.data_path or val_npz_path):
        os.makedirs(os.path.dirname(os.path.abspath(args.thresholds_json)), exist_ok=True)
        with open(args.thresholds_json, "w", encoding="utf-8") as f:
            json.dump({c: float(t) for c, t in zip(class_names, thresholds)}, f, indent=2)
        print(f"[saved] {args.thresholds_json}")

    # ECG 表征与单位化文本原型向量余弦相似度作为预测分数。
    pred = score_ecgs(
        model, x_test, class_w, args.batch_size, args.num_workers, device, desc="test ECG inference"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)

    def nanmean(a):
        return float(np.nanmean(np.asarray(a, dtype=np.float64)))

    report_lines = [
        f"test_source: {test_source}",
        f"threshold_source: {threshold_source}",
        f"labels_csv: {args.labels_csv}",
        f"labels_json: {args.labels_json}",
        f"checkpoint: {args.checkpoint}",
        f"prompt_json: {args.prompt_json}",
        f"min_pos_threshold: {args.min_pos}",
        f"n_samples: {len(y_test)}",
        f"n_eval_classes: {len(class_names)}",
        f"bootstrap_iterations: {args.bootstrap_iterations}",
        "",
    ]

    aurocs, auprcs, f1s = [], [], []
    include_indices = []
    for i, cname in enumerate(class_names):
        gt = y_test[:, i]
        pr = pred[:, i]
        valid = ~np.isnan(gt) & ~np.isnan(pr)
        gt_v = gt[valid]
        pr_v = pr[valid]
        n_pos = int(np.sum(gt_v >= 0.5))
        n_neg = int(gt_v.shape[0] - n_pos)
        if n_pos < args.min_pos:
            line = f"{cname}: 阳性={n_pos} 阴性={n_neg} | SKIP (n_pos < {args.min_pos})"
            print(line)
            report_lines.append(line)
            continue

        include_indices.append(i)
        thr = thresholds[i]
        m = compute_class_metrics(gt_v, pr_v, thr)
        aurocs.append(m["auroc"])
        auprcs.append(m["auprc"])
        f1s.append(m["f1"])
        line = (
            f"{cname}: 阳性={n_pos} 阴性={n_neg} | "
            f"AUROC={m['auroc']:.2f} AUPRC={m['auprc']:.2f} F1@val_thr({thr:.4f})={m['f1']:.2f}"
        )
        print(line)
        report_lines.append(line)

    report_lines.append("---")
    report_lines.append(
        f"included_classes (n_pos >= {args.min_pos}): {len(include_indices)}/{len(class_names)}"
    )
    mean_metrics = [
        nanmean(aurocs) if include_indices else float("nan"),
        nanmean(auprcs) if include_indices else float("nan"),
        nanmean(f1s) if include_indices else float("nan"),
    ]
    metric_names = ["AUROC", "AUPRC", "F1"]
    if args.bootstrap_iterations > 0 and include_indices:
        ci = bootstrap_macro_ci(
            y_test,
            pred,
            include_indices,
            thresholds,
            args.bootstrap_iterations,
            args.seed,
        )
        for name, mean, bounds in zip(metric_names, mean_metrics, ci.T):
            report_lines.append(f"mean {name}: {mean:.2f} (95% CI: {bounds[0]:.2f}-{bounds[1]:.2f})")
    else:
        for name, mean in zip(metric_names, mean_metrics):
            report_lines.append(f"mean {name}: {mean:.2f}")

    for line in report_lines[-4:]:
        print(line)

    with open(args.out_report, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"[saved] {args.out_report}")


if __name__ == "__main__":
    main()
