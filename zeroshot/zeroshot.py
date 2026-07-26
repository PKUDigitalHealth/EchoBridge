"""EchoNext ECG 零样本评测（文本 prompt 作为类别向量 + Bootstrap 95% CI）。

python zeroshot/zeroshot.py --gpu 0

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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.model import EchoBridgeModel


def parse_args():
    p = argparse.ArgumentParser(description="EchoNext ECG zero-shot classification (text prompts)")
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
        help="每类最小阳性样本阈值，低于该值该类不参与均值与 bootstrap",
    )
    p.add_argument(
        "--out_report",
        type=str,
        default=os.path.join(_ROOT, "outputs", "EchoNext", "zeroshot", "zeroshot_eval.txt"),
    )
    p.add_argument(
        "--bootstrap_iterations",
        type=int,
        default=1000,
        help="Bootstrap 重采样次数；设为 0 可关闭 95%% CI",
    )
    return p.parse_args()


def _filename_to_str(fn):
    if isinstance(fn, bytes):
        return fn.decode("utf-8", errors="replace")
    return str(fn)


def ecg_id_from_filename(fn):
    s = os.path.basename(_filename_to_str(fn))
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


@torch.no_grad()
def encode_ecg_proj(model: EchoBridgeModel, ecg: torch.Tensor) -> torch.Tensor:
    h_e = model.ecg_encoder(ecg)
    return F.normalize(model.g_e_shared(h_e), dim=-1)


@torch.no_grad()
def build_class_weight_matrix(model: EchoBridgeModel, class_names, prompts: dict, device) -> torch.Tensor:
    """用文本编码器和 token gate 将各类别 prompt 编码为零样本类别向量。"""
    vecs = []
    logit_scale = model.logit_scale_prototype.exp().item()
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
        vecs.append((z_t_s_norm * logit_scale).squeeze(0))
    return torch.stack(vecs, dim=1)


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


def compute_class_metrics(y_true, y_score):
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
    return {"auroc": auroc, "auprc": auprc, "f1": f1m}


def bootstrap_macro_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    include_indices,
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
            if np.unique(gt).size < 2:
                continue
            metrics = compute_class_metrics(gt, y_score[sample_idx, i])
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

    # 对齐 NPZ 与 CSV，并按训练一致口径预处理 ECG。
    data = np.load(args.npz_path, allow_pickle=True)
    filenames = data["filename"]
    ecg_arr = data["ecg"]

    xs, ys = [], []
    n_no_csv = 0
    for i in tqdm(range(len(filenames)), desc="align+preprocess"):
        eid = ecg_id_from_filename(filenames[i])
        if eid not in df.index:
            n_no_csv += 1
            continue
        row = df.loc[eid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        lab = np.array([int(row[c]) for c in class_names], dtype=np.float32)
        xs.append(preprocess_ecg(ecg_arr[i]))
        ys.append(lab)

    if n_no_csv:
        print(f"[warn] {n_no_csv} npz rows missing from CSV index")
    if not xs:
        raise RuntimeError("No samples aligned between npz and CSV.")

    x_tensor = torch.stack(xs, dim=0)
    y_matrix = np.stack(ys, axis=0)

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
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    model.eval()

    class_w = build_class_weight_matrix(model, class_names, prompts, device)

    loader = DataLoader(
        TensorDataset(x_tensor),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # ECG 表征与文本类别向量内积作为零样本分数。
    preds = []
    with torch.no_grad():
        for (xb,) in tqdm(loader, desc="ECG inference"):
            xb = xb.to(device, non_blocking=True)
            z = encode_ecg_proj(model, xb)
            logits = torch.matmul(z, class_w)
            preds.append(logits.cpu().numpy())
    pred = np.concatenate(preds, axis=0)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)

    def nanmean(a):
        return float(np.nanmean(np.asarray(a, dtype=np.float64)))

    report_lines = [
        f"npz_path: {args.npz_path}",
        f"labels_csv: {args.labels_csv}",
        f"labels_json: {args.labels_json}",
        f"checkpoint: {args.checkpoint}",
        f"prompt_json: {args.prompt_json}",
        f"min_pos_threshold: {args.min_pos}",
        f"n_samples: {len(xs)}",
        f"n_eval_classes: {len(class_names)}",
        f"bootstrap_iterations: {args.bootstrap_iterations}",
        "",
    ]

    aurocs, auprcs, f1s = [], [], []
    include_indices = []
    for i, cname in enumerate(class_names):
        gt = y_matrix[:, i]
        pr = pred[:, i]
        n_pos = int(np.sum(gt >= 0.5))
        n_neg = int(gt.shape[0] - n_pos)
        if n_pos < args.min_pos:
            line = f"{cname}: 阳性={n_pos} 阴性={n_neg} | SKIP (n_pos < {args.min_pos})"
            print(line)
            report_lines.append(line)
            continue

        include_indices.append(i)
        m = compute_class_metrics(gt, pr)
        aurocs.append(m["auroc"])
        auprcs.append(m["auprc"])
        f1s.append(m["f1"])
        line = (
            f"{cname}: 阳性={n_pos} 阴性={n_neg} | "
            f"AUROC={m['auroc']:.2f} AUPRC={m['auprc']:.2f} F1@thresh={m['f1']:.2f}"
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
            y_matrix,
            pred,
            include_indices,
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
