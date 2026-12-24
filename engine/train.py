"""EchoBridge 对齐训练。

EchoNext:
python engine/train.py --gpu 0

# 默认输出: outputs/EchoNext/align/best_model.pth
"""

import os
import argparse
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(_ROOT)
from data.dataset import EchoTextDataset
from model import EchoBridgeModel
from losses import align_loss, prototype_loss, dis_loss, sphere_riesz_energy
from utils import (
    setup_logger,
    set_seed,
    dataset_uses_manifest,
    compute_prototype_pos_rate,
)

# 原型球面 Riesz 能量（固定开启）
_LAMBDA_RIESZ = 0.05
_RIESZ_P = 2.0


def parse_args():
    parser = argparse.ArgumentParser(description="Train EchoBridge alignment model")

    # Dataset args
    parser.add_argument('--data_path', type=str, default='',
                        help='Path to the folder containing train.npz and val.npz')
    parser.add_argument('--csv_path', type=str, default='',
                        help='Label CSV with ECG_Id and prototype columns')
    _default_labels = os.path.join(_ROOT, 'data/echonext_labels.json')
    parser.add_argument('--labels_json', type=str, default=_default_labels,
                        help='JSON schema with prototype_cols')

    # Network args
    parser.add_argument('--text_model', type=str, default='ncbi/MedCPT-Article-Encoder',
                        help='Huggingface text model name')
    parser.add_argument('--proj_hidden', type=int, default=256,
                        help='Hidden size of projection MLP')
    parser.add_argument('--proj_out', type=int, default=256,
                        help='Output size of projection MLP')

    parser.add_argument('--cons_type', type=str, default='bernoulli_kl', choices=['bernoulli_kl', 'mse'],
                        help='ECG/text prototype consistency loss')

    # Loss weights
    parser.add_argument('--lambda_prototype', type=float, default=1.0, help='Weight for prototype supervision')
    parser.add_argument('--lambda_prototype_cons', type=float, default=0.5, help='Weight for ECG/text prototype consistency')
    parser.add_argument('--lambda2', type=float, default=0.1, help='Weight for decoupling loss')

    # Optimizer args
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-8, help='Weight decay')

    # Trainer args
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--max_epochs', type=int, default=15, help='Max epochs')
    parser.add_argument('--num_workers', type=int, default=8, help='Dataloader workers')
    parser.add_argument('--log_interval', type=int, default=10, help='Log interval')
    parser.add_argument('--checkpoint_interval', type=int, default=5, help='Checkpoint interval')
    parser.add_argument('--checkpoint_dir', type=str, default=os.path.join(_ROOT, 'outputs', 'EchoNext', 'align'), help='Checkpoint directory')
    parser.add_argument('--log_file', type=str, default=None, help='Log file path')
    parser.add_argument('--gpu', type=str, default='0', help='GPU ID')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--lambda_align', type=float, default=1.0, help='Weight for alignment loss')
    parser.add_argument('--use_triton_tle', action='store_true',
                        help='Use FlagTree Triton-TLE kernel for APBC prototype scoring and angular-margin adjustment')

    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    set_seed(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    if args.log_file is None:
        args.log_file = os.path.join(args.checkpoint_dir, 'train.log')
    log_dir = os.path.dirname(os.path.abspath(args.log_file))
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logger = setup_logger(args.log_file)
    logger.info("Starting EchoBridge training script with following arguments:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 1. Build Dataset & DataLoader
    train_dataset = EchoTextDataset(
        data_path=args.data_path,
        mode='train',
        csv_path=args.csv_path,
        labels_schema_path=args.labels_json,
    )
    val_dataset = EchoTextDataset(
        data_path=args.data_path,
        mode='val',
        csv_path=args.csv_path,
        labels_schema_path=args.labels_json,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        # Manifest 分片模式下顺序读取，减少跨 shard 抖动；非分片数据保持随机打乱。
        shuffle=(not dataset_uses_manifest(train_dataset)),
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )

    num_prototypes = len(train_dataset.prototype_cols)
    logger.info(f"num_prototypes from label schema: {num_prototypes}")

    # 2. Build Model
    model = EchoBridgeModel(
        text_model_name=args.text_model,
        proj_hidden=args.proj_hidden,
        proj_out=args.proj_out,
        num_prototypes=num_prototypes,
        use_triton_tle=args.use_triton_tle,
    ).to(device)

    prototype_pos_rate = compute_prototype_pos_rate(train_dataset, num_prototypes)
    model.set_prototype_pos_rate(prototype_pos_rate.to(device))
    logger.info(f"Prototype train pos rate: {prototype_pos_rate.numpy().round(4).tolist()}")

    # 3. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5000, T_mult=1, eta_min=1e-8
    )

    # 4. Training Loop
    best_val_loss = float('inf')

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch_idx, data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{args.max_epochs}")):
            report = data['raw_text']
            ecg = data['ecg'].to(device)
            prototype_labels = data['prototype_label'].to(device)

            optimizer.zero_grad()

            tokenized = model._tokenize(report)
            input_ids = tokenized.input_ids.to(device)
            attention_mask = tokenized.attention_mask.to(device)

            outputs = model(ecg, input_ids, attention_mask, prototype_labels=prototype_labels)

            loss_align = align_loss(outputs['z_e_s'], outputs['z_t_s'], device=device)

            loss_prototype_sup, loss_prototype_cons = prototype_loss(
                outputs['prototype_logits_e'],
                outputs['prototype_logits_t'],
                prototype_labels,
                cons_type=args.cons_type,
            )
            loss_prototype = (
                loss_prototype_sup
                + args.lambda_prototype_cons * loss_prototype_cons
            )

            loss_dis = dis_loss(outputs['z_e_s'], outputs['z_e_p']) + dis_loss(outputs['z_t_s'], outputs['z_t_p'])

            p_unit = torch.nn.functional.normalize(model.prototypes, dim=-1)
            loss_riesz = sphere_riesz_energy(p_unit, _RIESZ_P)

            # Total Loss
            loss = (
                args.lambda_align * loss_align
                + args.lambda_prototype * loss_prototype
                + args.lambda2 * loss_dis
                + _LAMBDA_RIESZ * loss_riesz
            )

            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

            if (batch_idx + 1) % args.log_interval == 0:
                logger.info(
                    f"Epoch [{epoch}][{batch_idx+1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f} "
                    f"(Align: {loss_align.item():.4f}, ProtoSup: {loss_prototype_sup.item():.4f}, "
                    f"ProtoCons: {loss_prototype_cons.item():.4f}, Dis: {loss_dis.item():.4f}, "
                    f"Riesz: {loss_riesz.item():.4f})"
                )

        avg_train_loss = epoch_loss / len(train_loader)
        logger.info(f"==== Epoch {epoch} Train Avg Loss: {avg_train_loss:.4f} ====")

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for data in tqdm(val_loader, desc="Validation"):
                report = data['raw_text']
                ecg = data['ecg'].to(device)
                prototype_labels = data['prototype_label'].to(device)

                tokenized = model._tokenize(report)
                input_ids = tokenized.input_ids.to(device)
                attention_mask = tokenized.attention_mask.to(device)

                outputs = model(ecg, input_ids, attention_mask, prototype_labels=prototype_labels)

                loss_align = align_loss(outputs['z_e_s'], outputs['z_t_s'], device=device)

                loss_prototype_sup, loss_prototype_cons = prototype_loss(
                    outputs['prototype_logits_e'],
                    outputs['prototype_logits_t'],
                    prototype_labels,
                    cons_type=args.cons_type,
                )
                loss_prototype = (
                    loss_prototype_sup
                    + args.lambda_prototype_cons * loss_prototype_cons
                )

                loss_dis = dis_loss(outputs['z_e_s'], outputs['z_e_p']) + dis_loss(outputs['z_t_s'], outputs['z_t_p'])

                p_unit = torch.nn.functional.normalize(model.prototypes, dim=-1)
                loss_riesz = sphere_riesz_energy(p_unit, _RIESZ_P)

                loss = (
                    args.lambda_align * loss_align
                    + args.lambda_prototype * loss_prototype
                    + args.lambda2 * loss_dis
                    + _LAMBDA_RIESZ * loss_riesz
                )
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        logger.info(f"==== Epoch {epoch} Val Avg Loss: {avg_val_loss:.4f} ====")

        # Save Best Model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best_model.pth'))
            logger.info(f"Saved new best model with Val Loss: {best_val_loss:.4f}")

        # Save Checkpoint
        if epoch % args.checkpoint_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
            }, os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'))


if __name__ == "__main__":
    main()
