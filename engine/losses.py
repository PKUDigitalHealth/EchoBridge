"""对齐训练损失与原型超球面工具（频率自适应 margin、Riesz 能量）。"""

import torch
import torch.nn.functional as F


# ==========================================
# 原型超球面：频率 margin 与 Riesz 能量
# ==========================================
def cos_theta_plus_m(cos_theta, m_rad):
    """
    cos(theta + m) = cos(theta)cos(m) - sin(theta)sin(m)，theta in [0, pi]。
    cos_theta: 任意形状；m_rad 与最后一维广播（常为 [C] 或 [1,C]）。
    """
    cos_t = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp(min=0.0))
    cos_m = torch.cos(m_rad)
    sin_m = torch.sin(m_rad)
    return cos_t * cos_m - sin_t * sin_m


def margins_from_pos_rate(pos_rate, m0, m_min, m_max, eps=1e-6):
    """按类正样本频率自适应角度 margin（弧度）：稀有类更大。"""
    ref = torch.median(pos_rate)
    ratio = ref / (pos_rate + eps)
    m = m0 * ratio / ratio.mean().clamp(min=eps)
    return m.clamp(m_min, m_max)


def sphere_riesz_energy(proto_unit, p, eps=1e-4):
    """
    单位球面上的 Riesz 型能量（弦距离）：mean_{i<j} d_ij^{-p}，d_ij = ||w_i - w_j||。
    p>0 可调；eps 防止重合时爆炸。
    """
    g = proto_unit @ proto_unit.t()
    d2 = (2.0 - 2.0 * g).clamp(min=eps)
    d = torch.sqrt(d2)
    c = proto_unit.shape[0]
    mask = torch.triu(torch.ones(c, c, device=proto_unit.device, dtype=torch.bool), diagonal=1)
    e = d[mask].pow(-p).sum() / mask.sum().to(proto_unit.dtype).clamp(min=1.0)
    return e


# ==========================================
# Training Losses
# ==========================================
def align_loss(z_e_s, z_t_s, temperature=0.07, device='cuda'):
    sim = torch.einsum('i d, j d -> i j', z_e_s, z_t_s) / temperature
    labels = torch.arange(z_e_s.shape[0]).to(device)
    loss_t = F.cross_entropy(sim, labels)
    loss_i = F.cross_entropy(sim.T, labels)
    return (loss_t + loss_i) / 2.0


def prototype_loss(logits_e, logits_t, labels, cons_type='bernoulli_kl'):
    """
    计算单层的监督损失和跨模态一致性损失。

    【为何多标签场景下不能机械照搬 softmax-KL？】
    1. 概率空间假设不同：Softmax 假设各类之间互斥，所有类别的概率和为 1（Categorical 分布）。
       而多标签分类中，每个类别是独立的二项分布（Bernoulli），各类概率互不影响，和不为 1。
    2. 梯度与优化冲突：如果对多标签 logits 强行做 softmax，会强制压低其他真实存在的正标签的概率，
       导致模型在“多个类别同时发生”时产生错误的梯度惩罚。
    因此，多标签的一致性约束应采用独立的 Bernoulli KL散度，或者直接在 logits 层面使用 MSE/BCE。
    """
    loss_sup_e = F.binary_cross_entropy_with_logits(logits_e, labels.float())
    loss_sup_t = F.binary_cross_entropy_with_logits(logits_t, labels.float())
    loss_sup = loss_sup_e + loss_sup_t

    if cons_type == 'bernoulli_kl':
        p_e = torch.sigmoid(logits_e).clamp(1e-7, 1 - 1e-7)
        p_t = torch.sigmoid(logits_t).clamp(1e-7, 1 - 1e-7)
        kl_e_t = p_e * torch.log(p_e / p_t) + (1 - p_e) * torch.log((1 - p_e) / (1 - p_t))
        kl_t_e = p_t * torch.log(p_t / p_e) + (1 - p_t) * torch.log((1 - p_t) / (1 - p_e))
        loss_cons = (kl_e_t + kl_t_e).sum(dim=-1).mean()
    elif cons_type == 'mse':
        loss_cons = F.mse_loss(logits_e, logits_t)
    else:
        raise ValueError(f"Unsupported cons_type: {cons_type}")

    return loss_sup, loss_cons


def dis_loss(z_s, z_p):
    dot_product = torch.sum(z_s * z_p, dim=-1)
    return torch.mean(dot_product ** 2)
