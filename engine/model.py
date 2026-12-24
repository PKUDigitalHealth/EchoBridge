"""EchoBridge 主模型：ECG-文本对齐 + 类别原型。"""

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from encoders import ResNet18
from losses import cos_theta_plus_m, margins_from_pos_rate
from apbc_tle import apbc_prototype_scoring_tle

# 频率自适应角度 margin（弧度）
_PROTOTYPE_MARGIN_M0 = 0.2
_PROTOTYPE_MARGIN_MIN = 0.05
_PROTOTYPE_MARGIN_MAX = 0.5


class EchoBridgeModel(nn.Module):
    def __init__(self, text_model_name='ncbi/MedCPT-Article-Encoder', proj_hidden=512,
                 proj_out=256, num_prototypes=10, use_triton_tle=False):
        super(EchoBridgeModel, self).__init__()
        self.proj_hidden = proj_hidden
        self.proj_out = proj_out
        self.use_triton_tle = use_triton_tle

        # Base Encoders
        self.ecg_encoder = ResNet18()
        self.text_encoder = AutoModel.from_pretrained(text_model_name, trust_remote_code=True, revision='main')
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name, trust_remote_code=True, revision='main')

        # ECG Projections (Shared & Private)
        self.g_e_shared = nn.Sequential(
            nn.Linear(512, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, proj_out)
        )
        self.g_e_private = nn.Sequential(
            nn.Linear(512, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, proj_out)
        )

        # Text Projections (Shared & Private)
        self.g_t_shared = nn.Sequential(
            nn.Linear(768, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, proj_out)
        )
        self.g_t_private = nn.Sequential(
            nn.Linear(768, proj_hidden), nn.GELU(), nn.Linear(proj_hidden, proj_out)
        )

        # Support-aware Token Weighting (Gate)
        self.token_gate = nn.Sequential(
            nn.Linear(768, proj_hidden // 2),
            nn.GELU(),
            nn.Linear(proj_hidden // 2, 1)
        )

        # 多标签共享类别原型
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, proj_out))

        # Logit scales for prototype contrastive learning
        self.logit_scale_prototype = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

        # Initialize prototypes
        nn.init.normal_(self.prototypes, std=0.02)

        # 类别频率由训练脚本写入，用于自适应角度 margin。
        self.register_buffer("prototype_pos_rate", torch.ones(num_prototypes) / float(num_prototypes))

    def _tokenize(self, text):
        return self.tokenizer.batch_encode_plus(
            batch_text_or_text_pairs=text,
            add_special_tokens=True,
            truncation=True,
            max_length=256,
            padding='max_length',
            return_tensors='pt'
        )

    def set_prototype_pos_rate(self, pos_rate: torch.Tensor):
        """pos_rate: [num_prototypes]，每类在训练集中的正样本比例。"""
        pr = pos_rate.float().to(self.prototype_pos_rate.device)
        self.prototype_pos_rate.copy_(pr)

    def forward(self, ecg, input_ids, attention_mask, prototype_labels=None):
        # 1. Base Representations
        h_e = self.ecg_encoder(ecg)  # [B, 512]

        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        u_i = text_outputs.last_hidden_state  # [B, L, 768]
        h_t = text_outputs.pooler_output  # [B, 768]

        # 2. Shared text representation（token 证据聚合）
        gate_logits = self.token_gate(u_i).squeeze(-1)  # [B, L]
        mask = attention_mask.bool()
        gate_logits = gate_logits.masked_fill(~mask, -1e4)
        alpha = torch.softmax(gate_logits, dim=-1)  # [B, L]
        h_t_shared_base = torch.sum(alpha.unsqueeze(-1) * u_i, dim=1)  # [B, 768]

        # 3. Decoupled Representations
        z_e_s = self.g_e_shared(h_e)  # [B, proj_out]
        z_t_s = self.g_t_shared(h_t_shared_base)
        z_e_p = self.g_e_private(h_e)
        z_t_p = self.g_t_private(h_t)

        # L2 Normalize shared representations for InfoNCE
        z_e_s_norm = F.normalize(z_e_s, dim=-1)
        z_t_s_norm = F.normalize(z_t_s, dim=-1)

        # 4. 类别原型 logits（训练时对正标签施加频率自适应角度 margin）
        prototype_unit = F.normalize(self.prototypes, dim=-1)
        logit_scale = self.logit_scale_prototype.exp()
        apply_margin = bool(self.training and prototype_labels is not None)
        margins = None
        if apply_margin:
            margins = margins_from_pos_rate(
                self.prototype_pos_rate,
                _PROTOTYPE_MARGIN_M0,
                _PROTOTYPE_MARGIN_MIN,
                _PROTOTYPE_MARGIN_MAX,
            )

        if self.use_triton_tle:
            prototype_logits_e = apbc_prototype_scoring_tle(
                z_e_s_norm,
                prototype_unit,
                logit_scale,
                margins=margins,
                labels=prototype_labels,
                apply_margin=apply_margin,
            )
            prototype_logits_t = apbc_prototype_scoring_tle(
                z_t_s_norm,
                prototype_unit,
                logit_scale,
                margins=margins,
                labels=prototype_labels,
                apply_margin=apply_margin,
            )
        else:
            cos_e = F.linear(z_e_s_norm, prototype_unit)
            cos_t = F.linear(z_t_s_norm, prototype_unit)
            if apply_margin:
                pos = (prototype_labels > 0.5).float()
                m_b = margins.unsqueeze(0)
                cos_e_act = cos_theta_plus_m(cos_e, m_b)
                cos_t_act = cos_theta_plus_m(cos_t, m_b)
                cos_e = torch.where(pos > 0, cos_e_act, cos_e)
                cos_t = torch.where(pos > 0, cos_t_act, cos_t)
            prototype_logits_e = logit_scale * cos_e
            prototype_logits_t = logit_scale * cos_t

        return {
            'h_e': h_e, 'h_t': h_t,
            'z_e_s': z_e_s_norm, 'z_e_p': z_e_p,
            'z_t_s': z_t_s_norm, 'z_t_p': z_t_p,
            'prototype_logits_e': prototype_logits_e,
            'prototype_logits_t': prototype_logits_t,
        }
