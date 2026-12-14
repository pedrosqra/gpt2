"""Minha implementação do zero de RMSNorm (Zhang & Sennrich, 2019 — estilo Llama).

Substitui LayerNorm nas 9 normalizações do GPT-2 (2 por bloco x 4 + final_norm)
quando `model_config["use_rmsnorm"]` é True.
"""

import torch
import torch.nn as nn


# ============================================================================
# ETAPA 1: RMSNorm (normalização pela raiz da média dos quadrados, sem média nem shift)
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, embedding_dim, epsilon=1e-5):
        super().__init__()
        # 1. Guardar `self.epsilon = epsilon`.
        # 2. Criar `self.scale = nn.Parameter(torch.ones(embedding_dim))`.
        #    (Sem `shift`, diferente da LayerNorm! E como é vetor 1D, fica sem weight_decay.)
        self.epsilon = epsilon
        self.scale = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, hidden_states):
        # 3. Guardar `input_dtype = hidden_states.dtype` e converter `hidden_fp32 = hidden_states.float()`
        #    (estabilidade numérica em AMP fp16 na T4 ao elevar ao quadrado).
        # 4. Calcular `mean_square = hidden_fp32.pow(2).mean(dim=-1, keepdim=True)`.
        # 5. Calcular `normalized = hidden_fp32 * torch.rsqrt(mean_square + self.epsilon)`.
        # 6. Retornar `(normalized * self.scale).to(input_dtype)`.
        input_dtype = hidden_states.dtype
        hidden_fp32 = hidden_states.float()
        mean_square = hidden_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_fp32 * torch.rsqrt(mean_square + self.epsilon)
        return (normalized * self.scale).to(input_dtype)
