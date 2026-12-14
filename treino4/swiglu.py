"""Minha implementação do zero de SwiGLU (Shazeer, 2020 — estilo Llama).

Substitui o FeedForward com GELU de cada TransformerBlock quando `model_config["use_swiglu"]` é True.
Usa 3 projeções lineares sem viés (gate, up, down) e `swiglu_hidden_dim = 688` para empatar
com os ~11,41M parâmetros do GPT-2 vanilla (11.422.976 parâmetros totais, +0,08%).
"""

import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# ETAPA 2: SwiGLUFeedForward (portão SiLU * projeção linear -> projeção de saída)
# ============================================================================
class SwiGLUFeedForward(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        # 1. Ler `embedding_dim = model_config["embedding_dim"]` e
        #    `hidden_dim = model_config["swiglu_hidden_dim"]`.
        # 2. Criar 3 projeções lineares sem viés (`bias=False`):
        #    - `self.gate_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)`
        #    - `self.up_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)`
        #    - `self.down_projection = nn.Linear(hidden_dim, embedding_dim, bias=False)`
        embedding_dim = model_config["embedding_dim"]
        hidden_dim = model_config["swiglu_hidden_dim"]
        self.gate_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.up_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.down_projection = nn.Linear(hidden_dim, embedding_dim, bias=False)

    def forward(self, hidden_states):
        # 3. Calcular `gated = F.silu(self.gate_projection(hidden_states)) * self.up_projection(hidden_states)`.
        # 4. Retornar `self.down_projection(gated)`.
        gated = F.silu(self.gate_projection(hidden_states)) * self.up_projection(hidden_states)
        return self.down_projection(gated)
