"""Minha implementação do zero da camada Mixture of Experts (MoE) — Switch Transformer Top-k.

Etapas de construção:
  ETAPA 1: ExpertFeedForward (1 especialista = mesmo MLP 2 camadas + GELU do vanilla)
  ETAPA 2: MoEFeedForward.__init__ (roteador linear + ModuleList com E especialistas)
  ETAPA 3: MoEFeedForward.forward — Parte A (roteamento Top-k em fp32 + renormalização)
  ETAPA 4: MoEFeedForward.forward — Parte B (Load Balancing Loss: E * sum(f_i * P_i))
  ETAPA 5: MoEFeedForward.forward — Parte C (despacho esparso + count_model_parameters)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# ETAPA 1: ExpertFeedForward (um especialista individual)
# ============================================================================
class ExpertFeedForward(nn.Module):
    """Um especialista individual: mesma estrutura 2 camadas + GELU do FeedForward vanilla."""

    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, hidden_states):
        return self.layers(hidden_states)


# ============================================================================
# ETAPA 2, 3, 4 e 5: MoEFeedForward (roteador + especialistas + balanceamento)
# ============================================================================
class MoEFeedForward(nn.Module):
    """Camada MoE esparsa com roteamento Top-k e loss auxiliar de balanceamento (Switch Transformer)."""

    def __init__(self, model_config):
        super().__init__()
        self.embedding_dim = model_config["embedding_dim"]
        self.num_experts = model_config["num_experts"]
        self.num_experts_per_tok = model_config["num_experts_per_tok"]
        self.expert_hidden_dim = model_config["expert_hidden_dim"]

        assert self.num_experts >= 1, "num_experts deve ser >= 1"
        assert 1 <= self.num_experts_per_tok <= self.num_experts, (
            "num_experts_per_tok deve estar entre 1 e num_experts"
        )

        # Roteador linear sem viés: projeta cada token (256) em uma nota por especialista (8)
        self.router = nn.Linear(self.embedding_dim, self.num_experts, bias=False)

        # Lista dos E especialistas independentes
        self.experts = nn.ModuleList(
            [
                ExpertFeedForward(self.embedding_dim, self.expert_hidden_dim)
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, hidden_states, return_routing=False):
        # (Etapa 3 — Roteamento Top-k em fp32):
        batch_size, sequence_length, embedding_dim = hidden_states.shape
        num_tokens = batch_size * sequence_length
        flat_hidden = hidden_states.reshape(num_tokens, embedding_dim)

        with torch.autocast(device_type=flat_hidden.device.type, enabled=False):
            router_logits = self.router(flat_hidden.float())
        router_probs = torch.softmax(router_logits, dim=-1)

        topk_logits, topk_indices = torch.topk(
            router_logits, self.num_experts_per_tok, dim=-1
        )

        topk_weights = torch.softmax(topk_logits, dim=-1).to(hidden_states.dtype)

        # (Etapa 4 — Load Balancing Loss estilo Switch Transformer):
        expert_one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).to(router_probs.dtype)
        expert_loads = expert_one_hot.sum(dim=(0,1)) / (num_tokens * self.num_experts_per_tok)
        mean_router_probs = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(expert_loads * mean_router_probs)

        # (Etapa 5A — Despacho esparso por especialista):
        flat_output = torch.zeros_like(flat_hidden)
        for expert_id, expert in enumerate(self.experts):
            token_positions, slot_positions = torch.where(topk_indices == expert_id)
            if token_positions.numel() == 0:
                continue
            expert_input = flat_hidden[token_positions]
            expert_output = expert(expert_input)
            selected_weights = topk_weights[token_positions, slot_positions].unsqueeze(-1)
            weighted_output = (expert_output * selected_weights).to(flat_output.dtype)
            flat_output.index_add_(0, token_positions, weighted_output)

        output = flat_output.reshape(batch_size, sequence_length, embedding_dim)
        if return_routing:
            return output, aux_loss, expert_loads, topk_indices.reshape(
                batch_size, sequence_length, self.num_experts_per_tok
            )
        return output, aux_loss, expert_loads



# ============================================================================
# ETAPA 5B: Contagem de parâmetros totais vs. ativos por token
# ============================================================================
def count_model_parameters(model):
    """Retorna (parametros_totais, parametros_ativos_por_token) para Vanilla ou MoE."""
    total_params = sum(parameter.numel() for parameter in model.parameters())
    inactive_params = 0

    for module in model.modules():
        if isinstance(module, MoEFeedForward):
            experts_total = sum(parameter.numel() for parameter in module.experts.parameters())
            experts_active = experts_total * module.num_experts_per_tok // module.num_experts
            inactive_params += experts_total - experts_active

    return total_params, total_params - inactive_params