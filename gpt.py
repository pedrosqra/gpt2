"""Arquitetura GPT-2 vanilla + otimização de atenção.

Legenda de otimizações:
  [OPT-2: FLASH] FlashAttention via scaled_dot_product_attention (SDPA)
"""

import torch
import torch.nn as nn
# [OPT-2: FLASH] Importa o kernel otimizado de atenção (SDPA / FlashAttention)
from torch.nn.functional import scaled_dot_product_attention

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        context_length,
        dropout_rate,
        num_heads,
        use_qkv_bias=False,
        # [OPT-2: FLASH] Flag opcional para ligar/desligar FlashAttention (SDPA)
        use_flash_attention=False
    ):
        super().__init__()
        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"

        self.output_dim = output_dim
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads

        self.query_projection = nn.Linear(input_dim, output_dim, bias=use_qkv_bias)
        self.key_projection = nn.Linear(input_dim, output_dim, bias=use_qkv_bias)
        self.value_projection = nn.Linear(input_dim, output_dim, bias=use_qkv_bias)
        self.output_projection = nn.Linear(output_dim, output_dim)
        self.attention_dropout = nn.Dropout(dropout_rate)
        # [OPT-2: FLASH] Guarda dropout_rate para passar manualmente ao SDPA (que é função, não módulo)
        self.dropout_rate = dropout_rate
        # [OPT-2: FLASH] Decide no forward entre SDPA (FlashAttention) e atenção manual
        self.use_flash_attention = use_flash_attention

        # Máscara causal triangular superior registrada como buffer (move com o modelo, mas não é treinada)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    def forward(self, hidden_states):
        batch_size, sequence_length, _ = hidden_states.shape

        keys = self.key_projection(hidden_states)       # (batch_size, sequence_length, output_dim)
        queries = self.query_projection(hidden_states)
        values = self.value_projection(hidden_states)
        # "Gente, eu estou procurando isso aqui (Q) — olhando as plaquinhas de vocês (K), quem combina com o que eu procuro?"
        # Divide output_dim em (num_heads, head_dim) e move num_heads para o eixo 1
        keys = keys.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)

        # [OPT-2: FLASH] Calcula atenção causal em blocos na SRAM sem materializar matriz tokens x tokens na VRAM
        if self.use_flash_attention:
            # [OPT-2: FLASH] Ativa a máscara causal (-inf no futuro) dentro do kernel SDPA
            apply_causal_mask = True
            # [OPT-2: FLASH] Kernel fundido SDPA; dropout só liga em self.training e is_causal aplica a máscara
            context_vectors = scaled_dot_product_attention(
                queries,
                keys,
                values,
                dropout_p=self.dropout_rate if self.training else 0.0,
                is_causal=apply_causal_mask,
            )
        else:
            # Atenção por produto escalar escalado com máscara causal
            # Eixos de queries e keys: (0: batch_size, 1: num_heads, 2: sequence_length, 3: head_dim)
            # transpose(2, 3) troca os 2 últimos eixos de keys -> (batch_size, num_heads, head_dim, sequence_length)
            # Assim: (..., seq_len, head_dim) @ (..., head_dim, seq_len) -> (batch_size, num_heads, seq_len, seq_len)
            attention_scores = queries @ keys.transpose(2, 3)
            current_causal_mask = self.causal_mask.bool()[:sequence_length, :sequence_length]
            attention_scores.masked_fill_(current_causal_mask, -torch.inf)

            scale_factor = self.head_dim ** 0.5
            attention_weights = torch.softmax(attention_scores / scale_factor, dim=-1)
            attention_weights = self.attention_dropout(attention_weights)
            context_vectors = attention_weights @ values

        # Recombina as cabeças: (batch_size, num_heads, sequence_length, head_dim) -> (batch_size, sequence_length, output_dim)
        context_vectors = context_vectors.transpose(1, 2)
        context_vectors = context_vectors.contiguous().view(batch_size, sequence_length, self.output_dim)
        return self.output_projection(context_vectors)


class LayerNorm(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.epsilon = 1e-5
        self.scale = nn.Parameter(torch.ones(embedding_dim))
        self.shift = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, hidden_states):
        mean = hidden_states.mean(dim=-1, keepdim=True)
        variance = hidden_states.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (hidden_states - mean) / torch.sqrt(variance + self.epsilon)
        return self.scale * normalized + self.shift


class GELU(nn.Module):
    def forward(self, hidden_states):
        sqrt_two_over_pi = torch.sqrt(torch.tensor(2.0 / torch.pi))
        cubic_term = hidden_states + 0.044715 * torch.pow(hidden_states, 3)
        return 0.5 * hidden_states * (1 + torch.tanh(sqrt_two_over_pi * cubic_term))


class FeedForward(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        embedding_dim = model_config["embedding_dim"]
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, hidden_states):
        return self.layers(hidden_states)


class TransformerBlock(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        embedding_dim = model_config["embedding_dim"]
        self.attention = MultiHeadAttention(
            input_dim=embedding_dim,
            output_dim=embedding_dim,
            context_length=model_config["context_length"],
            num_heads=model_config["num_heads"],
            dropout_rate=model_config["dropout_rate"],
            use_qkv_bias=model_config["use_qkv_bias"],
            # [OPT-2: FLASH] Lê do config se este bloco usa FlashAttention (padrão False)
            use_flash_attention=model_config.get("use_flash_attention", False)
        )
        # [MOE] Só importa e ativa MoEFeedForward quando "use_moe": true no config
        self.use_moe = model_config.get("use_moe", False)
        if self.use_moe:
            from moe import MoEFeedForward

            self.feedforward = MoEFeedForward(model_config)
        elif model_config.get("use_swiglu", False):
            # [TREINO 4] Só importa e ativa SwiGLUFeedForward quando "use_swiglu": true
            from treino4 import SwiGLUFeedForward

            self.feedforward = SwiGLUFeedForward(model_config)
        else:
            self.feedforward = FeedForward(model_config)

        if model_config.get("use_rmsnorm", False):
            # [TREINO 4] Só importa e ativa RMSNorm quando "use_rmsnorm": true
            from treino4 import RMSNorm

            self.attention_norm = RMSNorm(embedding_dim)
            self.feedforward_norm = RMSNorm(embedding_dim)
        else:
            self.attention_norm = LayerNorm(embedding_dim)
            self.feedforward_norm = LayerNorm(embedding_dim)
        self.residual_dropout = nn.Dropout(model_config["dropout_rate"])

    def forward(self, hidden_states, return_moe_info=False):
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        hidden_states = self.attention(hidden_states)
        hidden_states = self.residual_dropout(hidden_states)
        hidden_states = hidden_states + residual

        residual = hidden_states
        hidden_states = self.feedforward_norm(hidden_states)
        if self.use_moe:
            hidden_states, aux_loss, expert_loads = self.feedforward(hidden_states)
        else:
            hidden_states = self.feedforward(hidden_states)
            aux_loss, expert_loads = None, None
        hidden_states = self.residual_dropout(hidden_states)
        hidden_states = hidden_states + residual

        if return_moe_info:
            return hidden_states, aux_loss, expert_loads
        return hidden_states

class GPTModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        embedding_dim = model_config["embedding_dim"]
        self.use_moe = model_config.get("use_moe", False)
        self.token_embedding = nn.Embedding(model_config["vocab_size"], embedding_dim)
        self.position_embedding = nn.Embedding(model_config["context_length"], embedding_dim)
        self.embedding_dropout = nn.Dropout(model_config["dropout_rate"])

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(model_config) for _ in range(model_config["num_layers"])]
        )

        if model_config.get("use_rmsnorm", False):
            from treino4 import RMSNorm

            self.final_norm = RMSNorm(embedding_dim)
        else:
            self.final_norm = LayerNorm(embedding_dim)
        self.output_head = nn.Linear(embedding_dim, model_config["vocab_size"], bias=False)

    def forward(self, token_ids, return_moe_info=False):
        _, sequence_length = token_ids.shape
        token_embeddings = self.token_embedding(token_ids)
        position_indices = torch.arange(sequence_length, device=token_ids.device)
        position_embeddings = self.position_embedding(position_indices)

        hidden_states = token_embeddings + position_embeddings
        hidden_states = self.embedding_dropout(hidden_states)

        if return_moe_info and self.use_moe:
            aux_losses = []
            expert_loads = []
            for block in self.transformer_blocks:
                hidden_states, block_aux_loss, block_loads = block(
                    hidden_states, return_moe_info=True
                )
                aux_losses.append(block_aux_loss)
                expert_loads.append(block_loads)
            hidden_states = self.final_norm(hidden_states)
            logits = self.output_head(hidden_states)
            return logits, torch.stack(aux_losses).mean(), torch.stack(expert_loads)

        hidden_states = self.transformer_blocks(hidden_states)
        hidden_states = self.final_norm(hidden_states)
        return self.output_head(hidden_states)


@torch.no_grad()
def generate_text_simple(model, token_ids, max_new_tokens, context_length):
    model.eval()
    for _ in range(max_new_tokens):
        context_token_ids = token_ids[:, -context_length:]
        last_token_logits = model(context_token_ids)[:, -1, :]
        next_token_id = torch.argmax(last_token_logits, dim=-1, keepdim=True)
        token_ids = torch.cat((token_ids, next_token_id), dim=1)
    return token_ids
