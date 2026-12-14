"""Pacote do Treino 4 — RMSNorm + SwiGLU (estilo Llama) para o GPT-2 UFCG."""

from treino4.rmsnorm import RMSNorm
from treino4.swiglu import SwiGLUFeedForward

__all__ = [
    "RMSNorm",
    "SwiGLUFeedForward",
]
