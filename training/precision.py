"""Seleção de precisão numérica para o dispositivo."""

import torch

def resolve_precision(precision_name, device):
    if precision_name != "auto": return precision_name
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False): return "bf16"
            else: return "fp16"
    else:
        return "fp32"
