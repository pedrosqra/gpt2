"""AdamW e agendamento da taxa de aprendizado."""

import math
import torch

def make_optimizer_and_lr_controller(model, training_config, total_steps, use_fused_adamw=False):
    # (Etapa 2):
    # 1. Separar `model.parameters()` em matrizes (ndim >= 2, com weight_decay)
    #    e vetores 1D (ndim < 2, com weight_decay = 0.0).
    # 2. Instanciar `torch.optim.AdamW` com lr=peak_learning_rate e betas=(0.9, 0.95).
    model_parameters = tuple(model.parameters())
    decay_parameters = [parameter for parameter in model_parameters if parameter.ndim >= 2]
    no_decay_parameters = [parameter for parameter in model_parameters if parameter.ndim < 2]
    peak_learning_rate = training_config["peak_learning_rate"]
    initial_learning_rate = training_config["initial_learning_rate"]
    min_learning_rate = training_config["min_learning_rate"]
    # O AdamW não guarda apenas as configurações de atualização dos pesos.
    # Durante o treino, também mantém um histórico dos gradientes (médias móveis)
    # para calcular as próximas atualizações; esse estado é salvo no checkpoint.
    # [OPT-3: FUSED] Só liga fused=True em CUDA (em CPU/MPS geraria RuntimeError)
    fused_enabled = use_fused_adamw and any(parameter.is_cuda for parameter in model_parameters)
    adamw_weight_optimizer = torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": training_config["weight_decay"]},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=peak_learning_rate,
        betas=(0.9, 0.95),
        # [OPT-3: FUSED] Funde atualização dos momentos m, v, weight decay e pesos em poucos kernels CUDA
        fused=fused_enabled
    )

    # (Etapa 3):
    # 3. Calcular `warmup_steps` (5% de total_steps, >= 1).
    # 4. Criar `learning_rate_multiplier(step_index)` (subida linear no warmup,
    #    descida por cosseno até min_learning_rate).
    # 5. Instanciar `torch.optim.lr_scheduler.LambdaLR(...)` e retornar
    #    `(adamw_weight_optimizer, learning_rate_controller)`.
    warmup_steps = min(
        max(1, int(total_steps * training_config["warmup_fraction"])),
        max(1, total_steps - 1)
    )

    def learning_rate_multiplier(step_index):
        if step_index < warmup_steps:
            target_learning_rate = (
                initial_learning_rate
                + (peak_learning_rate - initial_learning_rate) * step_index / warmup_steps
            )
        else:
            decay_steps = max(1, total_steps - warmup_steps - 1)
            decay_progress = min(1.0, (step_index - warmup_steps) / decay_steps)
            cosine_factor = 0.5 * (1 + math.cos(math.pi * decay_progress))
            target_learning_rate = (
                min_learning_rate + (peak_learning_rate - min_learning_rate) * cosine_factor
            )
        return target_learning_rate / peak_learning_rate

    # O controlador de taxa de aprendizado (LambdaLR) não atualiza pesos: ele ajusta o
    # learning rate usado pelo AdamW passo a passo, seguindo o warmup e o cosine decay.
    learning_rate_controller = torch.optim.lr_scheduler.LambdaLR(
        adamw_weight_optimizer, learning_rate_multiplier
    )
    return adamw_weight_optimizer, learning_rate_controller
