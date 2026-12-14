"""Minha implementação do zero do treino do GPT-2 com as 4 otimizações de GPU.

Legenda de otimizações:
  [OPT-1: AMP]     Precisão mista (torch.autocast + GradScaler)
  [OPT-2: SDPA]    Atenção otimizada via scaled_dot_product_attention (em gpt.py)
  [OPT-3: FUSED]   AdamW fundido em poucos kernels CUDA (fused=True)
  [OPT-4: COMPILE] Compilação do grafo em kernels Triton (torch.compile)
"""

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from data import TokenBlocks, sha256, training_loader
from evaluate import resolve_device
from gpt import GPTModel

CONFIG_PATH = Path("configs/vanilla.json")
PROJECT_ROOT = Path(__file__).resolve().parent

# Funções reexportadas para manter os imports já usados no benchmark e nos testes.
from training.checkpoint import load_checkpoint_if_needed, save_checkpoint_if_needed
from training.logging import (
    CSV_FIELDS,
    log_expert_utilization,
    log_training_step,
    prepare_expert_log,
    prepare_log,
    write_expert_utilization_rows,
)
from training.optimizer import make_optimizer_and_lr_controller
from training.precision import resolve_precision
from training.validation import run_validation_if_needed


def _collect_source_hashes():
    """Calcula SHA-256 dos arquivos-fonte Python do projeto para rastreabilidade."""
    tracked = (
        "gpt.py",
        "data.py",
        "train.py",
        "evaluate.py",
        "benchmark.py",
        "moe/moe_vanilla.py",
        "treino4/rmsnorm.py",
        "treino4/swiglu.py",
        "training/checkpoint.py",
        "training/logging.py",
        "training/optimizer.py",
        "training/precision.py",
        "training/validation.py",
    )
    hashes = {}
    for rel in tracked:
        p = PROJECT_ROOT / rel
        if p.is_file():
            hashes[rel] = sha256(p)
    return hashes


def train(
    config_path=CONFIG_PATH,
    device_override=None,
    resume_override=False,
    max_steps_override=None,
    log_path_override=None,
    checkpoint_path_override=None,
):
    wall_start = time.perf_counter()

    # configurações básicas, retrieve de configs
    config = json.loads(Path(config_path).read_text())
    model_config = config["model"]
    training_config = config["training"]
    paths_config = config["paths"]

    if device_override is not None:
        training_config["device"] = device_override
    if resume_override:
        training_config["resume"] = True
    if max_steps_override is not None:
        training_config["max_steps"] = max_steps_override
    if log_path_override is not None:
        paths_config["log"] = str(log_path_override)
    if checkpoint_path_override is not None:
        paths_config["checkpoint"] = str(checkpoint_path_override)

    data_path = Path(paths_config["data"])
    log_path = Path(paths_config["log"])
    checkpoint_path = Path(paths_config["checkpoint"])

    device = resolve_device(training_config["device"])
    using_cuda = device.type == "cuda"
    # [OPT-3: FUSED] Liga AdamW fundido se habilitado no JSON e rodando em CUDA
    use_fused_adamw = training_config.get("use_fused_adamw", False) and using_cuda
    # [OPT-4: COMPILE] Liga torch.compile se habilitado no JSON e rodando em CUDA
    use_compile = training_config.get("use_compile", False) and using_cuda

    with np.load(data_path, allow_pickle=False) as corpus_archive:
        train_tokens = corpus_archive["train"]
        val_tokens = corpus_archive["val"]
        token_byte_lengths = corpus_archive["token_byte_lengths"]

    context_length = model_config["context_length"]
    batch_size = training_config["batch_size"]
    epoch_steps = len(TokenBlocks(train_tokens, context_length)) // batch_size
    max_steps = training_config["max_steps"]
    total_steps = epoch_steps if max_steps is None else max_steps
    checkpoint_interval = training_config["checkpoint_every"]

    # [OPT-1: AMP] Resolve precisão efetiva ("bf16", "fp16" ou "fp32") para este dispositivo
    precision = resolve_precision(training_config["precision"], device)
    # [OPT-1: AMP] Define o tipo de 16 bits usado dentro do torch.autocast
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    # [OPT-1: AMP] Cria o GradScaler (ativo apenas em fp16 para evitar underflow de gradientes)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")

    torch.manual_seed(training_config["seed"])
    if using_cuda:
        torch.cuda.manual_seed_all(training_config["seed"])

    # [OPT-4: COMPILE] Mantém raw_model (sem wrapper) para checkpoints sem "_orig_mod." e validação
    raw_model = GPTModel(model_config).to(device)
    adamw_weight_optimizer, learning_rate_controller = make_optimizer_and_lr_controller(
        raw_model, training_config, total_steps, use_fused_adamw
    )
    # Recuperação de checkpoint (inclui estados de RNG CPU/CUDA e tempos acumulados)
    completed_steps, previous_training_time_seconds, timing = load_checkpoint_if_needed(
        checkpoint_path,
        training_config["resume"],
        raw_model,
        adamw_weight_optimizer,
        learning_rate_controller,
        grad_scaler,
        device=device,
    )
    # [OPT-4: COMPILE] Compila o grafo em kernels Triton fundidos (sempre após carregar o checkpoint)
    selected_model = torch.compile(raw_model) if use_compile else raw_model
    model_parameters = tuple(raw_model.parameters())

    # Loader usa gerador próprio independente (não consome o RNG global do dropout!)
    loader, _ = training_loader(
        train_tokens,
        context_length,
        batch_size,
        training_config["seed"],
        first_step=completed_steps,
    )

    use_moe = model_config.get("use_moe", False)
    aux_loss_weight = model_config.get("aux_loss_weight", 0.01)

    if use_moe:
        from moe import count_model_parameters

        parameter_count, active_parameter_count = count_model_parameters(raw_model)
    else:
        parameter_count = sum(parameter.numel() for parameter in model_parameters)
        active_parameter_count = parameter_count

    tokens_per_batch = training_config["batch_size"] * context_length
    moe_summary = (
        f" | moe={model_config['num_experts']}E/top-{model_config['num_experts_per_tok']} "
        f"(ativos={active_parameter_count:,}, alpha={aux_loss_weight})"
        if use_moe
        else ""
    )
    print(
        f"{parameter_count:,} parâmetros{moe_summary} | {device} (PRECISION: {precision}) | "
        f"batch={training_config['batch_size']} | "
        f"passos {completed_steps}->{total_steps} ({total_steps * tokens_per_batch:,} tokens) | "
        f"sdpa={model_config.get('use_flash_attention', False)} fused={use_fused_adamw} compile={use_compile}",
        flush=True,
    )

    if completed_steps >= total_steps:
        print("Treino já concluído neste checkpoint.")
        return

    prepare_log(log_path, completed_steps)
    expert_log_path = log_path.with_name(f"{log_path.stem}_experts.csv")
    expert_log_fields = (
        prepare_expert_log(expert_log_path, model_config["num_experts"], completed_steps)
        if use_moe
        else None
    )
    validation_steps = {math.ceil(total_steps * tenth / 10) for tenth in range(1, 11)}
    if using_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    init_session_seconds = time.perf_counter() - wall_start
    timing["init_seconds"] += init_session_seconds

    # iniciando treinamento
    selected_model.train()
    session_start_time = time.perf_counter()
    train_peak_allocated_mib = float(timing["train_peak_allocated_mib"])
    train_peak_reserved_mib = float(timing["train_peak_reserved_mib"])
    session_peak_allocated_mib = float(timing["session_peak_allocated_mib"])
    session_peak_reserved_mib = float(timing["session_peak_reserved_mib"])
    amp_skipped_total = int(timing["amp_skipped_steps"])
    step_rate_sum = float(timing["step_rate_sum"])
    step_rate_count = int(timing["step_rate_count"])
    last_validation_metrics = {}

    expert_file = expert_log_path.open("a", newline="") if use_moe else None
    expert_writer = csv.DictWriter(expert_file, expert_log_fields) if use_moe else None

    try:
        with log_path.open("a", newline="") as log_file:
            csv_writer = csv.DictWriter(log_file, CSV_FIELDS)
            batch_iterator = iter(loader)

            for step in range(completed_steps + 1, total_steps + 1):
                if using_cuda and step == completed_steps + 1:
                    torch.cuda.synchronize(device)
                step_start_time = time.perf_counter()
                input_ids, target_ids = next(batch_iterator)
                input_ids = input_ids.to(device=device, dtype=torch.long)
                target_ids = target_ids.to(device=device, dtype=torch.long)
                adamw_weight_optimizer.zero_grad(set_to_none=True)
                current_learning_rate = adamw_weight_optimizer.param_groups[0]["lr"]

                # [OPT-1: AMP] Roda forward e cross_entropy em 16 bits nos Tensor Cores (pesos mestres em fp32)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=precision != "fp32"):
                    if use_moe:
                        logits, aux_loss, expert_loads = selected_model(input_ids, return_moe_info=True)
                        lm_loss = cross_entropy(logits.flatten(0, 1), target_ids.flatten())
                        # [MOE] Soma a loss auxiliar ao objetivo antes do backward (excluída da validação/BPB)
                        loss = lm_loss + aux_loss_weight * aux_loss
                    else:
                        # [OPT-4: COMPILE] Executa o forward pelo modelo compilado (selected_model)
                        logits = selected_model(input_ids)
                        lm_loss = cross_entropy(logits.flatten(0, 1), target_ids.flatten())
                        loss = lm_loss

                # [OPT-1: AMP] Multiplica a loss pelo fator de escala (em fp16) antes do backward contra underflow
                grad_scaler.scale(loss).backward()
                # [OPT-1: AMP] Desfaz a escala dos gradientes ANTES do clip_grad_norm_ para não cortar errado
                grad_scaler.unscale_(adamw_weight_optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model_parameters, training_config["max_grad_norm"]
                )
                # [OPT-1: AMP] Guarda a escala anterior para detectar se o update() reduziu por Inf/NaN
                previous_scale = grad_scaler.get_scale()
                # [OPT-1: AMP] Chama adamw_weight_optimizer.step() apenas se não houver gradientes Inf/NaN
                grad_scaler.step(adamw_weight_optimizer)
                # [OPT-1: AMP] Reajusta o fator de escala dinâmico do GradScaler para o próximo passo
                grad_scaler.update()
                # [OPT-1: AMP] Marca True se a escala caiu (sinal de que o passo foi pulado por overflow em fp16)
                amp_skipped_step = grad_scaler.get_scale() < previous_scale
                if amp_skipped_step:
                    amp_skipped_total += 1
                else:
                    learning_rate_controller.step()

                # Única transferência GPU->CPU para métricas do passo (minimizando sincronizações)
                if use_moe:
                    scalars_cpu = torch.stack((lm_loss.detach(), aux_loss.detach())).float().cpu().tolist()
                    train_loss_value, aux_loss_value = scalars_cpu[0], scalars_cpu[1]
                    expert_loads_cpu = expert_loads.detach().float().cpu()
                    expert_load_min = float(expert_loads_cpu.min().item())
                    expert_load_max = float(expert_loads_cpu.max().item())
                else:
                    train_loss_value = float(lm_loss.detach().item())
                    aux_loss_value = ""
                    expert_load_min = ""
                    expert_load_max = ""
                    expert_loads_cpu = None

                step_duration_seconds = time.perf_counter() - step_start_time
                timing["steps_sum_seconds"] += step_duration_seconds
                if step == 1:
                    timing["first_step_seconds"] = step_duration_seconds
                else:
                    timing["steady_steps_seconds"] += step_duration_seconds
                step_rate_sum += tokens_per_batch / step_duration_seconds
                step_rate_count += 1

                if using_cuda:
                    cur_train_alloc_mib = torch.cuda.max_memory_allocated(device) / 2**20
                    cur_train_res_mib = torch.cuda.max_memory_reserved(device) / 2**20
                    train_peak_allocated_mib = max(train_peak_allocated_mib, cur_train_alloc_mib)
                    train_peak_reserved_mib = max(train_peak_reserved_mib, cur_train_res_mib)
                    session_peak_allocated_mib = max(session_peak_allocated_mib, train_peak_allocated_mib)
                    session_peak_reserved_mib = max(session_peak_reserved_mib, train_peak_reserved_mib)

                total_training_seconds = previous_training_time_seconds + time.perf_counter() - session_start_time

                will_validate = (step in validation_steps) or (step == total_steps)
                if will_validate and using_cuda:
                    torch.cuda.synchronize(device)
                    # Isola o pico de VRAM da validação para que train_peak_* nunca seja contaminado
                    torch.cuda.reset_peak_memory_stats(device)

                val_start = time.perf_counter()
                validation_metrics = run_validation_if_needed(
                    step,
                    total_steps,
                    validation_steps,
                    # [OPT-4: COMPILE] Valida com raw_model para evitar recompilação na última janela menor
                    raw_model,
                    val_tokens,
                    token_byte_lengths,
                    context_length,
                    training_config["eval_batch_size"],
                    device,
                    train_loss_value,
                )
                if validation_metrics:
                    if using_cuda:
                        torch.cuda.synchronize(device)
                        session_peak_allocated_mib = max(
                            session_peak_allocated_mib, torch.cuda.max_memory_allocated(device) / 2**20
                        )
                        session_peak_reserved_mib = max(
                            session_peak_reserved_mib, torch.cuda.max_memory_reserved(device) / 2**20
                        )
                        # Reinicia o contador de pico após a validação para isolar os próximos passos de treino
                        torch.cuda.reset_peak_memory_stats(device)
                    timing["validation_seconds"] += time.perf_counter() - val_start
                    last_validation_metrics = validation_metrics

                # Registra utilização dos 8 especialistas nas 4 camadas em TODOS os passos (bufferizado)
                if use_moe:
                    write_expert_utilization_rows(
                        expert_writer,
                        step,
                        step * tokens_per_batch,
                        aux_loss_value,
                        expert_loads_cpu,
                    )
                    if step % checkpoint_interval == 0 or step == total_steps or step in validation_steps:
                        expert_file.flush()

                log_training_step(
                    csv_writer,
                    log_file,
                    step,
                    tokens_per_batch,
                    train_loss_value,
                    validation_metrics,
                    current_learning_rate,
                    step_duration_seconds,
                    total_training_seconds,
                    device,
                    using_cuda,
                    amp_skipped_step,
                    aux_loss_value=aux_loss_value,
                    expert_load_min=expert_load_min,
                    expert_load_max=expert_load_max,
                    cuda_peak_mib=train_peak_allocated_mib if using_cuda else None,
                )

                ckpt_start = time.perf_counter()
                timing["step_rate_sum"] = step_rate_sum
                timing["step_rate_count"] = step_rate_count
                timing["amp_skipped_steps"] = amp_skipped_total
                timing["train_peak_allocated_mib"] = train_peak_allocated_mib
                timing["train_peak_reserved_mib"] = train_peak_reserved_mib
                timing["session_peak_allocated_mib"] = session_peak_allocated_mib
                timing["session_peak_reserved_mib"] = session_peak_reserved_mib
                timing_snapshot = dict(timing)
                timing_snapshot["total_wall_seconds"] = timing["total_wall_seconds"] + (ckpt_start - wall_start)
                saved = save_checkpoint_if_needed(
                    step,
                    total_steps,
                    checkpoint_interval,
                    checkpoint_path,
                    config,
                    # [OPT-4: COMPILE] Salva raw_model para não gravar o prefixo "_orig_mod." no checkpoint
                    raw_model,
                    adamw_weight_optimizer,
                    learning_rate_controller,
                    total_training_seconds,
                    grad_scaler,
                    device=device,
                    timing_state=timing_snapshot,
                )
                if saved:
                    timing["checkpoint_seconds"] += time.perf_counter() - ckpt_start
    finally:
        if expert_file is not None:
            expert_file.flush()
            expert_file.close()

    if using_cuda:
        torch.cuda.synchronize(device)
        session_peak_allocated_mib = max(
            session_peak_allocated_mib, torch.cuda.max_memory_allocated(device) / 2**20
        )
        session_peak_reserved_mib = max(
            session_peak_reserved_mib, torch.cuda.max_memory_reserved(device) / 2**20
        )
        gpu_name = torch.cuda.get_device_name(device)
        gpu_capability = ".".join(map(str, torch.cuda.get_device_capability(device)))
    else:
        gpu_name = "cpu"
        gpu_capability = "n/a"

    session_wall_seconds = time.perf_counter() - wall_start
    timing["total_wall_seconds"] += session_wall_seconds

    timing_keys = (
        "init_seconds",
        "first_step_seconds",
        "steps_sum_seconds",
        "steady_steps_seconds",
        "validation_seconds",
        "checkpoint_seconds",
        "total_wall_seconds",
    )
    total_tokens = total_steps * tokens_per_batch
    steady_tokens = max(0, total_steps - 1) * tokens_per_batch
    summary = {
        "config_path": str(config_path),
        "config_sha256": sha256(config_path) if Path(config_path).is_file() else None,
        "corpus_npz_sha256": sha256(data_path) if data_path.is_file() else None,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path) if checkpoint_path.is_file() else None,
        "log_path": str(log_path),
        "expert_log_path": str(expert_log_path) if use_moe else None,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_capability": gpu_capability,
            "precision": precision,
        },
        "parameters": {
            "total": parameter_count,
            "active_per_token": active_parameter_count,
        },
        "budget": {
            "seed": training_config["seed"],
            "batch_size": batch_size,
            "context_length": context_length,
            "total_steps": total_steps,
            "total_tokens": total_tokens,
            "amp_skipped_steps": amp_skipped_total,
        },
        "timing_seconds": {k: round(float(timing[k]), 4) for k in timing_keys},
        "throughput_tokens_per_s": {
            "mean_step_rate": round(step_rate_sum / max(1, step_rate_count), 2),
            "aggregate_all_steps": round(total_tokens / max(timing["steps_sum_seconds"], 1e-9), 2),
            "aggregate_after_step1": (
                round(steady_tokens / max(timing["steady_steps_seconds"], 1e-9), 2)
                if total_steps > 1
                else 0.0
            ),
            "tokens_over_total_wall": round(total_tokens / max(timing["total_wall_seconds"], 1e-9), 2),
        },
        "memory_mib": {
            "train_peak_allocated": round(train_peak_allocated_mib, 2),
            "train_peak_reserved": round(train_peak_reserved_mib, 2),
            "session_peak_allocated": round(session_peak_allocated_mib, 2),
            "session_peak_reserved": round(session_peak_reserved_mib, 2),
        },
        "final_validation": last_validation_metrics,
        "source_sha256": _collect_source_hashes(),
    }
    summary_path = log_path.with_name(f"{log_path.stem}_run_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(
        f"Resumo salvo em {summary_path} | wall_total={timing['total_wall_seconds']:.1f}s "
        f"(init={timing['init_seconds']:.1f}s, passo1={timing['first_step_seconds']:.1f}s, "
        f"passos={timing['steps_sum_seconds']:.1f}s, val={timing['validation_seconds']:.1f}s, "
        f"ckpt={timing['checkpoint_seconds']:.1f}s)",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Treina GPT-2 (vanilla, MoE ou RMSNorm+SwiGLU) a partir de um JSON.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--device", default=None, help="Sobrescreve training.device do JSON (ex.: cuda, cpu, auto).")
    parser.add_argument("--resume", action="store_true", help="Retoma automaticamente do checkpoint definido no JSON.")
    parser.add_argument("--max-steps", type=int, default=None, help="Sobrescreve training.max_steps (ex.: ensaio curto).")
    parser.add_argument("--log-path", type=Path, default=None, help="Sobrescreve paths.log (evita sobrescrever logs congelados).")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Sobrescreve paths.checkpoint (evita sobrescrever checkpoints congelados).")
    args = parser.parse_args()
    train(
        args.config,
        device_override=args.device,
        resume_override=args.resume,
        max_steps_override=args.max_steps,
        log_path_override=args.log_path,
        checkpoint_path_override=args.checkpoint_path,
    )


if __name__ == "__main__":
    main()
