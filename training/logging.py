"""Escrita e alinhamento dos CSVs de treino e especialistas."""

import csv
import torch

CSV_FIELDS = (
    "step",
    "tokens_seen",
    "train_loss",
    "val_loss",
    "val_perplexity",
    "val_bpb",
    "learning_rate",
    "step_duration_seconds",
    "tokens_per_s",
    "cuda_peak_mib",
    "total_training_seconds",
    # [OPT-1: AMP] Registra no CSV se o GradScaler pulou o passo por Inf/NaN em fp16
    "amp_skipped_step",
    # [MOE] Métricas de balanceamento dos especialistas (vazias no vanilla)
    "aux_loss",
    "expert_load_min",
    "expert_load_max",
)


def prepare_log(log_path, completed_steps):
    """Cria o CSV do zero ou remove linhas sobrando após o último checkpoint em caso de queda."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if completed_steps == 0 or not log_path.exists():
        with log_path.open("w", newline="") as log_file:
            csv.DictWriter(log_file, CSV_FIELDS).writeheader()
        return

    with log_path.open(newline="") as log_file:
        valid_rows = [row for row in csv.DictReader(log_file) if int(row["step"]) <= completed_steps]
    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(log_file, CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(valid_rows)


def prepare_expert_log(expert_log_path, num_experts, completed_steps):
    """Cria ou alinha o CSV de utilização por especialista e por camada (usado só em MoE)."""
    fields = ("step", "tokens_seen", "layer", "aux_loss") + tuple(
        f"expert_{index}" for index in range(num_experts)
    )
    expert_log_path.parent.mkdir(parents=True, exist_ok=True)
    if completed_steps == 0 or not expert_log_path.exists():
        with expert_log_path.open("w", newline="") as log_file:
            csv.DictWriter(log_file, fields).writeheader()
        return fields

    with expert_log_path.open(newline="") as log_file:
        valid_rows = [row for row in csv.DictReader(log_file) if int(row["step"]) <= completed_steps]
    with expert_log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fields)
        writer.writeheader()
        writer.writerows(valid_rows)
    return fields


def write_expert_utilization_rows(writer, step, tokens_seen, aux_loss_value, expert_loads):
    """Escreve as frações de cada especialista em cada camada em um DictWriter já aberto."""
    loads_matrix = expert_loads.detach().cpu().tolist()
    for layer_index, layer_loads in enumerate(loads_matrix):
        row = {
            "step": step,
            "tokens_seen": tokens_seen,
            "layer": layer_index,
            "aux_loss": round(aux_loss_value, 6),
        }
        for expert_index, fraction in enumerate(layer_loads):
            row[f"expert_{expert_index}"] = round(fraction, 6)
        writer.writerow(row)


def log_expert_utilization(expert_log_path, fields, step, tokens_seen, aux_loss_value, expert_loads):
    """Registra a fração de tokens de cada especialista em cada camada (wrapper conveniente)."""
    with expert_log_path.open("a", newline="") as log_file:
        writer = csv.DictWriter(log_file, fields)
        write_expert_utilization_rows(writer, step, tokens_seen, aux_loss_value, expert_loads)


def log_training_step(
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
    aux_loss_value="",
    expert_load_min="",
    expert_load_max="",
    cuda_peak_mib=None,
):
    """Registra uma linha de métricas do passo atual no CSV."""
    if not using_cuda:
        peak_memory_mib = ""
    elif cuda_peak_mib is not None:
        peak_memory_mib = cuda_peak_mib
    else:
        peak_memory_mib = torch.cuda.max_memory_allocated(device) / 2**20
    csv_writer.writerow({
        "step": step,
        "tokens_seen": step * tokens_per_batch,
        "train_loss": train_loss_value,
        "val_loss": validation_metrics.get("loss"),
        "val_perplexity": validation_metrics.get("perplexity"),
        "val_bpb": validation_metrics.get("bpb"),
        "learning_rate": current_learning_rate,
        "step_duration_seconds": round(step_duration_seconds, 6),
        "tokens_per_s": tokens_per_batch / step_duration_seconds,
        "cuda_peak_mib": peak_memory_mib,
        "total_training_seconds": total_training_seconds,
        # [OPT-1: AMP] Registra se houve pulo de passo por overflow no fp16
        "amp_skipped_step": amp_skipped_step,
        # [MOE] Métricas de balanceamento (vazias no vanilla)
        "aux_loss": aux_loss_value,
        "expert_load_min": expert_load_min,
        "expert_load_max": expert_load_max,
    })
    log_file.flush()
