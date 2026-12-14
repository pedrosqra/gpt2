"""Carregamento e salvamento atômico de checkpoints (com estados de RNG para retomada fiel)."""

import torch


def _default_timing_state():
    return {
        "init_seconds": 0.0,
        "first_step_seconds": 0.0,
        "steps_sum_seconds": 0.0,
        "steady_steps_seconds": 0.0,
        "validation_seconds": 0.0,
        "checkpoint_seconds": 0.0,
        "total_wall_seconds": 0.0,
        "step_rate_sum": 0.0,
        "step_rate_count": 0,
        "amp_skipped_steps": 0,
        "train_peak_allocated_mib": 0.0,
        "train_peak_reserved_mib": 0.0,
        "session_peak_allocated_mib": 0.0,
        "session_peak_reserved_mib": 0.0,
    }


def load_checkpoint_if_needed(
    checkpoint_path,
    resume,
    model,
    adamw_weight_optimizer,
    learning_rate_controller,
    grad_scaler,
    device=None,
):
    """Restaura estado salvo se resume=True e existir checkpoint, senão começa do zero."""
    if not resume or not checkpoint_path.exists():
        return 0, 0.0, _default_timing_state()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    adamw_weight_optimizer.load_state_dict(checkpoint["optimizer"])
    learning_rate_controller.load_state_dict(checkpoint["scheduler"])
    # [OPT-1: AMP] Restaura o fator de escala dinâmico do GradScaler salvo no checkpoint
    if "scaler" in checkpoint:
        grad_scaler.load_state_dict(checkpoint["scaler"])
    # Restaura geradores aleatórios (CPU e CUDA) para continuidade fiel do dropout na retomada
    if "rng_state_cpu" in checkpoint:
        torch.set_rng_state(checkpoint["rng_state_cpu"])
    if device is not None and device.type == "cuda" and "rng_state_cuda" in checkpoint and checkpoint["rng_state_cuda"] is not None:
        torch.cuda.set_rng_state(checkpoint["rng_state_cuda"], device)

    timing = _default_timing_state()
    if "timing_state" in checkpoint and isinstance(checkpoint["timing_state"], dict):
        timing.update(checkpoint["timing_state"])
    return checkpoint["step"], checkpoint["total_training_seconds"], timing


def save_checkpoint_if_needed(
    step,
    total_steps,
    checkpoint_interval,
    checkpoint_path,
    config,
    model,
    adamw_weight_optimizer,
    learning_rate_controller,
    total_training_seconds,
    grad_scaler,
    device=None,
    timing_state=None,
):
    """Grava checkpoint de forma atômica a cada checkpoint_interval passos e no passo final."""
    if step % checkpoint_interval != 0 and step != total_steps:
        return False
    # Salva via arquivo temporário para não corromper o checkpoint se a sessão cair no meio.
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(".tmp")
    rng_cuda = (
        torch.cuda.get_rng_state(device).cpu()
        if device is not None and device.type == "cuda"
        else None
    )
    payload = {
        "config": config,
        "model": model.state_dict(),
        "optimizer": adamw_weight_optimizer.state_dict(),
        "scheduler": learning_rate_controller.state_dict(),
        "step": step,
        "total_training_seconds": total_training_seconds,
        # [OPT-1: AMP] Salva o estado do GradScaler (dicionário puro compatível com weights_only=True)
        "scaler": grad_scaler.state_dict(),
        # Estados dos geradores aleatórios (ByteTensor puro, compatível com weights_only=True)
        "rng_state_cpu": torch.get_rng_state(),
        "rng_state_cuda": rng_cuda,
        "timing_state": timing_state if timing_state is not None else _default_timing_state(),
    }
    torch.save(payload, temporary_path)
    temporary_path.replace(checkpoint_path)
    print(f"Checkpoint salvo no passo {step} em {checkpoint_path}", flush=True)
    return True
