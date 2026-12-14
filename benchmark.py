"""Benchmark antes e depois das 4 otimizações obrigatórias (tokens/s e memória de pico).

Legenda de otimizações:
  [OPT-1: AMP]     Precisão mista (torch.autocast + GradScaler)
  [OPT-2: FLASH]   FlashAttention / SDPA (em gpt.py)
  [OPT-3: FUSED]   AdamW fundido em poucos kernels CUDA (fused=True)
  [OPT-4: COMPILE] Compilação do grafo em kernels Triton (torch.compile)
"""

import argparse
import copy
import csv
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from data import training_loader
from evaluate import resolve_device
from gpt import GPTModel
from train import make_optimizer_and_lr_controller, resolve_precision


CONFIG_PATH = Path("configs/vanilla.json")
OUTPUT_CSV_PATH = Path("logs/benchmark_pipeline.csv")
WARMUP_STEPS = 15
MEASURE_STEPS = 200

BENCHMARK_FIELDS = (
    "stage_id",
    "description",
    "device",
    "gpu_name",
    "precision",
    "batch_size",
    "parameter_count",
    "warmup_steps",
    "measure_steps",
    "warmup_seconds",
    "measure_seconds",
    "tokens_per_second",
    "speedup_vs_baseline",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "final_loss",
    "status",
    "notes",
)


def build_benchmark_stages(base_config, mixed_precision_name):
    """Monta a comparação Antes -> Depois ligando cumulativamente as 4 otimizações."""
    current_model = copy.deepcopy(base_config["model"])
    current_training = copy.deepcopy(base_config["training"])

    # Zera as 4 otimizações para medir o "antes" (baseline puro em FP32)
    current_model["use_flash_attention"] = False
    current_training["use_fused_adamw"] = False
    current_training["use_compile"] = False
    current_precision = "fp32"

    stages = []

    def add_stage(stage_id, description, note=""):
        stages.append({
            "stage_id": stage_id,
            "description": description,
            "model_config": copy.deepcopy(current_model),
            "training_config": copy.deepcopy(current_training),
            "precision": current_precision,
            "note": note,
        })

    add_stage("00_antes_fp32", "Antes das otimizações (FP32, atenção manual, AdamW padrão)")

    # [OPT-1: AMP] Precisão mista (fp16 + GradScaler na T4 / bf16 em Ampere+)
    current_precision = mixed_precision_name
    precision_label = "bf16" if mixed_precision_name == "bf16" else "fp16 + GradScaler"
    add_stage("01_precisao_mista", f"+ Otimização 1/4: Precisão mista ({precision_label})")

    # [OPT-2: FLASH] FlashAttention via scaled_dot_product_attention (em gpt.py)
    current_model["use_flash_attention"] = True
    add_stage("02_flash_attention", "+ Otimização 2/4: FlashAttention (scaled_dot_product_attention)")

    # [OPT-3: FUSED] AdamW fundido (fused=True)
    current_training["use_fused_adamw"] = True
    add_stage("03_fused_adamw", "+ Otimização 3/4: AdamW(fused=True)")

    # [OPT-4: COMPILE] Compilação do grafo com torch.compile
    current_training["use_compile"] = True
    add_stage("04_depois_compile", "+ Otimização 4/4: torch.compile (Depois: pipeline completo)")

    return stages


def cleanup_memory(using_cuda, used_compile):
    """Libera tensores, cache CUDA e grafos compilados entre estágios do benchmark."""
    if used_compile and hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    gc.collect()
    if using_cuda:
        torch.cuda.empty_cache()


def run_single_stage(stage, train_tokens, device, warmup_steps, measure_steps):
    """Executa aquecimento + passos medidos para um estágio e devolve as métricas."""
    using_cuda = device.type == "cuda"
    model_config = stage["model_config"]
    training_config = stage["training_config"]
    precision = stage["precision"] if using_cuda else "fp32"
    batch_size = training_config["batch_size"]
    context_length = model_config["context_length"]
    notes = [stage["note"]] if stage["note"] else []

    if stage["stage_id"] == "01_precisao_mista" and using_cuda and precision == "fp16":
        notes.append("T4 sem bf16 nativo; usando fp16 com GradScaler")

    # [OPT-3: FUSED] Só liga AdamW fundido em CUDA
    use_fused_adamw = training_config["use_fused_adamw"] and using_cuda
    # [OPT-4: COMPILE] Só liga torch.compile em CUDA
    use_compile = training_config["use_compile"] and using_cuda

    total_stage_steps = warmup_steps + measure_steps
    loader, epoch_steps = training_loader(
        train_tokens,
        context_length,
        batch_size,
        training_config["seed"],
        first_step=0,
    )
    if total_stage_steps > epoch_steps:
        raise ValueError(
            f"Passos pedidos ({total_stage_steps}) excedem os batches da época ({epoch_steps})."
        )

    torch.manual_seed(training_config["seed"])
    # [OPT-4: COMPILE] Mantém raw_model separado do modelo compilado
    raw_model = GPTModel(model_config).to(device)
    model_parameters = tuple(raw_model.parameters())
    parameter_count = sum(parameter.numel() for parameter in model_parameters)
    adamw_weight_optimizer, learning_rate_controller = make_optimizer_and_lr_controller(
        raw_model,
        training_config,
        total_steps=epoch_steps,
        use_fused_adamw=use_fused_adamw,
    )
    # [OPT-1: AMP] GradScaler ativo apenas em fp16 e dtype do autocast
    grad_scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    # [OPT-4: COMPILE] Compila o grafo quando use_compile=True
    selected_model = torch.compile(raw_model) if use_compile else raw_model
    selected_model.train()

    batch_iterator = iter(loader)

    def run_training_step():
        input_ids, target_ids = next(batch_iterator)
        input_ids = input_ids.to(device=device, dtype=torch.long)
        target_ids = target_ids.to(device=device, dtype=torch.long)

        adamw_weight_optimizer.zero_grad(set_to_none=True)
        # [OPT-1: AMP] Forward e cross-entropy em 16 bits nos Tensor Cores
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=precision != "fp32"):
            # [OPT-4: COMPILE] Executa forward pelo modelo selecionado
            logits = selected_model(input_ids)
            loss = cross_entropy(logits.flatten(0, 1), target_ids.flatten())

        # [OPT-1: AMP] Escala a loss em fp16, desfaz antes do clipping e atualiza pesos via GradScaler
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(adamw_weight_optimizer)
        torch.nn.utils.clip_grad_norm_(
            model_parameters, training_config["max_grad_norm"]
        )
        grad_scaler.step(adamw_weight_optimizer)
        grad_scaler.update()
        learning_rate_controller.step()
        return loss

    # 1. Aquecimento: compila grafos (torch.compile) e aquece o alocador da GPU
    if using_cuda:
        torch.cuda.synchronize(device)
    warmup_start_time = time.perf_counter()
    last_loss = None
    for _ in range(warmup_steps):
        last_loss = run_training_step()
    if using_cuda:
        torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - warmup_start_time

    # 2. Janela medida: sem chamar .item() a cada passo para não forçar sync CPU-GPU
    if using_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    measure_start_time = time.perf_counter()
    for _ in range(measure_steps):
        last_loss = run_training_step()
    if using_cuda:
        torch.cuda.synchronize(device)
    measure_seconds = time.perf_counter() - measure_start_time

    measured_tokens = measure_steps * batch_size * context_length
    tokens_per_second = measured_tokens / measure_seconds
    peak_allocated_mib = torch.cuda.max_memory_allocated(device) / 2**20 if using_cuda else 0.0
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / 2**20 if using_cuda else 0.0
    final_loss_value = last_loss.item() if last_loss is not None else float("nan")

    del (
        batch_iterator,
        loader,
        selected_model,
        raw_model,
        model_parameters,
        adamw_weight_optimizer,
        learning_rate_controller,
        grad_scaler,
        last_loss,
    )
    cleanup_memory(using_cuda, use_compile)

    return {
        "precision": precision,
        "batch_size": batch_size,
        "parameter_count": parameter_count,
        "warmup_seconds": warmup_seconds,
        "measure_seconds": measure_seconds,
        "tokens_per_second": tokens_per_second,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "final_loss": final_loss_value,
        "notes": "; ".join(notes),
    }


def print_summary_table(results):
    """Imprime tabela resumida Antes -> Depois no terminal."""
    header = (
        f"{'Estágio':<22} {'Prec':>5} {'Tokens/s':>10} {'Ganho':>7} "
        f"{'Aloc MiB':>9} {'Res MiB':>9}  Descrição"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in results:
        if row["status"] == "ok":
            print(
                f"{row['stage_id']:<22} {row['precision']:>5} "
                f"{row['tokens_per_second']:>10.0f} {row['speedup_vs_baseline']:>6.2f}x "
                f"{row['peak_allocated_mib']:>9.1f} {row['peak_reserved_mib']:>9.1f}  "
                f"{row['description']}"
            )
        else:
            print(
                f"{row['stage_id']:<22} {row['precision']:>5} "
                f"{row['status'].upper():>10} {'-':>7} {'-':>9} {'-':>9}  {row['notes']}"
            )


def run_benchmark(
    config_path=CONFIG_PATH,
    output_path=OUTPUT_CSV_PATH,
    device_name=None,
    batch_size=None,
    warmup_steps=WARMUP_STEPS,
    measure_steps=MEASURE_STEPS,
):
    """Executa o benchmark cumulativo das 4 otimizações e salva o CSV."""
    base_config = json.loads(Path(config_path).read_text())
    if batch_size is not None:
        base_config["training"]["batch_size"] = batch_size

    resolved_device_name = base_config["training"]["device"] if device_name is None else device_name
    device = resolve_device(resolved_device_name)
    using_cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if using_cuda else "cpu"
    mixed_precision_name = resolve_precision("auto", device)

    data_path = Path(base_config["paths"]["data"])
    with np.load(data_path, allow_pickle=False) as corpus_archive:
        train_tokens = corpus_archive["train"]

    stages = build_benchmark_stages(base_config, mixed_precision_name)

    print(
        f"Benchmark Antes vs Depois | {device} ({gpu_name}) | PyTorch {torch.__version__} | "
        f"batch={base_config['training']['batch_size']} | "
        f"warmup={warmup_steps}, medição={measure_steps} passos",
        flush=True,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    baseline_tokens_per_second = None

    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, BENCHMARK_FIELDS)
        writer.writeheader()

        for stage in stages:
            print(f"\n[{stage['stage_id']}] {stage['description']}...", flush=True)
            try:
                metrics = run_single_stage(
                    stage=stage,
                    train_tokens=train_tokens,
                    device=device,
                    warmup_steps=warmup_steps,
                    measure_steps=measure_steps,
                )
                if baseline_tokens_per_second is None:
                    baseline_tokens_per_second = metrics["tokens_per_second"]
                speedup = metrics["tokens_per_second"] / baseline_tokens_per_second
                row = {
                    "stage_id": stage["stage_id"],
                    "description": stage["description"],
                    "device": str(device),
                    "gpu_name": gpu_name,
                    "precision": metrics["precision"],
                    "batch_size": metrics["batch_size"],
                    "parameter_count": metrics["parameter_count"],
                    "warmup_steps": warmup_steps,
                    "measure_steps": measure_steps,
                    "warmup_seconds": round(metrics["warmup_seconds"], 3),
                    "measure_seconds": round(metrics["measure_seconds"], 3),
                    "tokens_per_second": round(metrics["tokens_per_second"], 1),
                    "speedup_vs_baseline": round(speedup, 3),
                    "peak_allocated_mib": round(metrics["peak_allocated_mib"], 2),
                    "peak_reserved_mib": round(metrics["peak_reserved_mib"], 2),
                    "final_loss": round(metrics["final_loss"], 4),
                    "status": "ok",
                    "notes": metrics["notes"],
                }
                print(
                    f"  -> {row['tokens_per_second']:.0f} tok/s ({row['speedup_vs_baseline']:.2f}x) | "
                    f"alocado {row['peak_allocated_mib']:.1f} MiB | reservado {row['peak_reserved_mib']:.1f} MiB",
                    flush=True,
                )
            except Exception as error:
                cleanup_memory(using_cuda, stage["training_config"]["use_compile"])
                row = {
                    "stage_id": stage["stage_id"],
                    "description": stage["description"],
                    "device": str(device),
                    "gpu_name": gpu_name,
                    "precision": stage["precision"],
                    "batch_size": stage["training_config"]["batch_size"],
                    "parameter_count": "",
                    "warmup_steps": warmup_steps,
                    "measure_steps": measure_steps,
                    "warmup_seconds": "",
                    "measure_seconds": "",
                    "tokens_per_second": "",
                    "speedup_vs_baseline": "",
                    "peak_allocated_mib": "",
                    "peak_reserved_mib": "",
                    "final_loss": "",
                    "status": "error",
                    "notes": f"{type(error).__name__}: {error}",
                }
                print(f"  -> ERRO: {row['notes']}", flush=True)

            writer.writerow(row)
            csv_file.flush()
            results.append(row)

    print_summary_table(results)
    print(f"\nCSV salvo em: {output_path.resolve()}")
    failed = [r["stage_id"] for r in results if r["status"] != "ok"]
    if failed:
        raise RuntimeError(f"Benchmark falhou nos estágios: {', '.join(failed)}")
    return results


def _collect_sdpa_cuda_ops(prof):
    cuda_ops = []
    for evt in prof.key_averages():
        name_low = evt.key.lower()
        if any(tok in name_low for tok in ("flash", "efficient", "fmha", "cutlass", "sdpa", "attention", "softmax", "gemm")):
            cuda_ops.append({
                "name": evt.key,
                "count": int(evt.count),
                "cuda_time_us": round(float(getattr(evt, "device_time_total", getattr(evt, "cuda_time_total", 0.0))), 2),
            })
    return cuda_ops


def probe_sdpa_backends(device_name="auto", output_path=None, config_path=CONFIG_PATH):
    """Testa backends SDPA e perfila os kernels CUDA reais nas condições de treino e avaliação."""
    device = resolve_device(device_name)
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gpu_capability": (
            ".".join(map(str, torch.cuda.get_device_capability(device)))
            if device.type == "cuda"
            else "n/a"
        ),
        "modes": {},
    }
    if device.type != "cuda":
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return report

    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    def _run_forced_probe(batch_size, dtype, dropout_p, run_backward):
        torch.manual_seed(123)
        q = torch.randn(batch_size, 4, 256, 64, device=device, dtype=dtype, requires_grad=run_backward)
        k = torch.randn(batch_size, 4, 256, 64, device=device, dtype=dtype, requires_grad=run_backward)
        v = torch.randn(batch_size, 4, 256, 64, device=device, dtype=dtype, requires_grad=run_backward)
        backends_status = {}
        for bname, backend in (
            ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
            ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
            ("MATH", SDPBackend.MATH),
        ):
            try:
                with sdpa_kernel(backend):
                    if run_backward:
                        out = scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
                        out.sum().backward()
                    else:
                        with torch.inference_mode():
                            _ = scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
                torch.cuda.synchronize(device)
                q.grad = k.grad = v.grad = None
                backends_status[bname] = "ok"
            except Exception as err:
                q.grad = k.grad = v.grad = None
                backends_status[bname] = f"unavailable ({type(err).__name__}: {err})"
        return q, k, v, backends_status

    # 1) Treino eager (batch=16, FP16, dropout=0.1, forward + backward)
    q, k, v, forced_train = _run_forced_probe(16, torch.float16, 0.1, run_backward=True)
    for _ in range(3):
        out = scaled_dot_product_attention(q, k, v, dropout_p=0.1, is_causal=True)
        out.sum().backward()
        q.grad = k.grad = v.grad = None
    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        out = scaled_dot_product_attention(q, k, v, dropout_p=0.1, is_causal=True)
        out.sum().backward()
        torch.cuda.synchronize(device)
    q.grad = k.grad = v.grad = None
    report["modes"]["train_fp16_eager"] = {
        "batch_size": 16,
        "dtype": "float16",
        "dropout_p": 0.1,
        "backward": True,
        "compiled": False,
        "forced_backends": forced_train,
        "default_profiled_cuda_ops": _collect_sdpa_cuda_ops(prof),
    }

    # 2) Treino real com GPTModel compilado sob autocast FP16 (batch=16, dropout=0.1, forward + backward)
    base_cfg = json.loads(Path(config_path).read_text())
    model_cfg = copy.deepcopy(base_cfg["model"])
    model_cfg["use_flash_attention"] = True
    torch.manual_seed(123)
    raw_model = GPTModel(model_cfg).to(device)
    compiled_model = torch.compile(raw_model)
    compiled_model.train()
    sample_x = torch.randint(0, model_cfg["vocab_size"], (16, 256), device=device)
    for _ in range(3):
        compiled_model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = compiled_model(sample_x)
            logits.float().mean().backward()
    torch.cuda.synchronize(device)
    compiled_model.zero_grad(set_to_none=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_comp:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = compiled_model(sample_x)
            logits.float().mean().backward()
        torch.cuda.synchronize(device)
    report["modes"]["train_fp16_compiled_model"] = {
        "batch_size": 16,
        "dtype": "autocast_float16",
        "dropout_p": model_cfg["dropout_rate"],
        "backward": True,
        "compiled": True,
        "default_profiled_cuda_ops": _collect_sdpa_cuda_ops(prof_comp),
    }
    del compiled_model, sample_x
    cleanup_memory(using_cuda=True, used_compile=True)

    # 3) Avaliação real (batch=8, FP32, dropout=0.0, inference_mode, forward apenas — igual evaluate.py)
    q_ev, k_ev, v_ev, forced_eval = _run_forced_probe(8, torch.float32, 0.0, run_backward=False)
    raw_model.eval()
    eval_x = torch.randint(0, model_cfg["vocab_size"], (8, 256), device=device)
    with torch.inference_mode():
        for _ in range(3):
            _ = raw_model(eval_x)
        torch.cuda.synchronize(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_eval:
            _ = raw_model(eval_x)
            torch.cuda.synchronize(device)
    report["modes"]["eval_fp32_inference_model"] = {
        "batch_size": 8,
        "dtype": "float32",
        "dropout_p": 0.0,
        "backward": False,
        "compiled": False,
        "inference_mode": True,
        "forced_backends": forced_eval,
        "default_profiled_cuda_ops": _collect_sdpa_cuda_ops(prof_eval),
    }
    del raw_model, eval_x, q, k, v, q_ev, k_ev, v_ev
    cleanup_memory(using_cuda=True, used_compile=False)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Benchmark cumulativo das 4 otimizações de GPU + sonda SDPA.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--measure-steps", type=int, default=MEASURE_STEPS)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV_PATH)
    parser.add_argument("--probe-sdpa-only", action="store_true", help="Executa apenas a sonda isolada de backend SDPA.")
    parser.add_argument("--probe-output", type=Path, default=Path("logs/sdpa_backend_probe.json"))
    args = parser.parse_args()

    if args.probe_sdpa_only:
        probe_sdpa_backends(device_name=args.device, output_path=args.probe_output, config_path=args.config)
        return

    run_benchmark(
        config_path=args.config,
        output_path=args.output,
        device_name=args.device,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
    )


if __name__ == "__main__":
    main()
