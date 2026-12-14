"""Verificação local completa do protocolo experimental antes da execução em GPU.

Valida:
  1. Retomada numérica exata com dropout=0.1: 12 passos contínuos vs. 6 + resume -> 12
     (pesos, losses, learning rates e estados do otimizador com diff == 0.0).
  2. Projeção do roteador MoE integralmente em FP32 dentro de torch.autocast (via hook).
  3. Registro de todos os 8 especialistas x 4 camadas em todos os passos + run_summary.json.
  4. Erro explicativo (ValueError) em evaluate() para texto menor que 1 janela completa.
"""

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate import evaluate
from gpt import GPTModel
from moe import MoEFeedForward
from train import train


def make_mini_corpus(tmp_dir):
    with np.load(PROJECT_ROOT / "data/corpus.npz", allow_pickle=False) as archive:
        mini_path = tmp_dir / "mini_corpus.npz"
        np.savez(
            mini_path,
            train=archive["train"][:10000],
            val=archive["val"][:1025],
            token_byte_lengths=archive["token_byte_lengths"],
        )
    return mini_path


def check_exact_resume_with_dropout():
    base_cfg = json.loads((PROJECT_ROOT / "configs/vanilla.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mini_data = make_mini_corpus(tmp)

        def build_cfg(log_name, ckpt_name, ckpt_every, resume):
            cfg = json.loads(json.dumps(base_cfg))
            cfg["model"]["dropout_rate"] = 0.1
            cfg["training"]["device"] = "cpu"
            cfg["training"]["precision"] = "fp32"
            cfg["training"]["batch_size"] = 2
            cfg["training"]["eval_batch_size"] = 2
            cfg["training"]["max_steps"] = 12
            cfg["training"]["checkpoint_every"] = ckpt_every
            cfg["training"]["resume"] = resume
            cfg["training"]["use_fused_adamw"] = False
            cfg["training"]["use_compile"] = False
            cfg["paths"]["data"] = str(mini_data)
            cfg["paths"]["log"] = str(tmp / log_name)
            cfg["paths"]["checkpoint"] = str(tmp / ckpt_name)
            p = tmp / f"{log_name}.json"
            p.write_text(json.dumps(cfg))
            return p

        cfg_a = build_cfg("cont.csv", "cont.pt", ckpt_every=12, resume=False)
        train(cfg_a)

        cfg_b1 = build_cfg("res.csv", "res.pt", ckpt_every=6, resume=False)
        import train as train_mod
        import training.checkpoint as ckpt_mod

        orig_save = ckpt_mod.save_checkpoint_if_needed

        class SimulatedDisconnect(RuntimeError):
            pass

        def interrupt_after_step_6(*args, **kwargs):
            saved = orig_save(*args, **kwargs)
            if args[0] == 6:
                raise SimulatedDisconnect("Queda simulada após checkpoint do passo 6")
            return saved

        train_mod.save_checkpoint_if_needed = interrupt_after_step_6
        try:
            train(cfg_b1)
        except SimulatedDisconnect:
            pass
        finally:
            train_mod.save_checkpoint_if_needed = orig_save

        cfg_b2 = build_cfg("res.csv", "res.pt", ckpt_every=6, resume=True)
        train(cfg_b2)

        ckpt_a = torch.load(tmp / "cont.pt", map_location="cpu", weights_only=True)
        ckpt_b = torch.load(tmp / "res.pt", map_location="cpu", weights_only=True)

        max_weight_diff = max(
            (ckpt_a["model"][k] - ckpt_b["model"][k]).abs().max().item()
            for k in ckpt_a["model"]
        )
        assert max_weight_diff == 0.0, f"Pesos divergiram na retomada com dropout=0.1: {max_weight_diff}"

        max_opt_diff = 0.0
        for pid in ckpt_a["optimizer"]["state"]:
            for key in ("exp_avg", "exp_avg_sq"):
                d = (ckpt_a["optimizer"]["state"][pid][key] - ckpt_b["optimizer"]["state"][pid][key]).abs().max().item()
                max_opt_diff = max(max_opt_diff, d)
        assert max_opt_diff == 0.0, f"Otimizador divergiu na retomada: {max_opt_diff}"

        rows_a = list(csv.DictReader((tmp / "cont.csv").open()))
        rows_b = list(csv.DictReader((tmp / "res.csv").open()))
        assert len(rows_a) == len(rows_b) == 12
        max_loss_diff = max(abs(float(a["train_loss"]) - float(b["train_loss"])) for a, b in zip(rows_a, rows_b))
        max_lr_diff = max(abs(float(a["learning_rate"]) - float(b["learning_rate"])) for a, b in zip(rows_a, rows_b))
        assert max_loss_diff == 0.0 and max_lr_diff == 0.0

        # Confere acumulação de métricas no summary após resume (mean_step_rate sobre todos os 12 passos)
        summary_b = json.loads((tmp / "res_run_summary.json").read_text())
        csv_mean_rate = sum(float(r["tokens_per_s"]) for r in rows_b) / len(rows_b)
        assert abs(summary_b["throughput_tokens_per_s"]["mean_step_rate"] - csv_mean_rate) < 0.05, (
            f"mean_step_rate pós-resume divergente: {summary_b['throughput_tokens_per_s']['mean_step_rate']} vs {csv_mean_rate}"
        )
        assert ckpt_b["timing_state"]["step_rate_count"] == 12
        # Reexecutar treino já concluído não deve sobrescrever o summary original
        mtime_before = (tmp / "res_run_summary.json").stat().st_mtime_ns
        train(cfg_b2)
        assert (tmp / "res_run_summary.json").stat().st_mtime_ns == mtime_before

        print(
            f"1. OK Retomada numérica exata com dropout=0.1 (12 contínuos vs. 6+6): "
            f"weight_diff={max_weight_diff:.1e}, opt_diff={max_opt_diff:.1e}, loss_diff={max_loss_diff:.1e}, "
            f"step_rate_count={ckpt_b['timing_state']['step_rate_count']}."
        )


def check_router_fp32_under_autocast():
    cfg = json.loads((PROJECT_ROOT / "configs/moe_active.json").read_text())["model"]
    torch.manual_seed(123)
    moe = MoEFeedForward(cfg)
    observed = {}

    def hook(_mod, inp, out):
        observed["in_dtype"] = inp[0].dtype
        observed["out_dtype"] = out.dtype

    handle = moe.router.register_forward_hook(hook)
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out, aux_loss, _ = moe(x)
    handle.remove()

    assert observed["in_dtype"] == torch.float32
    assert observed["out_dtype"] == torch.float32
    assert aux_loss.dtype == torch.float32
    assert out.dtype == torch.bfloat16
    print(
        f"2. OK Projeção linear do roteador em FP32 sob autocast "
        f"(router in={observed['in_dtype']}, out={observed['out_dtype']}, aux={aux_loss.dtype}, moe_out={out.dtype})."
    )


def check_per_step_experts_and_summary():
    cfg = json.loads((PROJECT_ROOT / "configs/moe_total.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mini_data = make_mini_corpus(tmp)
        cfg["training"]["device"] = "cpu"
        cfg["training"]["precision"] = "fp32"
        cfg["training"]["batch_size"] = 2
        cfg["training"]["eval_batch_size"] = 2
        cfg["training"]["max_steps"] = 6
        cfg["training"]["checkpoint_every"] = 6
        cfg["training"]["use_fused_adamw"] = False
        cfg["training"]["use_compile"] = False
        cfg["paths"]["data"] = str(mini_data)
        cfg["paths"]["log"] = str(tmp / "moe_t.csv")
        cfg["paths"]["checkpoint"] = str(tmp / "moe_t.pt")
        cfg_path = tmp / "moe_t.json"
        cfg_path.write_text(json.dumps(cfg))

        summary = train(cfg_path)
        exp_rows = list(csv.DictReader((tmp / "moe_t_experts.csv").open()))
        assert len(exp_rows) == 6 * 4
        assert summary["timing_seconds"]["total_wall_seconds"] >= summary["timing_seconds"]["steps_sum_seconds"]
        assert summary["checkpoint_sha256"] and len(summary["source_sha256"]) >= 10
        assert (tmp / "moe_t_run_summary.json").is_file()
        print(
            f"3. OK Registro de especialistas em todos os passos (24 linhas = 6x4) e run_summary.json "
            f"(wall={summary['timing_seconds']['total_wall_seconds']:.2f}s, {len(summary['source_sha256'])} hashes-fonte)."
        )


def check_evaluate_short_text_guard():
    cfg = json.loads((PROJECT_ROOT / "configs/vanilla.json").read_text())["model"]
    model = GPTModel(cfg)
    short_tokens = np.arange(10, dtype=np.uint16)
    byte_lengths = np.ones(16000, dtype=np.uint16)
    raised = False
    try:
        evaluate(model, short_tokens, byte_lengths, 256, 2, torch.device("cpu"))
    except ValueError as err:
        raised = "Texto insuficiente" in str(err)
    assert raised, "evaluate() deveria lançar ValueError explicativo para texto < context_length + 1!"
    print("4. OK evaluate() lança ValueError explicativo para texto menor que 1 janela completa.")


def main():
    check_exact_resume_with_dropout()
    check_router_fp32_under_autocast()
    check_per_step_experts_and_summary()
    check_evaluate_short_text_guard()
    print("\nTUDO OK! Pipeline de treino e verificação validado localmente.")


if __name__ == "__main__":
    main()
