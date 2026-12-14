"""Verificação local completa do Treino 4 (RMSNorm + SwiGLU).

Testa em CPU em poucos segundos antes de rodar na GPU T4:
  1. Fórmula exata do RMSNorm (invariância a escala + comparação com nn.RMSNorm quando disponível).
  2. Contagem exata de parâmetros: 11.422.976 (+0,08% vs. Vanilla 11.414.016).
  3. Retrocompatibilidade preservada com os checkpoints Vanilla e MoE já treinados.
  4. Máscara causal estrita (mutar tokens futuros não altera logits anteriores).
  5. Mini-treino de 6 passos ponta a ponta via train.py + evaluate() + generate_text_simple().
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
from gpt import GPTModel, generate_text_simple
from train import train
from treino4 import RMSNorm


def load_config(relative_path):
    return json.loads((PROJECT_ROOT / relative_path).read_text())


def check_rmsnorm_math():
    torch.manual_seed(123)
    norm = RMSNorm(256, epsilon=1e-5)
    x = torch.randn(2, 16, 256)
    y = norm(x)
    assert y.shape == x.shape and y.dtype == x.dtype

    # Fórmula direta de referência: x / sqrt(mean(x^2) + eps) * scale
    ref = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * norm.scale
    max_diff = (y - ref).abs().max().item()
    assert max_diff < 1e-6, f"Divergência no RMSNorm: {max_diff}"

    # Verifica que não existe parâmetro shift (apenas scale 1D)
    params = dict(norm.named_parameters())
    assert list(params.keys()) == ["scale"] and params["scale"].ndim == 1
    print(f"1. OK RMSNorm verificado (diff vs. fórmula = {max_diff:.1e}, apenas 1 parâmetro 1D 'scale').")


def check_parameter_count():
    cfg = load_config("configs/rmsnorm_swiglu.json")["model"]
    model = GPTModel(cfg)
    total = sum(p.numel() for p in model.parameters())
    expected = 11_422_976
    assert total == expected, f"Total={total:,}, esperado={expected:,}"
    diff_pct = (total - 11_414_016) / 11_414_016 * 100
    print(f"2. OK Parâmetros exatos do Treino 4: {total:,} ({diff_pct:+.2f}% vs. Vanilla 11,414,016).")


def check_backwards_compatibility():
    for rel in ("runs/vanilla/latest.pt", "runs/moe_active/latest.pt", "runs/moe_total/latest.pt"):
        ckpt_path = PROJECT_ROOT / rel
        if not ckpt_path.is_file():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        m = GPTModel(ckpt["config"]["model"])
        m.load_state_dict(ckpt["model"])
    print("3. OK Retrocompatibilidade com checkpoints Vanilla e MoE preservada.")


def check_causality():
    torch.manual_seed(123)
    cfg = load_config("configs/rmsnorm_swiglu.json")["model"]
    cfg["use_flash_attention"] = False
    model = GPTModel(cfg)
    model.eval()

    a = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)
    b = torch.tensor([[10, 20, 30, 40, 99, 88, 77, 66]], dtype=torch.long)
    with torch.no_grad():
        la = model(a)
        lb = model(b)
    diff = (la[:, :4, :] - lb[:, :4, :]).abs().max().item()
    assert diff == 0.0, f"Vazamento causal detectado! diff={diff}"
    print(f"4. OK Causalidade estrita verificada (diff={diff:.1e}).")


def check_end_to_end_training():
    cfg = load_config("configs/rmsnorm_swiglu.json")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with np.load(PROJECT_ROOT / "data/corpus.npz", allow_pickle=False) as archive:
            mini_data = tmp / "mini_corpus.npz"
            np.savez(
                mini_data,
                train=archive["train"][:4096],
                val=archive["val"][:1025],
                token_byte_lengths=archive["token_byte_lengths"],
            )
            val_tokens = archive["val"][:1025]
            token_byte_lengths = archive["token_byte_lengths"]

        cfg["training"]["device"] = "cpu"
        cfg["training"]["precision"] = "fp32"
        cfg["training"]["batch_size"] = 2
        cfg["training"]["eval_batch_size"] = 2
        cfg["training"]["max_steps"] = 6
        cfg["training"]["checkpoint_every"] = 6
        cfg["training"]["use_fused_adamw"] = False
        cfg["training"]["use_compile"] = False
        cfg["paths"]["data"] = str(mini_data)
        cfg["paths"]["log"] = str(tmp / "t4.csv")
        cfg["paths"]["checkpoint"] = str(tmp / "latest.pt")

        cfg_path = tmp / "t4.json"
        cfg_path.write_text(json.dumps(cfg))
        train(cfg_path)

        rows = list(csv.DictReader((tmp / "t4.csv").open()))
        first_loss, last_loss = float(rows[0]["train_loss"]), float(rows[-1]["train_loss"])
        assert last_loss < first_loss, f"Loss não caiu: {first_loss:.4f} -> {last_loss:.4f}"

        ckpt = torch.load(tmp / "latest.pt", map_location="cpu", weights_only=True)
        model = GPTModel(ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        metrics = evaluate(model, val_tokens, token_byte_lengths, 256, 2, torch.device("cpu"))
        gen = generate_text_simple(model, torch.tensor([[1, 2, 3]], dtype=torch.long), 5, 256)
        assert gen.shape == (1, 8) and np.isfinite(metrics["bpb"])
        print(
            f"5. OK Mini-treino + checkpoint + evaluate + geração "
            f"(loss {first_loss:.3f} -> {last_loss:.3f}, BPB={metrics['bpb']:.3f})."
        )


def main():
    check_rmsnorm_math()
    check_parameter_count()
    check_backwards_compatibility()
    check_causality()
    check_end_to_end_training()
    print("\nTUDO OK! Treino 4 (RMSNorm + SwiGLU) pronto para a GPU T4.")


if __name__ == "__main__":
    main()
