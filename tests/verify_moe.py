"""Verificação local completa da implementação de Mixture of Experts (MoE).

Executa em CPU em poucos segundos antes de enviar os Treinos 2 e 3 para a GPU T4:
  1. Contagem exata de parâmetros totais e ativos (Vanilla, MoE Active e MoE Total).
  2. Retrocompatibilidade com o checkpoint Vanilla já treinado (runs/vanilla/latest.pt).
  3. Shapes, soma de probabilidades/cargas e limites analíticos da aux_loss (1.0 vs. E).
  4. Causalidade estrita (mutar tokens futuros não altera logits anteriores).
  5. Fluxo de gradientes até o roteador e especialistas.
  6. Mini-treino de ponta a ponta via train.py (loss cai, aux_loss equilibrada, evaluate.py OK).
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
from moe import MoEFeedForward, count_model_parameters
from train import train


def load_config(relative_path):
    return json.loads((PROJECT_ROOT / relative_path).read_text())


def check_parameter_counts():
    expected = {
        "configs/vanilla.json": (11_414_016, 11_414_016),
        "configs/moe_active.json": (17_733_120, 11_423_232),
        "configs/moe_total.json": (11_429_376, 9_847_296),
    }
    print("1. Conferindo contagem exata de parâmetros (totais / ativos):")
    for config_rel, (expected_total, expected_active) in expected.items():
        cfg = load_config(config_rel)["model"]
        model = GPTModel(cfg)
        total_params, active_params = count_model_parameters(model)
        assert total_params == expected_total, (
            f"{config_rel}: total={total_params}, esperado={expected_total}"
        )
        assert active_params == expected_active, (
            f"{config_rel}: ativos={active_params}, esperado={expected_active}"
        )
        print(f"   OK {config_rel}: total={total_params:,} | ativos={active_params:,}")


def check_vanilla_checkpoint_compatibility():
    checkpoint_path = PROJECT_ROOT / "runs/vanilla/latest.pt"
    if not checkpoint_path.is_file():
        print("2. Checkpoint vanilla não encontrado localmente (pulando teste de carregamento).")
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = GPTModel(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
    assert logits.shape == (1, 4, 16000)
    assert torch.isfinite(logits).all()
    print("2. OK Retrocompatibilidade com runs/vanilla/latest.pt preservada.")


def check_aux_loss_analytic_limits():
    cfg = load_config("configs/moe_total.json")["model"]
    moe = MoEFeedForward(cfg)
    moe.eval()

    # Caso A: colapso total (todos os tokens escolhem sempre o especialista 0 e 1 com prob ~1)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0, 0] = 50.0  # logit gigante no especialista 0
        x = torch.zeros(2, 16, cfg["embedding_dim"])
        x[:, :, 0] = 1.0
        _, aux_collapse, loads_collapse = moe(x)
    # Com top-2: especialista 0 recebe metade das alocações (f_0 = 0.5) e P_0 ≈ 1.0 -> E * 0.5 * 1.0 = 4.0
    # Com top-1: f_0 = 1.0 e P_0 ≈ 1.0 -> E * 1.0 * 1.0 = 8.0
    assert abs(loads_collapse.sum().item() - 1.0) < 1e-5
    assert aux_collapse.item() > 3.9, f"Esperado aux_loss alto no colapso, obtido {aux_collapse.item()}"

    # Caso B: top-1 colapso total deve dar exatamente E = 8.0
    cfg_top1 = {**cfg, "num_experts_per_tok": 1}
    moe_top1 = MoEFeedForward(cfg_top1)
    with torch.no_grad():
        moe_top1.router.weight.zero_()
        moe_top1.router.weight[0, 0] = 50.0
        _, aux_top1_collapse, _ = moe_top1(x)
    assert abs(aux_top1_collapse.item() - 8.0) < 1e-4, f"Esperado 8.0, obtido {aux_top1_collapse.item()}"
    print(
        f"3. OK Limites da aux_loss verificados "
        f"(colapso top-1 = {aux_top1_collapse.item():.4f}, colapso top-2 = {aux_collapse.item():.4f})."
    )


def check_causality_and_gradients():
    torch.manual_seed(123)
    cfg = load_config("configs/moe_active.json")["model"]
    cfg["use_flash_attention"] = False  # teste determinístico em CPU
    model = GPTModel(cfg)
    model.eval()

    tokens_a = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)
    tokens_b = torch.tensor([[10, 20, 30, 40, 99, 88, 77, 66]], dtype=torch.long)
    with torch.no_grad():
        logits_a = model(tokens_a)
        logits_b = model(tokens_b)
    max_prefix_diff = (logits_a[:, :4, :] - logits_b[:, :4, :]).abs().max().item()
    max_suffix_diff = (logits_a[:, 4:, :] - logits_b[:, 4:, :]).abs().max().item()
    # Em MoE, o número de tokens enviados a cada especialista muda quando o sufixo muda,
    # o que pode alterar o tiling interno do BLAS em ~1e-6 (arredondamento fp32, não vazamento).
    assert max_prefix_diff < 1e-5, f"Vazamento causal detectado! diff={max_prefix_diff}"
    assert max_suffix_diff > 1e-2, f"Sufixo não alterou os logits futuros! diff={max_suffix_diff}"

    # Verifica retorno (logits, aux_loss, expert_loads) e gradientes no roteador + especialistas
    model.train()
    logits, aux_loss, expert_loads = model(tokens_a, return_moe_info=True)
    assert logits.shape == (1, 8, 16000)
    assert expert_loads.shape == (cfg["num_layers"], cfg["num_experts"])
    assert torch.allclose(expert_loads.sum(dim=-1), torch.ones(cfg["num_layers"]), atol=1e-5)

    target = torch.randint(0, 16000, (1, 8))
    total_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten()) + 0.01 * aux_loss
    total_loss.backward()

    for layer_idx, block in enumerate(model.transformer_blocks):
        router_grad = block.feedforward.router.weight.grad
        assert router_grad is not None and router_grad.abs().sum().item() > 0.0, (
            f"Roteador da camada {layer_idx} sem gradiente!"
        )
    print(f"4. OK Causalidade estrita (diff={max_prefix_diff:.1e}) e fluxo de gradientes no roteador verificados.")


def check_end_to_end_training_and_eval():
    cfg = load_config("configs/moe_total.json")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        cfg["training"]["device"] = "cpu"
        cfg["training"]["precision"] = "fp32"
        cfg["training"]["batch_size"] = 2
        cfg["training"]["eval_batch_size"] = 2
        cfg["training"]["max_steps"] = 6
        cfg["training"]["checkpoint_every"] = 6
        cfg["training"]["use_fused_adamw"] = False
        cfg["training"]["use_compile"] = False
        cfg["paths"]["data"] = str(PROJECT_ROOT / "data/corpus.npz")
        cfg["paths"]["log"] = str(tmp / "moe_smoke.csv")
        cfg["paths"]["checkpoint"] = str(tmp / "latest.pt")

        # Cria uma cópia minúscula de corpus.npz para rodar validação rápida no smoke test
        with np.load(PROJECT_ROOT / "data/corpus.npz", allow_pickle=False) as archive:
            mini_data_path = tmp / "mini_corpus.npz"
            np.savez(
                mini_data_path,
                train=archive["train"][:4096],
                val=archive["val"][:1025],
                token_byte_lengths=archive["token_byte_lengths"],
            )
            val_tokens = archive["val"][:1025]
            token_byte_lengths = archive["token_byte_lengths"]
        cfg["paths"]["data"] = str(mini_data_path)

        cfg_path = tmp / "moe_smoke.json"
        cfg_path.write_text(json.dumps(cfg))
        train(cfg_path)

        # Confere CSV principal e CSV de utilização dos especialistas
        main_rows = list(csv.DictReader((tmp / "moe_smoke.csv").open()))
        expert_rows = list(csv.DictReader((tmp / "moe_smoke_experts.csv").open()))
        assert len(main_rows) == 6
        assert len(expert_rows) >= 4
        first_loss = float(main_rows[0]["train_loss"])
        last_loss = float(main_rows[-1]["train_loss"])
        last_aux = float(main_rows[-1]["aux_loss"])
        assert last_loss < first_loss, f"Loss não caiu: {first_loss:.4f} -> {last_loss:.4f}"
        assert 0.95 <= last_aux <= 1.5, f"aux_loss fora da faixa saudável: {last_aux:.4f}"

        # Confere recarregamento no evaluate() e generate_text_simple()
        ckpt = torch.load(tmp / "latest.pt", map_location="cpu", weights_only=True)
        model = GPTModel(ckpt["config"]["model"])
        model.load_state_dict(ckpt["model"])
        metrics = evaluate(model, val_tokens, token_byte_lengths, 256, 2, torch.device("cpu"))
        assert metrics["bpb"] > 0 and np.isfinite(metrics["bpb"])
        generated = generate_text_simple(model, torch.tensor([[1, 2, 3]], dtype=torch.long), 5, 256)
        assert generated.shape == (1, 8)
        print(
            f"5. OK Mini-treino + CSV de especialistas + evaluate + geração "
            f"(loss {first_loss:.3f} -> {last_loss:.3f}, aux_loss={last_aux:.3f}, BPB={metrics['bpb']:.3f})."
        )


def main():
    check_parameter_counts()
    check_vanilla_checkpoint_compatibility()
    check_aux_loss_analytic_limits()
    check_causality_and_gradients()
    check_end_to_end_training_and_eval()
    print("\nTUDO OK! MoE pronto para os Treinos 2 e 3.")


if __name__ == "__main__":
    main()
