"""Verifica a base local (shapes, máscara causal, retomada do loader e BPB analítico)."""

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data import encode_file, load_tokenizer, sha256, training_loader
from evaluate import evaluate
from gpt import GPTModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", dest="corpus_path", type=Path, help="Opcional: valida o cache contra train/val.txt.")
    parser.add_argument("--data", dest="data_path", type=Path, default=Path("data/corpus.npz"))
    parser.add_argument("--config", dest="config_path", type=Path, default=Path("configs/vanilla.json"))
    parser.add_argument("--output", dest="output_path", type=Path, default=Path("logs/base-verification.json"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    config = json.loads(args.config_path.read_text())
    model_config = config["model"]
    training_config = config["training"]
    torch.manual_seed(training_config["seed"])

    checks = []
    with np.load(args.data_path, allow_pickle=False) as corpus_cache:
        metadata = json.loads(corpus_cache["metadata"].item())
        assert model_config["vocab_size"] == metadata["vocab_size"]
        assert len(corpus_cache["token_byte_lengths"]) == model_config["vocab_size"]
        for split_name in ("train", "val"):
            assert int(corpus_cache[split_name].max()) < model_config["vocab_size"]

        if args.corpus_path:
            tokenizer = load_tokenizer(args.corpus_path / "tokenizer_16k/tokenizer.json")
            assert tokenizer.get_vocab_size() == model_config["vocab_size"]
            for split_name in ("train", "val"):
                tokens, split_stats = encode_file(args.corpus_path / f"{split_name}.txt", tokenizer)
                assert split_stats["tokens"] == metadata[split_name]["tokens"]
                assert split_stats["documents"] == metadata[split_name]["documents"]
                np.testing.assert_array_equal(tokens, corpus_cache[split_name])
            checks.append("cache idêntico à retokenização dos dois splits")

        loader, total_steps = training_loader(
            corpus_cache["train"],
            model_config["context_length"],
            training_config["batch_size"],
            training_config["seed"],
            first_step=0,
        )
        batch_iterator = iter(loader)
        input_ids, target_ids = next(batch_iterator)
        expected_shape = (training_config["batch_size"], model_config["context_length"])
        assert input_ids.shape == expected_shape
        assert torch.equal(input_ids[:, 1:], target_ids[:, :-1])
        checks.append("alvos deslocados em +1 token")

        expected_inputs, expected_targets = next(batch_iterator)
        resumed_loader, _ = training_loader(
            corpus_cache["train"],
            model_config["context_length"],
            training_config["batch_size"],
            training_config["seed"],
            first_step=1,
        )
        resumed_inputs, resumed_targets = next(iter(resumed_loader))
        assert torch.equal(resumed_inputs, expected_inputs)
        assert torch.equal(resumed_targets, expected_targets)
        checks.append("retomada determinística do loader")

    # Verifica shapes e máscara causal (alterar tokens futuros não altera logits anteriores)
    model = GPTModel(model_config).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    probe_tokens = input_ids[:1, :8].long()
    perturbed_tokens = probe_tokens.clone()
    perturbed_tokens[:, 4:] = (perturbed_tokens[:, 4:] + 1) % model_config["vocab_size"]
    with torch.inference_mode():
        original_logits = model(probe_tokens)
        assert original_logits.shape == (1, 8, model_config["vocab_size"])
        torch.testing.assert_close(original_logits[:, :4], model(perturbed_tokens)[:, :4], rtol=0, atol=0)
    checks.append("shapes e máscara causal")

    # Verifica cálculo analítico de BPB por token avaliado (2 blocos de 4 tokens = 8 alvos)
    class UniformModel(torch.nn.Module):
        def forward(self, token_ids):
            return torch.zeros(*token_ids.shape, 16)

    synthetic_byte_lengths = np.full(16, 2, dtype=np.uint16)
    metrics = evaluate(
        UniformModel(), np.arange(11), synthetic_byte_lengths, 4, 2, torch.device("cpu")
    )
    assert metrics["evaluated_tokens"] == 8
    assert metrics["evaluated_bytes"] == 16
    assert math.isclose(metrics["loss"], math.log(16), rel_tol=1e-6)
    assert math.isclose(metrics["bpb"], 2.0, rel_tol=1e-6)
    checks.append("BPB analítico por bytes dos tokens avaliados")

    epoch_tokens = total_steps * training_config["batch_size"] * model_config["context_length"]
    report = {
        "purpose": "Verificação local da base; não é resultado de treino nem benchmark CUDA.",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "config_sha256": sha256(args.config_path),
        "cache_sha256": sha256(args.data_path),
        "parameters": parameter_count,
        "active_parameters_per_token": parameter_count,
        "corpus": metadata,
        "train_fertility": metadata["train"]["tokens"] / metadata["train"]["words"],
        "epoch_steps": total_steps,
        "epoch_tokens": epoch_tokens,
        "checks": checks,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
