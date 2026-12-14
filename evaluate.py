"""Avaliação de loss, perplexidade, BPB (fórmula do notebook inicial) e amostras dos 3 prompts."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import TokenBlocks, compute_token_byte_lengths, encode_file, load_tokenizer
from gpt import GPTModel, generate_text_simple


FIXED_PROMPTS = (
    "Nos últimos anos,",
    "Este trabalho tem como objetivo",
    "No contexto brasileiro,",
)


def resolve_device(device_name):
    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def evaluate(model, tokens, token_byte_lengths, context_length, batch_size, device):
    """Calcula loss média, perplexidade e BPB nas janelas sem sobreposição."""
    model.eval()
    blocks = TokenBlocks(tokens, context_length)
    if len(blocks) == 0:
        raise ValueError(
            f"Texto insuficiente para avaliação: {len(tokens)} tokens, mas são necessários "
            f"pelo menos {context_length + 1} tokens para formar 1 janela completa."
        )
    loader = DataLoader(blocks, batch_size=batch_size, shuffle=False, drop_last=False)
    byte_table = torch.as_tensor(token_byte_lengths, dtype=torch.long)

    total_negative_log_likelihood = 0.0
    total_evaluated_tokens = 0
    total_evaluated_bytes = 0

    for input_ids, target_ids in loader:
        input_batch = input_ids.to(device=device, dtype=torch.long)
        target_batch = target_ids.to(device=device, dtype=torch.long)
        logits = model(input_batch)
        total_negative_log_likelihood += F.cross_entropy(
            logits.flatten(0, 1), target_batch.flatten(), reduction="sum"
        ).item()
        total_evaluated_tokens += target_ids.numel()
        total_evaluated_bytes += byte_table[target_ids.long()].sum().item()

    average_loss = total_negative_log_likelihood / total_evaluated_tokens
    return {
        "loss": average_loss,
        "perplexity": math.exp(average_loss),
        "bpb": total_negative_log_likelihood / (math.log(2) * total_evaluated_bytes),
        "evaluated_tokens": total_evaluated_tokens,
        "evaluated_bytes": total_evaluated_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description="Calcula BPB, loss e perplexidade de um texto.")
    parser.add_argument("text_path", type=Path)
    parser.add_argument("--checkpoint", dest="checkpoint_path", type=Path, required=True)
    parser.add_argument("--tokenizer", dest="tokenizer_path", type=Path, required=True)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=8)
    parser.add_argument("--device", dest="device_name", default="auto")
    parser.add_argument("--sample-tokens", dest="sample_token_count", type=int, default=0)
    args = parser.parse_args()

    device = resolve_device(args.device_name)
    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["config"]["model"]

    model = GPTModel(model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    tokenizer = load_tokenizer(args.tokenizer_path)
    token_byte_lengths = compute_token_byte_lengths(tokenizer)
    tokens, _ = encode_file(args.text_path, tokenizer)
    context_length = model_config["context_length"]
    metrics = evaluate(
        model, tokens, token_byte_lengths, context_length, args.batch_size, device
    )

    if args.sample_token_count > 0:
        samples = {}
        for prompt in FIXED_PROMPTS:
            prompt_ids = tokenizer.encode(prompt).ids
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            generated_ids = generate_text_simple(
                model, prompt_tensor, args.sample_token_count, context_length
            )
            samples[prompt] = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=False)
        metrics["samples"] = samples

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
