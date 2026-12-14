"""Geração local dos checkpoints GPT-2, greedy ou por amostragem configurável."""

import argparse
import math
from pathlib import Path

import torch

from data import load_tokenizer
from evaluate import resolve_device
from gpt import GPTModel, generate_text_simple


CHECKPOINT_PATH = Path("runs/vanilla/latest.pt")
TOKENIZER_PATHS = (
    Path("corpus/tokenizer_16k/tokenizer.json"),
    Path.home() / "Downloads/corpus_ufcg_introducoes_alunos/tokenizer_16k/tokenizer.json",
)
DEVICE_NAME = "auto"
MAX_NEW_TOKENS = 60
MODEL_NAMES = ("vanilla", "moe_active", "moe_total", "rmsnorm_swiglu")


def find_tokenizer_path():
    for candidate_path in TOKENIZER_PATHS:
        if candidate_path.is_file():
            return candidate_path
    raise FileNotFoundError(
        "Tokenizador não encontrado. Verifique se o tokenizer.json está em corpus/ ou em Downloads."
    )


def load_trained_model(checkpoint_path=CHECKPOINT_PATH, device_name=DEVICE_NAME):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint não encontrado em {checkpoint_path}. "
            "Baixe o latest.pt do Google Drive e salve nesse caminho."
        )

    device = resolve_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["config"]["model"]

    model = GPTModel(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, model_config, device, checkpoint["step"]


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None):
    """Filtra os logits e sorteia um ID; top-p inclui o token que cruza o limiar."""
    logits = logits / temperature
    if top_k is not None:
        values, indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        logits = torch.full_like(logits, -torch.inf).scatter_(-1, indices, values)
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        logits = torch.full_like(logits, -torch.inf).scatter_(-1, sorted_indices, sorted_logits)
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1)


@torch.inference_mode()
def generate_text_sampled(model, token_ids, max_new_tokens, context_length,
                          temperature=1.0, top_k=None, top_p=None):
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(token_ids[:, -context_length:])[:, -1, :]
        next_token = sample_next_token(logits, temperature, top_k, top_p)
        token_ids = torch.cat((token_ids, next_token), dim=1)
    return token_ids


def complete_text(model, tokenizer, prompt, context_length, device,
                  max_new_tokens=MAX_NEW_TOKENS, sample=False,
                  temperature=1.0, top_k=None, top_p=None):
    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        raise ValueError("O prompt precisa conter pelo menos um token.")
    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if sample:
        generated_ids = generate_text_sampled(model, token_ids, max_new_tokens,
                                               context_length, temperature, top_k, top_p)
    else:
        generated_ids = generate_text_simple(model, token_ids, max_new_tokens, context_length)
    return tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=False)


def run_interactive_generation(checkpoint_path=CHECKPOINT_PATH, device_name=DEVICE_NAME,
                               max_new_tokens=MAX_NEW_TOKENS, sample=False,
                               temperature=1.0, top_k=None, top_p=None, prompt=None):
    tokenizer = load_tokenizer(find_tokenizer_path())
    model, model_config, device, trained_step = load_trained_model(checkpoint_path, device_name)
    context_length = model_config["context_length"]

    def generate(text):
        return complete_text(model, tokenizer, text, context_length, device,
                             max_new_tokens, sample, temperature, top_k, top_p)

    strategy = f"amostragem: temperatura={temperature}, top-k={top_k}, top-p={top_p}" if sample else "greedy"
    print(f"Modelo carregado ({checkpoint_path}, passo {trained_step}) em {device}. "
          f"Gerando {max_new_tokens} tokens por prompt ({strategy}).")
    if prompt is not None:
        print(generate(prompt))
        return
    print("Digite um começo de texto (ou 'sair' / Enter vazio para encerrar).\n")

    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrado.")
            break
        if not prompt or prompt.lower() in {"sair", "exit", "quit"}:
            print("Encerrado.")
            break

        generated_text = generate(prompt)
        print(f"\n{generated_text}\n")


def main():
    parser = argparse.ArgumentParser(description="Gera continuações com um checkpoint GPT-2 treinado.")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model", choices=MODEL_NAMES, help="Seleciona um dos quatro treinos (padrão: vanilla).")
    weights.add_argument("--checkpoint", type=Path, help="Caminho personalizado para o checkpoint .pt.")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default=DEVICE_NAME)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--sample", action="store_true", help="Ativa amostragem em vez de greedy.")
    parser.add_argument("--temperature", type=float, help="Temperatura positiva; ativa amostragem.")
    parser.add_argument("--top-k", type=int, help="Mantém os K tokens mais prováveis; ativa amostragem.")
    parser.add_argument("--top-p", type=float, help="Mantém o menor conjunto cuja probabilidade acumulada atinge P; ativa amostragem.")
    parser.add_argument("--seed", type=int, help="Semente para a amostragem.")
    parser.add_argument("--prompt", help="Gera uma única continuação e encerra; sem esta opção, usa o terminal interativo.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens deve ser maior que zero")
    if args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature <= 0):
        parser.error("--temperature deve ser um número finito maior que zero")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k deve ser maior que zero")
    if args.top_p is not None and not (0 < args.top_p <= 1):
        parser.error("--top-p deve estar entre 0 (exclusivo) e 1 (inclusivo)")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt não pode estar vazio")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    checkpoint = args.checkpoint or Path("runs") / (args.model or "vanilla") / "latest.pt"
    sample = args.sample or any(value is not None for value in (args.temperature, args.top_k, args.top_p))
    run_interactive_generation(checkpoint, args.device, args.max_new_tokens, sample,
                               args.temperature if args.temperature is not None else 1.0,
                               args.top_k, args.top_p, args.prompt)


if __name__ == "__main__":
    main()
