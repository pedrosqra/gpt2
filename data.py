"""Tokenização do corpus (lógica do notebook inicial), cache .npz e DataLoader com retomada."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


END_OF_DOCUMENT = "<|endoftext|>"
DOCUMENT_SEPARATOR = "\n<|endoftext|>\n"

RAW_CORPUS_DIR = Path("data/raw")
TOKENIZER_PATH = RAW_CORPUS_DIR / "tokenizer_16k/tokenizer.json"
TRAIN_TEXT_PATH = RAW_CORPUS_DIR / "train.txt"
VAL_TEXT_PATH = RAW_CORPUS_DIR / "val.txt"
OUTPUT_CACHE_PATH = Path("data/corpus.npz")


def sha256(file_path):
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as source_file:
        for byte_chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(byte_chunk)
    return digest.hexdigest()


def load_tokenizer(tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def compute_token_byte_lengths(tokenizer):
    """Calcula quantos bytes UTF-8 cada token do vocabulário representa (EOT conta como 1 byte)."""
    vocab_size = tokenizer.get_vocab_size()
    end_of_text_id = tokenizer.token_to_id(END_OF_DOCUMENT)
    byte_lengths = np.array(
        [
            len(tokenizer.decode([token_id], skip_special_tokens=False).encode("utf-8"))
            for token_id in range(vocab_size)
        ],
        dtype=np.uint16,
    )
    if end_of_text_id is not None:
        byte_lengths[end_of_text_id] = 1
    return byte_lengths


def encode_file(text_path, tokenizer, batch_size=1000):
    """Separa documentos por <|endoftext|>, tokeniza em lotes e devolve (tokens, estatísticas)."""
    raw_text = Path(text_path).read_text(encoding="utf-8")
    documents = [document for document in raw_text.split(DOCUMENT_SEPARATOR) if document.strip()]
    end_of_text_id = tokenizer.token_to_id(END_OF_DOCUMENT)

    token_chunks = []
    for start_index in range(0, len(documents), batch_size):
        document_batch = documents[start_index:start_index + batch_size]
        for encoding in tokenizer.encode_batch(document_batch):
            token_chunks.append(np.asarray(encoding.ids + [end_of_text_id], dtype=np.uint16))

    tokens = np.concatenate(token_chunks)
    word_count = sum(len(document.split()) for document in documents)
    stats = {
        "tokens": len(tokens),
        "words": word_count,
        "documents": len(documents),
    }
    return tokens, stats


class TokenBlocks(Dataset):
    """Janelas não sobrepostas de tamanho context_length com alvo deslocado em +1 token."""

    def __init__(self, tokens, context_length):
        self.tokens = torch.from_numpy(tokens)
        self.context_length = context_length

    def __len__(self):
        return (len(self.tokens) - 1) // self.context_length

    def __getitem__(self, block_index):
        start_index = block_index * self.context_length
        end_index = start_index + self.context_length
        input_ids = self.tokens[start_index:end_index]
        target_ids = self.tokens[start_index + 1:end_index + 1]
        return input_ids, target_ids


def training_loader(tokens, context_length, batch_size, seed, first_step=0):
    """Monta uma época embaralhada com semente fixa e pula os batches já concluídos."""
    blocks = TokenBlocks(tokens, context_length)
    total_steps = len(blocks) // batch_size
    random_generator = torch.Generator().manual_seed(seed)
    shuffled_order = torch.randperm(len(blocks), generator=random_generator)
    usable_indices = shuffled_order[:total_steps * batch_size]
    batch_indices = usable_indices.view(total_steps, batch_size).tolist()
    loader_generator = torch.Generator().manual_seed(seed + first_step)
    loader = DataLoader(blocks, batch_sampler=batch_indices[first_step:], generator=loader_generator)
    return loader, total_steps


def build_corpus_cache(
    tokenizer_path=TOKENIZER_PATH,
    train_path=TRAIN_TEXT_PATH,
    val_path=VAL_TEXT_PATH,
    output_path=OUTPUT_CACHE_PATH,
):
    """Tokeniza train/val e salva tudo no cache data/corpus.npz."""
    tokenizer = load_tokenizer(tokenizer_path)
    token_byte_lengths = compute_token_byte_lengths(tokenizer)
    train_tokens, train_stats = encode_file(train_path, tokenizer)
    val_tokens, val_stats = encode_file(val_path, tokenizer)
    metadata = {
        "vocab_size": tokenizer.get_vocab_size(),
        "train": train_stats,
        "val": val_stats,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output_file:
        np.savez(
            output_file,
            train=train_tokens,
            val=val_tokens,
            token_byte_lengths=token_byte_lengths,
            metadata=json.dumps(metadata),
        )

    fertility = train_stats["tokens"] / train_stats["words"]
    print(json.dumps(metadata, indent=2))
    print(f"Fertilidade no treino = {fertility:.4f} tokens/palavra")


def main():
    parser = argparse.ArgumentParser(description="Pré-tokeniza train/val e gera data/corpus.npz em uint16.")
    default_dir = Path("corpus") if Path("corpus/train.txt").is_file() else RAW_CORPUS_DIR
    parser.add_argument("--tokenizer", type=Path, default=default_dir / "tokenizer_16k/tokenizer.json")
    parser.add_argument("--train", type=Path, default=default_dir / "train.txt")
    parser.add_argument("--val", type=Path, default=default_dir / "val.txt")
    parser.add_argument("--output", type=Path, default=OUTPUT_CACHE_PATH)
    args = parser.parse_args()
    build_corpus_cache(
        tokenizer_path=args.tokenizer,
        train_path=args.train,
        val_path=args.val,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
