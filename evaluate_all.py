"""Avalia os quatro checkpoints congelados no mesmo texto usando evaluate.py."""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from data import sha256

ROOT = Path(__file__).resolve().parent
MODELS = ("vanilla", "moe_active", "moe_total", "rmsnorm_swiglu")
TOKENIZER_SHA256 = "05cd1d878f679dd7dd67fda7b962705fa1f73525c89b10935d835da9493f8bdf"


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 divergente em {path}. Confira o arquivo original.")


def evaluate_all(args):
    if args.batch_size < 1:
        raise ValueError("O tamanho do lote deve ser positivo.")
    if not args.text.is_file() or args.text.stat().st_size == 0:
        raise ValueError(f"Arquivo de texto ausente ou vazio em {args.text}")

    inputs = {args.tokenizer: TOKENIZER_SHA256}
    checkpoints = {}
    for name in MODELS:
        summary = ROOT / "logs" / name / f"{name}_run_summary.json"
        expected = json.loads(summary.read_text(encoding="utf-8"))["checkpoint_sha256"]
        checkpoints[name] = args.runs_dir / name / "latest.pt"
        inputs[checkpoints[name]] = expected

    for path, expected in inputs.items():
        verify(path, expected)
    text_hash = sha256(args.text)
    rows = []
    counts = set()
    for name, checkpoint in checkpoints.items():
        print(f"Avaliando {name}...", flush=True)
        command = [
            sys.executable, "-B", str(ROOT / "evaluate.py"), str(args.text),
            "--checkpoint", str(checkpoint), "--tokenizer", str(args.tokenizer),
            "--device", args.device, "--batch-size", str(args.batch_size),
        ]
        output = subprocess.check_output(command, text=True)
        metrics = json.loads(output)
        if not all(math.isfinite(metrics[k]) for k in ("loss", "perplexity", "bpb")):
            raise ValueError(f"Métrica inválida em {name}.")
        counts.add((metrics["evaluated_tokens"], metrics["evaluated_bytes"]))
        if len(counts) != 1:
            raise ValueError("As contagens de tokens ou bytes diferem entre os modelos.")
        verify(args.text, text_hash)
        verify(checkpoint, inputs[checkpoint])
        verify(args.tokenizer, TOKENIZER_SHA256)
        rows.append({"model": name, **metrics, "checkpoint_sha256": inputs[checkpoint]})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="teste-", dir=args.output_dir))
    report = {
        "text_sha256": text_hash,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "device": args.device,
        "batch_size": args.batch_size,
        "results": rows,
    }
    (folder / "resultados.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (folder / "resultados.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['model']:<18} BPB {row['bpb']:.6f}")
    print(f"Resultados em {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path, help="Texto UTF-8 para avaliação.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "corpus/tokenizer_16k/tokenizer.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs_repro")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    try:
        evaluate_all(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Avaliação interrompida. {exc}\n")


if __name__ == "__main__":
    main()
