"""Empacota código, cache e textos oficiais para enviar ao Colab."""

import argparse
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


DEFAULT_OUTPUT_ZIP = Path("artifacts/gpt2-ufcg-colab.zip")

PROJECT_FILES = (
    "gpt.py",
    "data.py",
    "train.py",
    "evaluate.py",
    "generate.py",
    "benchmark.py",
    "plot_results.py",
    "requirements.txt",
    "README.md",
    "LICENSE.txt",
    ".gitignore",
    "evaluate_all.py",
    "logs/README.md",
    "data/corpus.npz",
    "colab/package_colab.py",
    "colab/run_all_colab.ipynb",
    "configs/moe_active.json",
    "configs/moe_total.json",
    "configs/rmsnorm_swiglu.json",
    "configs/vanilla.json",
    "moe/__init__.py",
    "moe/analyze_moe.py",
    "moe/moe_vanilla.py",
    "tests/verify_base.py",
    "tests/verify_moe.py",
    "tests/verify_pipeline.py",
    "tests/verify_treino4.py",
    "training/__init__.py",
    "training/checkpoint.py",
    "training/logging.py",
    "training/optimizer.py",
    "training/precision.py",
    "training/validation.py",
    "treino4/__init__.py",
    "treino4/rmsnorm.py",
    "treino4/swiglu.py",
    "logs/moe_active/moe_active_run_summary.json",
    "logs/moe_total/moe_total_run_summary.json",
    "logs/rmsnorm_swiglu/rmsnorm_swiglu_run_summary.json",
    "logs/vanilla/vanilla_run_summary.json",
)


def resolve_corpus_dir(corpus_path=None):
    """Localiza a pasta do corpus sem exigir caminho pessoal fixo."""
    project_root = Path(__file__).resolve().parents[1]
    candidates = []
    if corpus_path is not None:
        candidates.append(Path(corpus_path))
    env_dir = os.environ.get("GPT2_UFCG_CORPUS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(project_root / "corpus")
    candidates.append(Path.home() / "Downloads" / "corpus_ufcg_introducoes_alunos")

    for cand in (candidates[:1] if corpus_path is not None else candidates):
        if all((cand / f).is_file() for f in ("train.txt", "val.txt", "tokenizer_16k/tokenizer.json")):
            return cand
    raise FileNotFoundError(
        "Corpus não encontrado. Passe --corpus <dir> ou defina GPT2_UFCG_CORPUS_DIR "
        "contendo train.txt, val.txt e tokenizer_16k/tokenizer.json."
    )


def build_colab_package(
    corpus_path=None,
    output_path=DEFAULT_OUTPUT_ZIP,
):
    """Cria o arquivo ZIP pronto para upload no Google Drive e execução no Colab."""
    corpus_dir = resolve_corpus_dir(corpus_path)
    output_path = Path(output_path)

    project_root = Path(__file__).resolve().parents[1]
    if not output_path.is_absolute():
        output_path = project_root / output_path
    files_to_pack = [(project_root / name, Path(name)) for name in PROJECT_FILES]

    for corpus_file in ("train.txt", "val.txt", "tokenizer_16k/tokenizer.json"):
        files_to_pack.append((corpus_dir / corpus_file, Path("corpus") / corpus_file))

    # Inclui val.parquet se disponível para permitir análise de especialização também no Colab
    val_parquet = corpus_dir / "val.parquet"
    if val_parquet.is_file():
        files_to_pack.append((val_parquet, Path("corpus") / "val.parquet"))

    for source_path, _ in files_to_pack:
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for source_path, relative_path in files_to_pack:
            archive.write(source_path, Path("gpt2-ufcg") / relative_path)

    with ZipFile(output_path) as archive:
        assert archive.testzip() is None

    size_mib = output_path.stat().st_size / 2**20
    print(f"Pacote: {output_path.resolve()} ({size_mib:.1f} MiB) | corpus={corpus_dir}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Empacota projeto e corpus em ZIP para o Google Colab.")
    parser.add_argument("--corpus", type=Path, default=None, help="Pasta contendo train.txt, val.txt e tokenizer_16k/.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ZIP)
    args = parser.parse_args()
    build_colab_package(corpus_path=args.corpus, output_path=args.output)


if __name__ == "__main__":
    main()
