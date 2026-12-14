"""Gera gráficos da curva de treino/validação e da tabela cumulativa do benchmark."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curve(train_csv_path, output_path):
    """Plota loss de treino, loss de validação e BPB de validação em função dos tokens vistos."""
    train_tokens_millions = []
    train_losses = []
    val_tokens_millions = []
    val_losses = []
    val_bpb_values = []

    with train_csv_path.open(newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            tokens_millions = int(row["tokens_seen"]) / 1e6
            train_tokens_millions.append(tokens_millions)
            train_losses.append(float(row["train_loss"]))
            if row["val_loss"]:
                val_tokens_millions.append(tokens_millions)
                val_losses.append(float(row["val_loss"]))
                val_bpb_values.append(float(row["val_bpb"]))

    figure, (loss_axis, bpb_axis) = plt.subplots(1, 2, figsize=(11, 4.2))

    loss_axis.plot(
        train_tokens_millions,
        train_losses,
        color="#355b4d",
        alpha=0.35,
        linewidth=1.0,
        label="Treino (por passo)",
    )
    if val_tokens_millions:
        loss_axis.plot(
            val_tokens_millions,
            val_losses,
            color="#95612b",
            marker="o",
            linewidth=2.0,
            label="Validação (a cada 10%)",
        )
    loss_axis.set_title("Curva de loss (treino e validação)")
    loss_axis.set_xlabel("Tokens vistos (milhões)")
    loss_axis.set_ylabel("Cross-entropy loss (nats)")
    loss_axis.grid(True, alpha=0.25)
    loss_axis.legend()

    if val_tokens_millions:
        bpb_axis.plot(
            val_tokens_millions,
            val_bpb_values,
            color="#355b4d",
            marker="o",
            linewidth=2.0,
        )
        final_bpb = val_bpb_values[-1]
        bpb_axis.annotate(
            f"Final: {final_bpb:.4f} BPB",
            xy=(val_tokens_millions[-1], final_bpb),
            xytext=(-75, 14),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )
    bpb_axis.set_title("Bits por byte (BPB) na validação")
    bpb_axis.set_xlabel("Tokens vistos (milhões)")
    bpb_axis.set_ylabel("BPB (menor é melhor)")
    bpb_axis.grid(True, alpha=0.25)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Gráfico de treino salvo em: {output_path}")


def plot_benchmark_bars(benchmark_csv_path, output_path):
    """Plota throughput (tokens/s) e memória de pico (MiB) por estágio cumulativo."""
    stage_labels = []
    throughput_values = []
    peak_memory_values = []

    with benchmark_csv_path.open(newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            if row["status"] != "ok":
                continue
            stage_labels.append(row["stage_id"])
            throughput_values.append(float(row["tokens_per_second"]))
            peak_memory_values.append(float(row["peak_allocated_mib"]))

    if not stage_labels:
        print("Nenhum estágio com status 'ok' encontrado no CSV do benchmark.")
        return

    figure, (speed_axis, memory_axis) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    positions = list(range(len(stage_labels)))

    speed_axis.barh(positions, throughput_values, color="#355b4d")
    speed_axis.set_yticks(positions)
    speed_axis.set_yticklabels(stage_labels, fontsize=8.5)
    speed_axis.invert_yaxis()
    speed_axis.set_xlabel("Throughput (tokens/s)")
    speed_axis.set_title("Velocidade cumulativa")
    speed_axis.grid(True, axis="x", alpha=0.25)

    memory_axis.barh(positions, peak_memory_values, color="#95612b")
    memory_axis.set_xlabel("Memória CUDA alocada de pico (MiB)")
    memory_axis.set_title("Pico de memória na GPU")
    memory_axis.grid(True, axis="x", alpha=0.25)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Gráfico do benchmark salvo em: {output_path}")


def plot_expert_utilization(expert_csv_path, output_path, title="Utilização dos especialistas MoE por camada"):
    """Plota a fração (%) de tokens recebidos por cada especialista ao longo do treino (1 painel por camada)."""
    by_layer = {}
    expert_columns = []
    aux_by_step = {}

    with expert_csv_path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        expert_columns = [col for col in (reader.fieldnames or []) if col.startswith("expert_")]
        for row in reader:
            layer_idx = int(row["layer"])
            tokens_m = int(row["tokens_seen"]) / 1e6
            aux_by_step[tokens_m] = float(row["aux_loss"])
            entry = by_layer.setdefault(layer_idx, {"tokens": [], "loads": {c: [] for c in expert_columns}})
            entry["tokens"].append(tokens_m)
            for col in expert_columns:
                entry["loads"][col].append(float(row[col]) * 100.0)

    if not by_layer or not expert_columns:
        print("Nenhum dado de especialistas encontrado em:", expert_csv_path)
        return

    num_experts = len(expert_columns)
    ideal_pct = 100.0 / num_experts
    layers = sorted(by_layer.keys())
    cols = 2
    rows = (len(layers) + 1) // 2
    figure, axes = plt.subplots(rows, cols, figsize=(11.5, 3.6 * rows), sharex=True, sharey=True)
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, layer_idx in zip(axes_list, layers):
        data = by_layer[layer_idx]
        tokens = np.asarray(data["tokens"], dtype=float)
        dense_series = len(tokens) > 100
        for exp_idx, col in enumerate(expert_columns):
            vals = np.asarray(data["loads"][col], dtype=float)
            if dense_series:
                # Suavização leve (janela 25 passos) preservando o 1º ponto e extremos iniciais
                window = 25
                kernel = np.ones(window) / window
                smooth = np.convolve(vals, kernel, mode="same")
                smooth[:window // 2] = vals[:window // 2]
                smooth[-(window // 2):] = vals[-(window // 2):]
                ax.plot(tokens, vals, linewidth=0.5, alpha=0.18)
                ax.plot(tokens, smooth, linewidth=1.5, label=f"E{exp_idx}")
            else:
                ax.plot(tokens, vals, marker="o", markersize=3, linewidth=1.4, label=f"E{exp_idx}")
        ax.axhline(ideal_pct, color="#23201c", linestyle="--", linewidth=1.1, alpha=0.65, label=f"Ideal ({ideal_pct:.1f}%)")
        ax.set_title(f"Camada {layer_idx}")
        ax.set_ylabel("% de alocações")
        ax.grid(True, alpha=0.25)

    for ax in axes_list[-cols:]:
        ax.set_xlabel("Tokens vistos (milhões)")
    axes_list[0].legend(ncol=3, fontsize=7.5, loc="upper right")

    last_aux = list(aux_by_step.values())[-1] if aux_by_step else None
    full_title = f"{title} (aux_loss final = {last_aux:.3f})" if last_aux is not None else title
    figure.suptitle(full_title, fontsize=12, fontweight="bold")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Gráfico de especialistas salvo em: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", dest="train_csv_path", type=Path)
    parser.add_argument("--benchmark-csv", dest="benchmark_csv_path", type=Path)
    parser.add_argument("--experts-csv", dest="experts_csv_path", type=Path)
    parser.add_argument("--out-dir", dest="output_dir", type=Path, default=Path("logs/plots"))
    args = parser.parse_args()

    if args.train_csv_path:
        plot_training_curve(args.train_csv_path, args.output_dir / f"{args.train_csv_path.stem}_curva.png")
    if args.benchmark_csv_path:
        plot_benchmark_bars(args.benchmark_csv_path, args.output_dir / "benchmark_pipeline.png")
    if args.experts_csv_path:
        plot_expert_utilization(args.experts_csv_path, args.output_dir / f"{args.experts_csv_path.stem}.png")
    if not args.train_csv_path and not args.benchmark_csv_path and not args.experts_csv_path:
        parser.error("Informe --train-csv, --benchmark-csv e/ou --experts-csv.")


if __name__ == "__main__":
    main()
