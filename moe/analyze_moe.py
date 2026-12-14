"""Análise de especialização dos especialistas MoE na validação (tokens + sigla_centro).

Carrega um checkpoint treinado do MoE (Treino 2 ou Treino 3), executa inferência sobre
os 1.152 documentos de `corpus/val.parquet` capturando o roteamento `top-k` em todas as
4 camadas (`return_routing=True`) e grava:
  - CSVs por modelo em `logs/<modelo>/analysis/`:
      * `<run>_by_token_category.csv` (citações ABNT, números, pontuação, funcionais, conteúdo)
      * `<run>_by_centro.csv` (todos os 11 centros em `sigla_centro`)
      * `<run>_by_area.csv` (agrupamento por grande área: Saúde, Engenharias, Direito, Humanidades)
      * `<run>_top_tokens_layer3.csv` (tokens mais enriquecidos em cada especialista da Camada 3)
      * `<run>_summary.json` (resumo quantitativo + SHA-256 do checkpoint)
  - Heatmaps PNG prontos para o artigo em `--fig-dir` (padrão `../markdown/figuras`).
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data import load_tokenizer, sha256
from evaluate import resolve_device
from gpt import GPTModel

# Mapeamento dos 11 centros da UFCG para grandes áreas (para leitura agregada além de sigla_centro)
CENTRO_TO_AREA = {
    "CCBS": "Saúde",
    "CES": "Saúde",
    "CSTR": "Saúde/Agrárias",
    "CEEI": "Engenharias/TI",
    "CCT": "Engenharias/Exatas",
    "CTRN": "Engenharias/Exatas",
    "CCTA": "Engenharias/Agrárias",
    "CCJS": "Direito/Sociais",
    "CH": "Humanidades",
    "CFP": "Humanidades",
    "CDSA": "Humanidades",
}

# Palavras funcionais mais comuns do português acadêmico (artigos, preposições, conjunções, pronomes)
FUNCTION_WORDS = {
    "a", "à", "às", "ao", "aos", "as", "o", "os", "um", "uma", "uns", "umas",
    "de", "da", "das", "do", "dos", "em", "na", "nas", "no", "nos",
    "por", "pela", "pelas", "pelo", "pelos", "para", "com", "sem", "sob", "sobre", "entre", "até", "após", "ante",
    "e", "ou", "mas", "porém", "contudo", "todavia", "portanto", "logo", "pois", "porque", "que", "se", "como",
    "quando", "onde", "enquanto", "embora", "caso", "mesmo", "assim", "também", "já", "ainda", "além", "não",
    "mais", "menos", "muito", "muita", "muitos", "muitas", "pouco", "cada", "todo", "toda", "todos", "todas",
    "este", "esta", "estes", "estas", "isto", "esse", "essa", "esses", "essas", "isso",
    "aquele", "aquela", "aqueles", "aquelas", "aquilo", "seu", "sua", "seus", "suas",
    "ele", "ela", "eles", "elas", "nosso", "nossa", "qual", "quais", "cujo", "cuja", "cujos", "cujas",
    "ser", "é", "são", "foi", "foram", "era", "seja", "sejam", "sendo", "sido",
    "estar", "está", "estão", "estava", "ter", "tem", "têm", "tinha", "há", "haver", "pode", "podem",
}

# Padrão ABNT de citações acadêmicas: (SILVA, 2020), (BRASIL, 2018; SOUZA et al., 2019, p. 12)
CITATION_RE = re.compile(
    r"\([A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç\s.;,&\-]{1,70},\s*\d{4}[a-z]?(?:[^)]{0,40})?\)"
)
PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)
NUMBER_RE = re.compile(r"\d")

TOKEN_CATEGORIES = (
    "citacao",
    "numero",
    "pontuacao",
    "funcional",
    "conteudo",
)
CATEGORY_LABELS = {
    "citacao": "Citações (AUTOR, ano)",
    "numero": "Números / anos",
    "pontuacao": "Pontuação",
    "funcional": "Palavras funcionais",
    "conteudo": "Palavras de conteúdo",
}


def build_citation_mask(text):
    """Marca quais posições de caractere pertencem a citações no formato (AUTOR, ano)."""
    mask = np.zeros(len(text), dtype=bool)
    for match in CITATION_RE.finditer(text):
        mask[match.start():match.end()] = True
    return mask


def classify_document_tokens(text, tokenizer):
    """Tokeniza um documento e devolve (token_ids, category_ids) alinhados por posição."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ids = encoded.ids
    offsets = encoded.offsets
    citation_mask = build_citation_mask(text)

    cat_to_idx = {name: idx for idx, name in enumerate(TOKEN_CATEGORIES)}
    categories = np.empty(len(ids), dtype=np.int8)

    for pos, (start, end) in enumerate(offsets):
        if start < end and citation_mask[start:end].any():
            categories[pos] = cat_to_idx["citacao"]
            continue
        piece = text[start:end].strip()
        if not piece or PUNCT_RE.match(piece):
            categories[pos] = cat_to_idx["pontuacao"]
        elif NUMBER_RE.search(piece):
            categories[pos] = cat_to_idx["numero"]
        elif piece.lower() in FUNCTION_WORDS:
            categories[pos] = cat_to_idx["funcional"]
        else:
            categories[pos] = cat_to_idx["conteudo"]

    return np.asarray(ids, dtype=np.int64), categories


@torch.inference_mode()
def forward_with_routing(model, input_ids):
    """Executa o GPTModel coletando `topk_indices` (L, B, T, k) de todas as camadas MoE."""
    _, sequence_length = input_ids.shape
    token_embeddings = model.token_embedding(input_ids)
    position_indices = torch.arange(sequence_length, device=input_ids.device)
    hidden_states = model.embedding_dropout(token_embeddings + model.position_embedding(position_indices))

    layer_routings = []
    for block in model.transformer_blocks:
        residual = hidden_states
        hidden_states = block.attention_norm(hidden_states)
        hidden_states = block.attention(hidden_states)
        hidden_states = block.residual_dropout(hidden_states)
        hidden_states = hidden_states + residual

        residual = hidden_states
        hidden_states = block.feedforward_norm(hidden_states)
        hidden_states, _, _, topk_indices = block.feedforward(hidden_states, return_routing=True)
        layer_routings.append(topk_indices.cpu().numpy())
        hidden_states = block.residual_dropout(hidden_states)
        hidden_states = hidden_states + residual

    return layer_routings  # list of L arrays with shape (B, T, k)


def save_distribution_csv(out_path, key_col, rows_counts, num_experts, extra_col=None):
    """Salva distribuição (%) por especialista e camada + desvio máximo em pontos percentuais."""
    fields = ["layer", key_col]
    if extra_col:
        fields.append(extra_col[0])
    fields += ["total_allocations"] + [f"expert_{e}" for e in range(num_experts)] + ["max_dev_pp"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for layer_idx, group_dict in sorted(rows_counts.items()):
            layer_totals = np.sum(list(group_dict.values()), axis=0)
            layer_baseline = layer_totals / max(1, layer_totals.sum())
            for group_name in sorted(group_dict.keys()):
                counts = group_dict[group_name]
                total = int(counts.sum())
                if total == 0:
                    continue
                fracs = counts / total
                max_dev_pp = float(np.max(np.abs(fracs - layer_baseline)) * 100.0)
                row = {"layer": layer_idx, key_col: group_name, "total_allocations": total}
                if extra_col:
                    row[extra_col[0]] = extra_col[1].get(group_name, "Outro")
                for e in range(num_experts):
                    row[f"expert_{e}"] = round(float(fracs[e]), 6)
                row["max_dev_pp"] = round(max_dev_pp, 3)
                writer.writerow(row)


def plot_enrichment_heatmap(counts_by_layer, row_order, row_labels, num_experts, title, out_path):
    """Plota heatmap 2x2 do desvio em pontos percentuais (p.p.) em relação à média da camada."""
    layers = sorted(counts_by_layer.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharex=True, sharey=True)
    axes_list = list(axes.flat)

    matrices = []
    vmax = 1.0
    for layer_idx in layers:
        gdict = counts_by_layer[layer_idx]
        layer_totals = np.sum([gdict[k] for k in row_order if k in gdict], axis=0)
        baseline = layer_totals / max(1, layer_totals.sum())
        mat = np.zeros((len(row_order), num_experts), dtype=np.float64)
        for r_i, key in enumerate(row_order):
            c = gdict.get(key, np.zeros(num_experts))
            tot = c.sum()
            if tot > 0:
                mat[r_i] = (c / tot - baseline) * 100.0
        matrices.append(mat)
        vmax = max(vmax, float(np.max(np.abs(mat))))

    vmax = max(2.0, round(vmax + 0.5, 1))
    im = None
    for ax, layer_idx, mat in zip(axes_list, layers, matrices):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(f"Camada {layer_idx} (desvio vs. média da camada, em p.p.)", fontsize=10)
        ax.set_xticks(range(num_experts))
        ax.set_xticklabels([f"E{e}" for e in range(num_experts)], fontsize=8.5)
        ax.set_yticks(range(len(row_order)))
        ax.set_yticklabels([row_labels.get(k, k) for k in row_order], fontsize=8.5)
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                color = "white" if abs(val) > vmax * 0.55 else "#23201c"
                ax.text(c_i, r_i, f"{val:+.1f}", ha="center", va="center", fontsize=7.2, color=color)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.93, 0.96])
    cbar_ax = fig.add_axes([0.94, 0.12, 0.018, 0.76])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Desvio em pontos percentuais (p.p.)", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Heatmap salvo em: {out_path}")


def analyze_checkpoint(
    checkpoint_path,
    val_parquet_path,
    tokenizer_path,
    run_name,
    out_dir,
    fig_dir,
    batch_size=16,
    device_name="auto",
):
    device = resolve_device(device_name)
    ckpt_sha256 = sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["config"]["model"]
    assert model_config.get("use_moe", False), f"{checkpoint_path} não é um modelo MoE!"

    num_layers = model_config["num_layers"]
    num_experts = model_config["num_experts"]
    context_length = model_config["context_length"]

    model = GPTModel(model_config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    tokenizer = load_tokenizer(tokenizer_path)
    df = pd.read_parquet(val_parquet_path)

    # Estruturas de contagem: layer -> key -> np.zeros(num_experts)
    cat_counts = {l: {c: np.zeros(num_experts, dtype=np.int64) for c in TOKEN_CATEGORIES} for l in range(num_layers)}
    centros = sorted(df["sigla_centro"].dropna().unique().tolist())
    areas = sorted(set(CENTRO_TO_AREA.get(c, "Outro") for c in centros))
    centro_counts = {l: {c: np.zeros(num_experts, dtype=np.int64) for c in centros} for l in range(num_layers)}
    area_counts = {l: {a: np.zeros(num_experts, dtype=np.int64) for a in areas} for l in range(num_layers)}

    # Para listar os tokens mais característicos de cada especialista na última camada (Camada 3)
    last_layer_idx = num_layers - 1
    token_total_counts = Counter()
    token_expert_counts = [Counter() for _ in range(num_experts)]

    # Prepara blocos de tamanho context_length mantendo o vínculo de cada bloco ao seu documento/centro
    block_inputs = []
    block_cats = []
    block_centros = []

    for row in df.itertuples(index=False):
        text = str(row.texto)
        centro = str(row.sigla_centro)
        ids, cats = classify_document_tokens(text, tokenizer)
        # Fatia o documento em janelas contíguas de até context_length (mantendo resto >= 16 tokens)
        for start in range(0, len(ids), context_length):
            end = min(start + context_length, len(ids))
            if end - start < 16:
                continue
            block_inputs.append(ids[start:end])
            block_cats.append(cats[start:end])
            block_centros.append(centro)

    # Agrupa blocos cheios de tamanho context_length em batches rápidos na GPU/MPS e processa restos curtos à parte
    full_indices = [i for i, arr in enumerate(block_inputs) if len(arr) == context_length]
    short_indices = [i for i, arr in enumerate(block_inputs) if len(arr) < context_length]

    def accumulate_batch(indices_batch):
        batch_len = len(block_inputs[indices_batch[0]])
        x_np = np.stack([block_inputs[i] for i in indices_batch], axis=0)
        x_tensor = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        routings = forward_with_routing(model, x_tensor)  # L x (B, T, k)

        for b_pos, idx in enumerate(indices_batch):
            cats_arr = block_cats[idx]       # (T,)
            toks_arr = block_inputs[idx]     # (T,)
            centro = block_centros[idx]
            area = CENTRO_TO_AREA.get(centro, "Outro")

            for layer_idx in range(num_layers):
                route = routings[layer_idx][b_pos]  # (T, k)
                # Contagem por centro / área (todos os tokens do bloco pertencem ao mesmo documento)
                flat_e = route.reshape(-1)
                c_vec = np.bincount(flat_e, minlength=num_experts)
                centro_counts[layer_idx][centro] += c_vec
                area_counts[layer_idx][area] += c_vec

                # Contagem por categoria linguística de token
                for cat_idx, cat_name in enumerate(TOKEN_CATEGORIES):
                    mask = cats_arr == cat_idx
                    if mask.any():
                        cat_e = route[mask].reshape(-1)
                        cat_counts[layer_idx][cat_name] += np.bincount(cat_e, minlength=num_experts)

            # Tokens específicos na camada final (Camada 3)
            last_route = routings[last_layer_idx][b_pos]  # (T, k)
            for t_pos in range(batch_len):
                tid = int(toks_arr[t_pos])
                token_total_counts[tid] += last_route.shape[1]
                for e_id in last_route[t_pos]:
                    token_expert_counts[int(e_id)][tid] += 1

    print(
        f"[{run_name}] Analisando {len(df)} docs ({len(full_indices)} blocos cheios + "
        f"{len(short_indices)} blocos finais) em {device}..."
    )
    for start in range(0, len(full_indices), batch_size):
        accumulate_batch(full_indices[start:start + batch_size])
    for idx in short_indices:
        accumulate_batch([idx])

    # Salvar CSVs versionados
    out_dir.mkdir(parents=True, exist_ok=True)
    save_distribution_csv(out_dir / f"{run_name}_by_token_category.csv", "category", cat_counts, num_experts)
    save_distribution_csv(
        out_dir / f"{run_name}_by_centro.csv",
        "sigla_centro",
        centro_counts,
        num_experts,
        extra_col=("area", CENTRO_TO_AREA),
    )
    save_distribution_csv(out_dir / f"{run_name}_by_area.csv", "area", area_counts, num_experts)

    # Top tokens enriquecidos por especialista na Camada 3 (mínimo de 150 ocorrências para evitar ruído)
    layer3_totals = np.sum(list(cat_counts[last_layer_idx].values()), axis=0)
    layer3_priors = layer3_totals / max(1, layer3_totals.sum())
    top_tokens_rows = []
    for e_id in range(num_experts):
        scored = []
        prior = float(layer3_priors[e_id])
        for tid, cnt_e in token_expert_counts[e_id].items():
            tot_t = token_total_counts[tid]
            if tot_t < 150:
                continue
            share = cnt_e / tot_t
            lift = share / max(prior, 1e-9)
            piece = tokenizer.decode([tid]).replace("\n", "\\n")
            scored.append((lift, share, cnt_e, tot_t, piece))
        scored.sort(reverse=True)
        for rank, (lift, share, cnt_e, tot_t, piece) in enumerate(scored[:10], start=1):
            top_tokens_rows.append({
                "expert": f"E{e_id}",
                "rank": rank,
                "token_text": piece,
                "count_in_expert": cnt_e,
                "total_token_allocations": tot_t,
                "share_pct": round(share * 100.0, 2),
                "lift_vs_layer3": round(lift, 2),
            })

    top_tok_path = out_dir / f"{run_name}_top_tokens_layer3.csv"
    with top_tok_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            ("expert", "rank", "token_text", "count_in_expert", "total_token_allocations", "share_pct", "lift_vs_layer3"),
        )
        writer.writeheader()
        writer.writerows(top_tokens_rows)

    # Gerar heatmaps prontos para o artigo
    label_title = "Treino 2 (MoE Mesmos Ativos, h=512)" if "active" in run_name else "Treino 3 (MoE Mesmos Totais, h=128)"
    plot_enrichment_heatmap(
        cat_counts,
        list(TOKEN_CATEGORIES),
        CATEGORY_LABELS,
        num_experts,
        f"Especialização por tipo de token — {label_title}",
        fig_dir / f"{run_name}_heatmap_tokens.png",
    )
    plot_enrichment_heatmap(
        centro_counts,
        centros,
        {c: f"{c} ({CENTRO_TO_AREA.get(c, '')})" for c in centros},
        num_experts,
        f"Especialização por centro (sigla_centro) — {label_title}",
        fig_dir / f"{run_name}_heatmap_centros.png",
    )

    # Resumo quantitativo (desvio máximo em p.p. por camada: categorias vs. centros vs. áreas)
    def max_dev_by_layer(counts_dict):
        res = {}
        for l_idx, gdict in sorted(counts_dict.items()):
            ltot = np.sum(list(gdict.values()), axis=0)
            base = ltot / max(1, ltot.sum())
            best = 0.0
            best_desc = ""
            for name, c in gdict.items():
                if c.sum() == 0:
                    continue
                diffs = (c / c.sum() - base) * 100.0
                e_best = int(np.argmax(np.abs(diffs)))
                if abs(diffs[e_best]) > abs(best):
                    best = float(diffs[e_best])
                    best_desc = f"{name} -> E{e_best} ({best:+.2f} p.p.)"
            res[f"layer_{l_idx}"] = {"max_dev_pp": round(abs(best), 2), "peak": best_desc}
        return res

    summary = {
        "run_name": run_name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha256,
        "documents": len(df),
        "token_category_specialization": max_dev_by_layer(cat_counts),
        "sigla_centro_specialization": max_dev_by_layer(centro_counts),
        "area_specialization": max_dev_by_layer(area_counts),
    }
    summary_path = out_dir / f"{run_name}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Analisa especialização de especialistas MoE na validação.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint específico (omitido = analisa Treinos 2 e 3).")
    parser.add_argument("--run-name", default=None, help="Nome do experimento ao passar --checkpoint.")
    parser.add_argument("--val-parquet", type=Path, default=PROJECT_ROOT / "corpus/val.parquet")
    parser.add_argument("--tokenizer", type=Path, default=PROJECT_ROOT / "corpus/tokenizer_16k/tokenizer.json")
    parser.add_argument("--out-dir", type=Path, default=None, help="Diretório de saída (padrão: logs/<modelo>/analysis/)")
    parser.add_argument("--fig-dir", type=Path, default=PROJECT_ROOT.parent / "markdown/figuras")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.checkpoint is not None:
        run_name = args.run_name or args.checkpoint.parent.name
        targets = [(run_name, args.checkpoint)]
    else:
        targets = [
            ("moe_active", PROJECT_ROOT / "runs/moe_active/latest.pt"),
            ("moe_total", PROJECT_ROOT / "runs/moe_total/latest.pt"),
        ]

    for run_name, ckpt_path in targets:
        analyze_checkpoint(
            checkpoint_path=ckpt_path,
            val_parquet_path=args.val_parquet,
            tokenizer_path=args.tokenizer,
            run_name=run_name,
            out_dir=args.out_dir or PROJECT_ROOT / "logs" / run_name / "analysis",
            fig_dir=args.fig_dir,
            batch_size=args.batch_size,
            device_name=args.device,
        )


if __name__ == "__main__":
    main()
