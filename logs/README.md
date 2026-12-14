# Resultados dos experimentos — origem e leitura dos arquivos

Esta pasta registra todos os artefatos oficiais produzidos na suíte experimental padronizada em NVIDIA Tesla T4 (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, `seed = 123`) pelo notebook `colab/run_all_colab.ipynb`. Cada etapa rodou em subprocesso Python independente com `TORCHINDUCTOR_CACHE_DIR` e `TRITON_CACHE_DIR` vazios e exclusivos. Os checkpoints correspondentes ficam em `../runs/` e as configurações de entrada em `../configs/`.

## Organização

| Pasta / arquivo | Conteúdo |
|---|---|
| [vanilla/](vanilla/) | Treino 1 — GPT-2 denso (`h=1024`) |
| [moe_active/](moe_active/) | Treino 2 — MoE mesmos ativos (`8E/top-2`, `h=512`, roteador FP32) |
| [moe_total/](moe_total/) | Treino 3 — MoE mesmos totais (`8E/top-2`, `h=128`, roteador FP32) |
| [rmsnorm_swiglu/](rmsnorm_swiglu/) | Treino 4 — RMSNorm + SwiGLU (`h=688`) |
| [benchmark_pipeline.csv](benchmark_pipeline.csv) | Benchmark cumulativo oficial dos 5 estágios (`5/5 ok`) |
| [sdpa_backend_probe.json](sdpa_backend_probe.json) | Sonda isolada de backend SDPA via `torch.profiler` na T4 (`SM 7.5`) |
| [session_manifest.json](session_manifest.json) | Comandos e tempos externos de subprocesso registrados pelo notebook |
| [base-verification.json](base-verification.json) | Verificação local em CPU (`tests/verify_base.py`) |
| [plots/](plots/) | Gráfico oficial do benchmark (`peak_allocated_mib`) |

> **Preservação:** não execute treinos ou benchmarks apontando para `logs/` ou `runs/`. Use sempre `--log-path logs_repro/...` e `--checkpoint-path runs_repro/...`.

## 1. Histórico de treinamento (`<modelo>.csv`) e sumário (`<modelo>_run_summary.json`)

Cada pasta contém:
- `<modelo>.csv`: 6.702 passos sequenciais com `step`, `tokens_seen`, `train_loss`, `val_loss`, `val_perplexity`, `val_bpb`, `learning_rate`, `step_duration_seconds`, `tokens_per_s`, `cuda_peak_mib` (pico exclusivo de treino), `total_training_seconds`, `amp_skipped_step` e (nos MoEs) `aux_loss`, `expert_load_min`, `expert_load_max`.
- `<modelo>_run_summary.json`: decomposição completa do tempo de parede (`init_seconds`, `first_step_seconds`, `steps_sum_seconds`, `steady_steps_seconds`, `validation_seconds`, `checkpoint_seconds`, `total_wall_seconds`), 4 definições de throughput, picos de VRAM separados (`train_peak_*` vs. `session_peak_*`), versões de ambiente e hashes SHA-256 de config, `corpus.npz`, checkpoint e todos os 13 arquivos `.py` executados.

*Nota sobre o Treino 4 (`rmsnorm_swiglu`):* a VM desconectou após o checkpoint do passo `4.500` e retomou automaticamente via `--resume` com RNG restaurado (passos `4.501..6.702`). Por isso, `rmsnorm_swiglu_run_summary.json` soma duas compilações (`25,2 s` no passo 1 + `29,2 s` no passo `4.501`) e duas inicializações (`12,5 s`), enquanto `session_manifest.json` registra o tempo externo da sessão final de retomada (`146,2 s`).

## 2. Avaliação final — `<modelo>_val_evaluation.json`

Gerado por `evaluate.py` sobre `corpus/val.txt` (`1.575.936` tokens avaliados, `7.884.234` bytes pela convenção oficial da disciplina com `EOT = 1` byte), incluindo `loss`, `perplexity`, `bpb` e 60 tokens *greedy* para os 3 prompts fixos.

## 3. Dinâmica dos especialistas por passo — `<modelo>_experts.csv`

Gravado pelo `train.py` em **todos os 6.702 passos** nas 4 camadas (`26.808` linhas por MoE), registrando `step`, `tokens_seen`, `layer`, `aux_loss` e `expert_0..expert_7` (frações no lote atual, soma = `1,0`, referência uniforme = `12,5%`). Permite observar diretamente o desequilíbrio transitório inicial nas camadas profundas (passos ~39–230) e a estabilização posterior sem abandono de especialistas.

## 4. Especialização na validação — `analysis/`

Gerado por `moe/analyze_moe.py` sobre os 1.152 documentos de `corpus/val.parquet`:
- `_by_token_category.csv`: 5 categorias heurísticas (`citacao`, `numero`, `pontuacao`, `funcional`, `conteudo`).
- `_by_centro.csv`: todos os 11 centros (`sigla_centro`).
- `_by_area.csv`: agrupamento por grande área.
- `_top_tokens_layer3.csv`: tokens mais enriquecidos ($\ge 150$ alocações) e `lift_vs_layer3` na Camada 3.
- `_summary.json`: desvios máximos em p.p. por camada e SHA-256 do checkpoint analisado.

## 5. Sonda SDPA e benchmark — `sdpa_backend_probe.json` e `benchmark_pipeline.csv`

- `sdpa_backend_probe.json` comprova via `torch.profiler` que, na Tesla T4 (`SM 7.5`), o backend forçado `FLASH_ATTENTION` não está disponível e o PyTorch SDPA despacha automaticamente **Memory-Efficient Attention** (`fmha_cutlassF/B_f16_aligned_64x64_*_sm75` em treino compilado FP16; `fmha_cutlassF_f32_aligned_64x64_rf_sm75` em avaliação FP32 com `inference_mode`).
- `benchmark_pipeline.csv` contém exatamente os 5 estágios cumulativos (`00_antes_fp32` até `04_depois_compile`), todos com `status = ok`, correspondendo 1-para-1 à Tabela 2 e à Figura 1 do artigo.
