# GPT-2 em português · UFCG (Trilha Pós-graduação)

Implementação do zero da Atividade 1 sobre o corpus de introduções de trabalhos acadêmicos da UFCG (`27.451.491` tokens de treino, `1.576.142` tokens de validação, vocabulário BPE `16.000`, contexto `256`, `4` camadas, `4` cabeças, dimensão `256`, `1` época = `6.702` passos = `27.451.392` tokens, `seed = 123`).

O projeto parte do [GPT-2 de Sebastian Raschka](https://github.com/rasbt/LLMs-from-scratch) e inclui otimizações de treino, duas variantes MoE e uma variante com RMSNorm e SwiGLU.

Para calcular o BPB com os pesos congelados, siga [Como avaliar um arquivo de teste](#como-avaliar-um-arquivo-de-teste).

**Link para o Drive com checkpoints e artigo:** [DRIVE](https://drive.google.com/drive/folders/1wLkqepxI80dFouahK4sSRUWszN5oHgYN?usp=sharing).
## Estrutura do projeto

```text
gpt2-ufcg/
├── gpt.py               # Arquitetura GPT-2 (ativa MoE / RMSNorm / SwiGLU via flags JSON)
├── data.py              # Tokenização -> data/corpus.npz (uint16) + TokenBlocks + training_loader (RNG isolado)
├── train.py             # Fluxo principal de treino (decomposição de wall-clock, VRAM isolada, _run_summary.json)
├── training/            # Funções auxiliares de treino
│   ├── optimizer.py     # AdamW, warmup e cosine decay
│   ├── precision.py     # Seleção FP32/FP16/BF16
│   ├── checkpoint.py    # Salvamento atômico + estados de RNG (CPU/CUDA) e timing_state
│   ├── logging.py       # Métricas por passo e log de especialistas em todos os 6.702 passos
│   └── validation.py    # Avaliação periódica nos 10 pontos de validação
├── benchmark.py         # Benchmark cumulativo (5 estágios) + sonda CUDA de backend SDPA
├── evaluate.py          # Loss, perplexidade, BPB oficial (EOT=1) e amostras greedy dos 3 prompts fixos
├── evaluate_all.py      # Avaliação dos quatro checkpoints com conferência de hashes e saída CSV/JSON
├── generate.py          # Inferência local interativa / sampling
├── plot_results.py      # Gráficos de curvas, benchmark (VRAM alocada) e utilização MoE
├── moe/                 # Treinos 2 e 3: MoE (8 especialistas, top-2, roteador FP32, Switch aux_loss) + análise
│   ├── moe_vanilla.py
│   └── analyze_moe.py
├── treino4/             # Treino 4: RMSNorm + SwiGLU (estilo Llama, h=688)
│   ├── rmsnorm.py
│   └── swiglu.py
├── configs/             # Receitas JSON dos 4 experimentos
│   ├── vanilla.json
│   ├── moe_active.json
│   ├── moe_total.json
│   └── rmsnorm_swiglu.json
├── logs/                # Logs oficiais, sonda SDPA, sumários e análises; veja logs/README.md
├── tests/               # Verificações locais (verify_base, verify_moe, verify_treino4, verify_pipeline)
└── colab/               # Notebook unificado isolado (run_all_colab.ipynb) e empacotador (package_colab.py)
```

Consulte [logs/README.md](logs/README.md) para detalhes de origem e leitura de cada CSV e JSON.

## Resultados oficiais (Validação · Tesla T4 SM 7.5 · PyTorch 2.14.1+cu130 · 1 época = `6.702` passos)

| Experimento | Config | Parâm. totais | Parâm. ativos | Loss val | PPL val | BPB val | Regime (tok/s) | Tempo de parede interno | VRAM treino |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Treino 1 — Vanilla** | `configs/vanilla.json` | `11.414.016` | `11.414.016` | `4,7093` | `110,98` | `1,3580` | `159.616` | `333,7 s` | `1.122,7 MiB` |
| **Treino 2 — MoE Ativos (`h=512`)** | `configs/moe_active.json` | `17.733.120` | `11.423.232` | **`4,6252`** | **`102,02`** | **`1,3338`** | `53.370` | `725,2 s` | `1.241,2 MiB` |
| **Treino 3 — MoE Totais (`h=128`)** | `configs/moe_total.json` | `11.429.376` | `9.847.296` | `4,7967` | `121,11` | `1,3832` | `57.081` | `676,3 s` | `1.108,3 MiB` |
| **Treino 4 — RMSNorm + SwiGLU (`h=688`)** | `configs/rmsnorm_swiglu.json` | `11.422.976` | `11.422.976` | `4,6910` | `108,96` | `1,3528` | **`161.276`** | `353,8 s`* | **`1.076,3 MiB`** |

\* A VM desconectou após o passo 4.500 do Treino 4. O treino retomou do checkpoint com `--resume` e restaurou os estados de RNG. Os **353,8 s** de tempo de parede interno acumulado incluem o primeiro passo de cada sessão (25,2 s e 29,2 s). Esses tempos medem os passos completos, incluindo a compilação.

A coluna **Regime** exclui o primeiro passo de cada sessão. No Treino 4, os 6.700 passos restantes somaram 170,16 s e renderam **161.276 tokens/s**. Já o campo `aggregate_after_step1` exclui apenas o passo 1 e inclui a retomada no passo 4.501, resultando em **137.648,78 tokens/s**. Veja o [cálculo a partir do CSV](logs/README.md#throughput-do-treino-4).

## Hashes SHA-256 dos 4 checkpoints congelados

| Experimento | Caminho do checkpoint | SHA-256 |
|---|---|---|
| **Treino 1 — Vanilla** | `runs/vanilla/latest.pt` | `c707f328f1ce5bee3aeca28d3fb55cfb61f307e3baaa8ca25c80f92f2b26565b` |
| **Treino 2 — MoE Ativos** | `runs/moe_active/latest.pt` | `a7d139fdf93952373014f35bfb758b4d419ef9218ad5e36befa49454aab48ee3` |
| **Treino 3 — MoE Totais** | `runs/moe_total/latest.pt` | `e2c6779710a59501b03cd07f9a697c7749ac22f16845a8a282e02bd23ecf4d8d` |
| **Treino 4 — RMSNorm + SwiGLU** | `runs/rmsnorm_swiglu/latest.pt` | `92d416f920b43c1a86dfbb9bb3665ac312f0b728f0bdaaefb3035b180bb21e4f` |

## Como avaliar um arquivo de teste

Use `evaluate.py` diretamente com os pesos congelados. A avaliação não exige treino, cache `data/corpus.npz` ou execução do notebook. Ela lê o texto e os pesos sem modificá-los.

### Preparação

Na raiz de `gpt2-ufcg/`, com o ambiente Python ativo, instale as dependências com `python -m pip install -r requirements.txt`. Os pesos, o tokenizador e o texto de teste são fornecidos separadamente.

- Salve o texto original em UTF-8 como `corpus/test.txt` ou substitua esse caminho nos comandos. Se receber um ZIP, extraia o arquivo de texto.
- Use o tokenizador BPE original em `corpus/tokenizer_16k/tokenizer.json`. Preserve os separadores de documentos do arquivo. O código reconhece `<|endoftext|>` em uma linha própria e acrescenta o token de fim a cada documento.
- Coloque os checkpoints em `runs/<modelo>/latest.pt` conforme a tabela acima. Para avaliar um único modelo, basta ter o checkpoint correspondente.

Antes de avaliar, confira o SHA-256 de cada peso com a tabela acima. Se algum valor divergir, recupere o arquivo correto antes de continuar. No macOS ou Linux com `shasum`, use o comando abaixo.

```bash
shasum -a 256 runs/*/latest.pt
```

### Avaliar um modelo

O exemplo usa o MoE com parâmetros ativos equiparados ao Vanilla. Para outro modelo, troque apenas o caminho do checkpoint.

```bash
python evaluate.py corpus/test.txt \
  --checkpoint runs/moe_active/latest.pt \
  --tokenizer corpus/tokenizer_16k/tokenizer.json \
  --device cpu --batch-size 8
```

### Avaliar os quatro modelos e salvar os resultados

```bash
python evaluate_all.py corpus/test.txt
```

O comando confere os quatro SHA-256 dos pesos com os sumários em `logs/` e verifica o tokenizador original. Em seguida, executa `evaluate.py` uma vez por modelo, em CPU, com lotes de 8. Uma divergência de hash interrompe a execução. Para usar CUDA, acrescente `--device cuda`.

Se os arquivos estiverem fora do projeto, indique os caminhos com `--runs-dir` e `--tokenizer`. A pasta de pesos deve conter um subdiretório para cada modelo, com o respectivo `latest.pt`. Use `--output-dir` para escolher outra pasta de saída.

Cada execução concluída cria uma pasta exclusiva em `logs_repro/` e imprime o caminho. O arquivo `resultados.csv` contém uma linha por modelo. O arquivo `resultados.json` inclui também os hashes do texto e do tokenizador, o dispositivo e o tamanho do lote. O texto de entrada não é copiado para os relatórios.

O campo **`bpb`** indica os bits por byte no teste. Quanto menor o valor, melhor. Os resultados incluem `loss`, `perplexity`, `evaluated_tokens` e `evaluated_bytes`. O script confere se as contagens coincidem entre os quatro modelos. Registre o BPB de teste separadamente do BPB de validação.

O avaliador usa janelas completas de 256 tokens sem sobreposição. São necessários pelo menos 257 tokens após a tokenização para formar a primeira janela com os respectivos alvos. O trecho final que não completa uma janela fica fora do cálculo.

### Registrar o teste oficial

Use `logs_repro/` para ensaios. Quando o texto de teste oficial for liberado, execute a avaliação com os pesos congelados e uma pasta de saída versionável.

```bash
python evaluate_all.py corpus/test.txt --output-dir logs/teste
```

O comando imprime o caminho de uma nova pasta `logs/teste/teste-…/`. Confira os hashes e as contagens e adicione ao Git apenas `resultados.csv` e `resultados.json` dessa execução. Preserve o texto, o tokenizador e os pesos fora do repositório.

## Reprodução segura (sem sobrescrever logs nem checkpoints congelados)

Execute a partir de `gpt2-ufcg/` após instalar as dependências (`pip install -r requirements.txt`) e posicionar os arquivos do corpus oficial em `corpus/` (`train.txt`, `val.txt`, `val.parquet` e `tokenizer_16k/tokenizer.json`):

### 1. Preparar cache (`data/corpus.npz`) e rodar verificações locais

```bash
python data.py \
  --tokenizer corpus/tokenizer_16k/tokenizer.json \
  --train corpus/train.txt \
  --val corpus/val.txt \
  --output data/corpus.npz

python tests/verify_base.py --output logs_repro/base-verification.json
python tests/verify_moe.py
python tests/verify_treino4.py
python tests/verify_pipeline.py
```

### 2. Sonda SDPA e benchmark cumulativo dos 5 estágios (saída em pasta de reprodução)

```bash
python benchmark.py --device cuda --probe-sdpa-only --probe-output logs_repro/sdpa_backend_probe.json
python benchmark.py --device cuda --warmup-steps 15 --measure-steps 200 --output logs_repro/benchmark_pipeline.csv
```

### 3. Reproduzir cada um dos 4 treinos (1 comando por experimento, saída isolada)

> **Importante:** passe `--log-path` e `--checkpoint-path` apontando para `logs_repro/` e `runs_repro/` para **não sobrescrever** os logs oficiais (`logs/`) nem os checkpoints congelados (`runs/`).

```bash
# Treino 1 — GPT-2 Vanilla otimizado
python train.py --config configs/vanilla.json --device cuda \
  --log-path logs_repro/vanilla/vanilla.csv --checkpoint-path runs_repro/vanilla/latest.pt

# Treino 2 — MoE com mesmos parâmetros ativos (8 especialistas, top-2, h=512)
python train.py --config configs/moe_active.json --device cuda \
  --log-path logs_repro/moe_active/moe_active.csv --checkpoint-path runs_repro/moe_active/latest.pt

# Treino 3 — MoE com mesmos parâmetros totais (8 especialistas, top-2, h=128)
python train.py --config configs/moe_total.json --device cuda \
  --log-path logs_repro/moe_total/moe_total.csv --checkpoint-path runs_repro/moe_total/latest.pt

# Treino 4 — RMSNorm + SwiGLU (estilo Llama, h=688)
python train.py --config configs/rmsnorm_swiglu.json --device cuda \
  --log-path logs_repro/rmsnorm_swiglu/rmsnorm_swiglu.csv --checkpoint-path runs_repro/rmsnorm_swiglu/latest.pt
```

*(Adicione `--resume` em qualquer comando acima para retomar automaticamente do último checkpoint salvo com RNG restaurado.)*

### 4. Avaliar a reprodução na validação e analisar os especialistas

```bash
# Avaliar os pesos gerados na etapa 3 e gerar amostras
python evaluate.py corpus/val.txt \
  --checkpoint runs_repro/rmsnorm_swiglu/latest.pt \
  --tokenizer corpus/tokenizer_16k/tokenizer.json \
  --device cuda --sample-tokens 60

# Análise de especialização dos especialistas MoE (saída isolada)
python moe/analyze_moe.py --checkpoint runs_repro/moe_active/latest.pt --run-name moe_active \
  --out-dir logs_repro/moe_active/analysis --fig-dir logs_repro/plots --device cuda
```

### 5. Executar a suíte completa no Google Colab

Depois de preparar o cache na etapa 1, empacote o projeto com `python colab/package_colab.py --corpus corpus --output artifacts/gpt2-ufcg-colab.zip`, envie o ZIP e `colab/run_all_colab.ipynb` para `Meu Drive/gpt2-ufcg/` e execute o notebook em GPU **Tesla T4** (cada etapa roda em subprocesso Python isolado com `TORCHINDUCTOR_CACHE_DIR` e `TRITON_CACHE_DIR` limpos).

O ZIP do Colab inclui o corpus e o cache. Mantenha esse pacote privado.

## Inferência local e escolha dos pesos

```bash
python generate.py --model vanilla
python generate.py --model moe_active --max-new-tokens 100
python generate.py --model moe_total --temperature 0.8 --top-k 40 --top-p 0.9
python generate.py --model rmsnorm_swiglu --prompt "Este trabalho tem como objetivo" --seed 123 --temperature 0.8
```

Sem argumentos, usa `vanilla`, 60 novos tokens e decodificação `greedy` (`argmax`). A avaliação oficial em `evaluate.py` permanece estritamente `greedy`.
