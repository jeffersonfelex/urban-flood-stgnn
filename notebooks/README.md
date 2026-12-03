# Exploração e figuras

Para gerar as tabelas pareadas e o relatório de uma execução concluída, seguir
[Análise dos resultados do Camber](../docs/results_analysis.md). O comando funciona
sem abrir notebooks ou carregar checkpoints.

Use notebooks para inspecionar geometria, eventos e resultados exportados. Não
crie splits ou normalizadores paralelos ao pipeline. Mova transformações reutilizáveis
para `src/urban_flood_stgnn/`. Mantenha dados volumosos e checkpoints fora do Git.

## Conteúdo

| Arquivo | Para quê |
|---|---|
| `01_dataset_overview.ipynb` | Splits, chuva, picos, disponibilidade de cada alvo, hidrograma de um evento, extensão da inundação e tabela LaTeX do dataset |
| `02_experiment_results.ipynb` | RMSE e CSI por antecedência, matriz de confusão, ROC e precisão-revocação, curvas de treino e erro por relação (vazão, velocidade, volume) |
| `figures.py` | Funções de gráfico (tamanho de coluna do IEEE, paleta para daltonismo) e `save` |

Os notebooks são versionados **sem saídas**. Instale o extra e abra-os no VS Code ou no
JupyterLab, escolhendo o kernel do `.venv` do projeto:

```powershell
uv sync --locked --extra dev --extra trees --extra notebooks
```

## Como usar

- `01` lê `data/processed/ufb_all` (um evento por vez, memória constante); `02` lê a execução
  mais recente em `results/runs/`. Para outros caminhos, defina `UFB_DATA`, `UFB_RUN`,
  `UFB_MODEL` e `UFB_HORIZON` antes de abrir o notebook.
- `save` grava PDF, PNG e um `.json` de proveniência (fonte, commit e se os dados são sintéticos).
- **Dados reais** vão para `paper/figures/`. **Dados sintéticos** recebem uma marca d'água e vão
  para `notebooks/output/` (ignorada pelo Git), então não chegam ao artigo por acidente.
- Os números vêm dos relatórios da execução. Intervalos de bootstrap mostram a amostragem de
  eventos de um modelo; alegações entre modelos devem sair do `urban-flood compare`.
- Os limiares e a calibração foram fixados na validação; as métricas dos gráficos são de teste.
