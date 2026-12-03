# Tendencia causal e diagnostico por fase

Execute no ambiente CUDA separado descrito em `cuda_environment.md`, com o codigo
deste checkout no `PYTHONPATH` e `CUBLAS_WORKSPACE_CONFIG=:4096:8`:

```powershell
python -m urban_flood_stgnn.trend_diagnostic --study CAMINHO_DA_TRIAGEM --output NOVA_PASTA
```

A entrada e uma triagem CUDA concluida, com `plan.json` e os checkpoints de validacao
das variantes `reference` e `without_flow`. A pasta de saida deve ser nova. Nao ha
treino, calibracao de classificacao, otimizacao de hiperparametros ou leitura dos
arrays de teste. Dados publicos do UrbanFloodBench sao simulacoes hidraulicas.

O baseline local `linear_trend` ajusta, por no, uma inclinacao OLS sobre observacoes
finitas nos ultimos 60 minutos. A previsao parte da ultima profundidade observada,
avanca essa inclinacao no tempo e aplica piso zero. Menos de duas observacoes
produz inclinacao zero. Uma janela sem observacoes usa o preenchimento causal
existente (media congelada do treino quando nao existe passado observado).
Nao se escolhem tamanho de janela, suavizacao ou teto usando os resultados.

Para cada horizonte, no e janela, a trajetoria alvo entre emissao e horizonte define:

- `peak`: maximo interno supera ambos os extremos em mais de 1 mm;
- `rise`: caso restante com aumento entre extremos maior que 1 mm;
- `recession`: caso restante com queda maior que 1 mm;
- `near_stationary`: caso restante com variacao entre extremos de ate 1 mm;
- `unknown`: algum valor ausente na trajetoria.

Essa e uma classificacao retrospectiva descritiva. Os valores futuros usados nos
rotulos nunca entram nas previsoes. Uma pequena variacao entre extremos nao prova
que toda a trajetoria ficou constante; o criterio de pico tem prioridade. As fases
podem mudar conforme o horizonte. Nao use esses rotulos como criterio operacional
de escolha de modelo, pois nao estao disponiveis na emissao.

Os erros sao acumulados por evento, horizonte, rede, tipo de no e fase. As sementes
7/19/43 sao primeiro promediadas dentro de cada evento. A agregacao e macro por
evento, e o bootstrap pareado existente reamostra familias inteiras (1.000 vezes,
seed 7). IDs de evento compartilhados entre redes continuam sendo identidades
distintas. Intervalos por fase sao exploratorios, sem correcao de multiplicidade.
Subconjuntos tem contagens diferentes; compare modelos dentro de cada subconjunto.

Artefatos: `event_metrics.csv`, `summary.csv`, `paired_validation.json`, `plan.json`,
`audit.json` e `report.md`. O replay neural exige que RMSE e contagens reproduzam
os resultados anteriores, com tolerancia absoluta de 1e-6 metro para RMSE.
Hashes dos dados de validacao, checkpoints e implementacao ficam registrados.
