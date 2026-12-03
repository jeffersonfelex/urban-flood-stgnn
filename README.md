# Urban Flood ST-GNN

Framework de pesquisa para nowcasting de alagamentos urbanos em grafos de drenagem
e superfície, com horizontes de **15, 30, 60 e 120 minutos**. Implementa mensagens
heterogêneas, recorrência temporal, previsão autorregressiva e avaliação reproduzível.

O pipeline passou nos testes com fixtures sintéticas e tem um piloto exploratório
com 137 eventos simulados do UrbanFloodBench. A auditoria e os resultados estão em
[datasets](docs/datasets.md) e no [backlog](docs/backlog.md). A replicação com múltiplas
sementes, a comparação com baselines e a validação operacional seguem pendentes.

## Instalação

Python 3.11+; Python 3.12 é utilizado no desenvolvimento e na CI, fixado para o uv
em `.python-version`. Com [uv](https://docs.astral.sh/uv/):

```powershell
uv sync --locked --extra dev --extra trees
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

O lockfile fixa as dependências e o índice de PyTorch CPU. Para uma instalação com
CUDA, crie um ambiente separado e instale a distribuição de PyTorch adequada ao
seu hardware; registre esse ambiente nos experimentos. Não há requisito de GPU.

Alternativa com Python e pip:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,trees]"
```

Se o repositório está numa pasta sincronizada (OneDrive), mantenha o ambiente fora dela:
defina a variável de usuário `UV_PROJECT_ENVIRONMENT` (por exemplo,
`C:\Users\<usuário>\.venvs\urban-flood-stgnn`) e rode `uv sync` de novo.

O pip resolve as faixas do `pyproject.toml`, sem reproduzir exatamente o `uv.lock`.
Nos comandos abaixo, `uv run python` pode ser substituído pelo Python da `.venv`.

## Exemplo completo

```powershell
uv run python -m urban_flood_stgnn synthetic
uv run python -m urban_flood_stgnn validate data/processed/synthetic
uv run python -m urban_flood_stgnn run --config configs/smoke.json
uv run python -m urban_flood_stgnn forecast --checkpoint results/runs/smoke/stgnn_seed7/checkpoint.pt --data data/processed/synthetic --network toy --event event_011 --output results/runs/forecast.npz --explain
uv run python -m urban_flood_stgnn compare --baseline results/runs/smoke/persistence --candidate results/runs/smoke/stgnn
```

A configuração smoke treina persistência, GRU e ST-GNN por duas épocas. Para repetir,
escolha outro diretório com `run --output results/runs/smoke_02`; a ferramenta recusa
sobrescrever dados e experimentos existentes. `forecast` usa por padrão o último
instante do evento; `--issue-index` permite escolher outro instante com histórico suficiente.

Cada experimento gera:

- `provenance.json`: configuração, hashes SHA-256, versões, eventos por split e normalizadores.
- `summary.json`: métricas macro por evento, modelo, seed e horizonte.
- `MODEL_seedN/report.json`: regressão, inundação, alertas, extremos, ranking e custo.
- `history.json`, `checkpoint.pt` ou árvores XGBoost em JSON, e previsões NPZ por evento.

Os checkpoints neurais incluem pesos, normalizadores, passo temporal, calibração e
limiar de alerta. A inferência exporta profundidade em metros, probabilidade,
vazão assinada em m³/s e ranking dos pontos críticos. `--explain` mede sensibilidade
ao mascaramento de grupos de entradas; não constitui explicação causal.
Saídas sem suporte são NaN: CNN não prevê nós 1D, e vazões só são expostas para
tipos de relação que tiveram alvos observados no treinamento.

`compare` recebe dois prefixos `EXECUÇÃO/MODELO`, que podem vir de execuções
diferentes (por exemplo, `stgnn` com e sem `no_coupling`). Para cada horizonte,
reporta a diferença candidato − baseline de RMSE, RMSE de superfície, CSI e PR-AUC,
pareada por evento de teste e média entre seeds, com bootstrap por família de chuva.
Recusa execuções com hashes de dados ou eventos de teste diferentes.

## Dados públicos

O formato canônico usa `manifest.json`, um grafo NPZ por rede e um NPZ por evento.
Leia [o contrato e o adaptador CSV](docs/data_contract.md) antes de converter dados.

```powershell
uv run python -m urban_flood_stgnn import-csv configs/my_mapping.json --output data/processed/network_a
uv run python -m urban_flood_stgnn merge data/processed/network_a data/processed/network_b --output data/processed/benchmark
uv run python -m urban_flood_stgnn validate data/processed/benchmark
uv run python -m urban_flood_stgnn run --config configs/benchmark.json
```

`configs/csv_mapping.example.json` ilustra mapeamento explícito de tabelas longas
1D, 2D e conexões. Ele precisa ser preenchido e ajustado aos arquivos da versão
adquirida. Não é um adaptador validado para os formatos brutos de UrbanFloodBench
ou TU Delft; arquivos SWMM binários, shapefiles e matrizes largas precisam de
extração prévia documentada. Downloads volumosos não são automáticos.

Fontes candidatas e auditorias pendentes estão em [datasets](docs/datasets.md).
Dados, checkpoints e resultados volumosos ficam fora do Git.

## Modelos e experimentos

`configs/benchmark.json` inclui persistência, GRU, XGBoost, CNN de superfície,
GNN sem recorrência, variantes de Graph-WaveNet e DCRNN, e ST-GNN. Todas usam chuva
somente até a emissão. As implementações de referência aqui são **variantes locais**;
as diferenças estão descritas no [protocolo](docs/protocol.md).

Modifique uma cópia da configuração para cada experimento:

- `ablation`: `none`, `no_coupling`, `static_gates` ou `regression_only`.
- `sensor_dropout`: fração de sensores de profundidade removidos de todo o histórico
  de cada evento de validação/teste: o conjunto perdido é sorteado uma vez por evento
  e seed, e permanece fora em todas as janelas do evento.
- `train_network` e `test_network`: redes origem e destino para transferência.
- `finetune_fraction`: `0.0` para ausência de ajuste; `0.1` para ajuste com famílias
  do treino da rede destino, arredondado para cima e registrado na proveniência.
- `aux_weights`: pesos de perdas auxiliares, `{"velocity": w, "volume": w, "peak": w}`; vazio
  por padrão (sem efeito). Compare com e sem eles usando `compare`, nunca por intervalos por
  seed. `velocity` e `volume` exigem esses campos nos eventos (veja o contrato de dados); `peak`
  penaliza o erro do pico de profundidade por nó ao longo do horizonte. O relatório traz vazão,
  velocidade e volume por relação/tipo de nó. Os pesos devem ser escolhidos na validação.
- `weight_decay` (AdamW; `0.0` equivale ao Adam anterior), `lr_schedule` (`none`, `plateau` ou
  `cosine`) e `loss` (`mse` ou `huber`, mais robusta a erros de picos extremos): os padrões
  reproduzem o treino anterior. Não há garantia de ganho: escolha na validação e confirme com
  `compare`. O relatório de inundação inclui matriz de confusão, `pr_auc` e `roc_auc`.
- `seeds`: `[7, 19, 43]` no benchmark; `device`: `cpu` por padrão.

A calibração é ajustada na validação do cenário configurado. Para estudos de robustez
com calibração fixa entre cenários, reutilize o checkpoint e aplique as máscaras aos
dados de entrada. Não compare cenários recalibrados como se tivessem o mesmo limiar.

Os modelos neurais preveem profundidade nodal e vazão em arestas, com volume
e velocidade como alvos auxiliares opcionais. O comando `forecast` exporta
profundidade, probabilidade de inundação e vazão. Um experimento exige
um único passo temporal compartilhado. Horizontes incompatíveis são rejeitados,
sem interpolação silenciosa. CNN requer índices de raster fornecidos e só é avaliada
nos nós de superfície; XGBoost e persistência são baselines de profundidade.

## Organização e pesquisa

Código em `src/urban_flood_stgnn/`; testes em `tests/`; configurações em `configs/`;
documentação em `docs/`; manuscrito inicial em `paper/`. `scripts/` e `notebooks/`
documentam os pontos de entrada e o uso de exploração.

Consulte [o plano de pesquisa e roadmap](docs/research_plan.md),
[o protocolo de avaliação](docs/protocol.md), [a matriz de literatura](docs/literature.md)
e [AGENTS.md](AGENTS.md).
