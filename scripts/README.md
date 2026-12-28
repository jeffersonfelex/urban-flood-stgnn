# Entradas de execução

Os dois estudos atuais têm roteiro próprio: [simulações](../docs/matched_information_run.md) e
[dados medidos](../docs/real_data_run.md). `convert_measured_levels.py` prepara os dados medidos, e
`paper_results.py` refaz as tabelas e figuras do [artigo](../paper/README.md) a partir de `paper/results`, sem dados nem treino.

A [rodada curta](../docs/continuation_study.md) usa
`python -m urban_flood_stgnn.continuation` para seis continuacoes de tres epocas,
selecionadas apenas na validacao. A [avaliacao independente](../docs/independent_evaluation.md)
requer dados novos auditados depois de congelar a selecao.

O [estudo de desenvolvimento](../docs/validation_study.md) usa
`python -m urban_flood_stgnn.development` para ablações de treino/validação sem
abrir arrays dos eventos de teste.

O [diagnostico de tendencia e fases](../docs/trend_diagnostic.md) usa
`python -m urban_flood_stgnn.trend_diagnostic` para avaliar um baseline causal
fixo e repetir a inferencia dos checkpoints na validacao. Depois execute
`python scripts/plot_trend_diagnostic.py PASTA_DO_DIAGNOSTICO` para gerar figuras.

O [armazenamento Drive](../docs/drive_storage.md) usa
`python -m urban_flood_stgnn.drive_storage` para listar, preparar datasets
verificados e arquivar resultados. `camber_job.py` aceita `--drive-dataset`,
`--drive-catalog` e `--publish-drive`, com dados ativos no disco do no.

A [investigação 1D](../docs/drain_1d_audit.md) usa
`python scripts/audit_drain_1d.py SHAPEFILES STATIC [CSV_1D]` apenas para
descrever os arquivos, sem escore nem referência vertical.

As tabelas e figuras do [manuscrito](../paper/README.md) vêm de
`python scripts/consolidate_external_results.py --out results/runs/NOVA_PASTA`.

O [protocolo híbrido](../docs/hybrid_protocol.md) usa
`python scripts/hybrid_prepare.py folds|time-epoch` para gravar as dobras por família
e medir uma época, abrindo só eventos do treino. A execução usa
`python -m urban_flood_stgnn.hybrid stage1|stage2|evaluate DADOS --folds configs/hybrid/folds.json --output PASTA`;
`evaluate` abre a validação uma única vez.

As entradas de [Camber e CARTO](../docs/platforms.md) usam `camber_job.py` e
`export_carto.py`. O exportador geográfico requer o extra `geo`.

Use o CLI instalado em vez de duplicar lógica em scripts:

```powershell
uv run python -m urban_flood_stgnn --help
uv run python -m urban_flood_stgnn run --config configs/smoke.json
```

Scripts futuros de extração SWMM/GIS devem preservar unidades, IDs, datum, versão
e famílias de eventos. A lógica reutilizável pertence ao pacote.

## UrbanFloodBench (release completa)

`build_urbanfloodbench.py` gera, por rede, as tabelas de arestas já unidas aos atributos
estáticos e um mapeamento CSV com fatores de conversão de pés/polegadas para SI. Depois,
o CLI converte e valida:

```powershell
uv run --no-project python scripts/build_urbanfloodbench.py data/raw/Dataset_Rerelease/Models data/processed/ufb
uv run python -m urban_flood_stgnn import-csv data/processed/ufb/mapping_Model_1.json --output data/processed/ufb/model_1
uv run python -m urban_flood_stgnn import-csv data/processed/ufb/mapping_Model_2.json --output data/processed/ufb/model_2
uv run python -m urban_flood_stgnn validate data/processed/ufb/model_1
```

Alvos gravados por evento: profundidade, chuva, vazão (dutos 1D, arestas 2D e troca 1D–2D na
aresta `surface_to_drain`), velocidade (arestas 1D e 2D) e volume das células 2D. A vazão de
troca vem do `inlet_flow` dos nós 1D (positivo de 2D para 1D, conforme a página do Kaggle; nos
dados piloto quase todos os valores são positivos, o que é coerente) e só entra em uma das duas
relações para não duplicar o alvo.

Decisões a revisar (também gravadas em `vertical_reference` do manifesto): eventos de teste
oficiais ficam de fora (níveis ocultos); o mesmo número de evento é a mesma família nas duas
redes (não verificado); base 1D é o menor nível simulado quando fica abaixo da cota de fundo
listada; unidades presumidas em pés para as duas redes; 12 células 2D de área zero do Model_1
ficam com profundidade e volume NaN.
