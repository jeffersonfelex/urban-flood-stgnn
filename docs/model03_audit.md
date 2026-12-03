# Model 03 auditoria anterior ao escore

Registrado em 02/12/2026, antes de qualquer previsao no Model 03. A solucao
congelada (`linear_trend` contra persistencia) nao muda depois do Model 04.

## Fonte e integridade

Os ZIPs ficam no Google Drive em `urban-flood-stgnn/dataset/raw/Model_03_Part_1..10`
(copia do OneDrive institucional; o ZIP 41-50 foi recuperado do `.git`). Nao ha
checksums publicados; os hashes locais apenas fixam os bytes avaliados.

Teste `zipfile.testzip` no Colab em 02/12/2026: `StaticFiles.zip`, `ShapeFiles.zip`
e nove ZIPs dinamicos passaram no CRC, com 87 eventos distintos. O arquivo
`Model_03_Part_7/DynamicFiles61-70.zip` (2.600.730.624 bytes) nao abre como ZIP,
provavelmente truncado; a copia do OneDrive tem o mesmo tamanho. Faltam os IDs
8, 11, 12, 47, 52, 55, 58, 60, 64 e 90 (provavelmente os desse arquivo).

**Elegibilidade fixada antes do escore:** entram todos os eventos dos arquivos
que abrem e passam no `testzip`; o arquivo ilegivel fica listado em
`unavailable_archives`, com tamanho e hash, e nao contribui eventos. A decisao
depende so da integridade do arquivo. A coorte esta fixada no codigo
(`EXPECTED_UNAVAILABLE`, `EXPECTED_ABSENT`, maior ID 97): qualquer diferenca
interrompe a auditoria antes de criar a saida. Todos os arquivos sob
`Model_03_Part_*` (inclusive `ShapeFiles.zip` e pastas ja extraidas) entram no
inventario de hashes; um ZIP com nome inesperado e recusado.
Os nomes `DynamicFilesX-Y` nao indicam os IDs dos eventos.

## Estrutura e unidades

Cada evento esta em `train/event_N/` com os cinco CSVs do Model 04. Os estaticos
estao em `StaticFiles.zip`. Na inspecao do evento 15: 721 instantes de 5 minutos
(00:00 de 02/10/2024 a 12:00 de 04/10/2024); 2D com `rainfall` e `water_level`;
1D com `water_level`. Pastas ja extraidas em `Model_03_Part_1` nao sao lidas (so entram nos hashes):
o auditor le os CSVs diretamente dos ZIPs e a leitura completa confere o CRC.

A configuracao oficial `config_1d2d_model3.yaml` (repositorio
Pyrexiaa/urbanfloodbench-2026) declara `source_units: US` e passo de 300 s.
Ao contrario do Model 04 (SI), niveis e cotas estaticas sao convertidos uma vez
de pes para metros (x 0,3048) e areas de pes quadrados para metros quadrados.
As coordenadas (por exemplo x=3.671.105, y=557.426) foram apenas registradas,
nao usadas. A chuva fica na unidade nativa, somente para comparar a forma.

## Regras herdadas do Model 04

- Superficie: (nivel - `min_elevation`) x 0,3048. A mascara geometrica fixa aceita
  area positiva e cota finita, antes dos erros.
- Diferencas abaixo de -0,0001 m (apos a conversao) interrompem a auditoria:
  o grupo superficie fica bloqueado antes do escore, como no Model 04.
- 1D: estatisticas de (nivel - `invert_elevation`) sao registradas, mas a profundidade
  1D nao e aceita. Na inspecao, o no 1D 0 tem invert -15,9 ft, `depth` -0,41 ft e
  `surface_elevation` -16,31 ft (invert + depth): superficie abaixo do invert e
  bem abaixo de cotas 2D como 1,33 ft (vizinhanca nao conferida). Pode ser outra referencia vertical ou
  colunas trocadas. Nao mascarar nem truncar essas diferencas.
- Chuva nao uniforme ou nao finita interrompe a auditoria, como no Model 04.
- Formas de chuva repetidas dentro do Model 03 exigem auditoria de familias; o
  avaliador recusa ate que ela exista. Eventos secos (sem chuva) ficam em
  `dry_events`, sem contar como repeticao. Coincidencias com a base antiga sao
  reportadas.
- O avaliador confere que `external_baselines.py` tem o hash registrado no Model 04.
- `savez_compressed` grava data e hora nos NPZ; o vinculo compara os arrays e
  fixa os hashes desta execucao, mas outra execucao gera hashes diferentes.
- Avaliacao uma unica vez: 12 amostras de historico, emissoes a cada 120 minutos,
  horizontes 15/30/60, pesos iguais por evento, sem intervalos de confianca.

## Execucao

```
python -m urban_flood_stgnn.external_model03 audit --raw RAW --output CACHE
python -m urban_flood_stgnn.external_model03 bind --raw RAW --output CACHE
python -m urban_flood_stgnn.external_baselines_model03 --cache CACHE \
  --reference-data UFB_ALL --frozen FROZEN/frozen_selection.json --output RESULTS
```

`external_baselines.py` nao foi alterado, porque seu hash integra o registro do
Model 04; o novo avaliador reutiliza `score` e `rain_shape` sem modificacao.

## Auditoria completa e avaliacao em 02/12/2026

Executado uma vez no Colab (Python 3.13.18, NumPy 2.4.6; ambiente diferente do
lock 3.12) com o commit 0dbe60b. Os hashes de `data.py`, `trend_diagnostic.py`,
`metrics.py` e `external_baselines.py` coincidiram com o plano congelado e o
registro do Model 04 antes da execucao.

- `testzip` confirmou a coorte fixada: 87 eventos legiveis, o ZIP 61-70 indisponivel.
  O inventario cobriu 80 arquivos sob `Model_03_Part_*`.
- 721, 829 ou 937 instantes de 5 minutos; todos comecam em 02/10/2024 00:00.
- Superficie: zero conflitos abaixo de -0,0001 m (minimo -1,5e-9 m); 13 celulas
  excluidas pela mascara geometrica; nenhum valor faltante nas celulas aceitas.
- Chuva espacialmente uniforme em todos os eventos; nenhum evento seco; nenhuma
  forma de chuva repetida; nenhuma coincidencia com as chuvas da base antiga.
- 1D: 511.754 de 4.680.975 niveis abaixo do invert (minimo -0,0766 m). O grupo
  continua bloqueado pela regra anterior; nao ha agregado 1D-2D.
- O vinculo recalculou os hashes e reproduziu as 87 conversoes antes do escore.

Foram avaliadas 2.983 janelas de superficie, sem ajuste no destino. RMSE macro
por evento (cm), pesos iguais:

| Horizonte | Persistencia | Tendencia linear | Eventos com tendencia melhor |
| --- | ---: | ---: | ---: |
| 15 min | 1,583 | 1,298 | 79/87 |
| 30 min | 2,695 | 2,220 | 76/87 |
| 60 min | 4,453 | 3,856 | 71/87 |

Diferente do Model 04 (vantagem so em 15 minutos), aqui a tendencia teve RMSE
medio menor nos tres horizontes. Continua sendo transferencia espacial somente
2D em simulacoes, com familias geradoras desconhecidas: sem intervalos de
confianca, significancia ou validacao operacional. Os dois dominios ja foram
consultados e nao confirmam ajustes posteriores.

Resultados e caches: Google Drive `urban-flood-stgnn/results/model03_audit_20261202`
e `model03_surface_transfer_20261202` (com `run.log` e `run.sh`).
