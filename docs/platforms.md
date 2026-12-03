# Codecov, Camber e CARTO

O armazenamento privado de datasets e resultados no Google Drive esta descrito
em [Drive](drive_storage.md), com configuracao `.env`, catalogo SHA-256 e
preparacao de dados no disco do ambiente de computacao.

## Codecov

O CI gera `coverage.xml` em Linux e Windows e publica o relatório de Linux pelo
job `coverage`. A autenticação OIDC usa a identidade temporária do GitHub Actions.
Na conta Codecov, autorizar o repositório privado `jeffersonfelex/urban-flood-stgnn`.
A página do repositório fica em
[Codecov](https://app.codecov.io/gh/jeffersonfelex/urban-flood-stgnn).

O relatório inclui linhas e branches de `urban_flood_stgnn`. Os comentários
mostram a variação da cobertura. A configuração `codecov.yml` deixa os status de
percentual desativados. O job de upload precisa concluir com sucesso no CI.
Em PRs externos, os relatórios ficam nos artefatos do GitHub.
[Autenticação oficial](https://github.com/codecov/codecov-action#using-oidc)

Para medir localmente, com o extra `dev` instalado, executar

```bash
uv run coverage run -m pytest -q
uv run coverage report
uv run coverage xml
```

## Camber

O login no site e a conexão MCP são autorizações distintas. O arquivo
`.mcp.json` configura o servidor HTTP oficial para Claude Code com o identificador
público de cliente e a porta de callback documentados pelo Camber. Abrir `/mcp`
no Claude Code e autenticar `camber-mcp` com a conta Education. Para outro cliente,
usar o identificador OAuth registrado para esse cliente conforme a documentação
do provedor. O endpoint é `https://camber-mcp.cambercloud.com/mcp`.
[MCP oficial](https://docs.cambercloud.com/docs/camber-mcp/)

Os comandos abaixo executam dentro de um nó de computação do Camber. O nó precisa
ter o checkout desta versão, uv 0.11.18 e acesso ao dataset canônico.
Selecionar CPU e pelo menos 16 GB de RAM para o primeiro piloto, medindo o consumo
antes da rodada maior. Os pilotos locais usaram cerca de 8,12 GiB de memória.
O ambiente travado do projeto usa PyTorch CPU.

Instalar as dependências fora do checkout

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.cache/urban-flood-stgnn/venv"
uv sync --locked --extra trees
```

Começar por uma verificação de software em uma pasta de execução nova

```bash
uv run --no-sync python -m urban_flood_stgnn synthetic --output /workspace/check/data
uv run --no-sync python scripts/camber_job.py --config configs/smoke.json --data /workspace/check/data --output /workspace/check/run
```

Para o conjunto público simulado, colocar os arquivos canônicos em uma pasta
privada do nó e usar

```bash
uv run --no-sync python scripts/camber_job.py --config configs/camber_cpu.json --data /workspace/ufb_all --output /workspace/results/ufb_cpu_001
```

`camber_job.py` substitui somente os caminhos de entrada e saída e utiliza o
executor normal do projeto, com proveniência, calibração em validação e relatório
de teste. Uma pasta de resultados existente é recusada. A configuração CPU usa
persistência e ST-GNN, três sementes e até 20 épocas.

Para transportar arquivos pela CLI autenticada, usar `camber stash cp`, indicando
a Stash privada da conta. Os arquivos canônicos podem ser enviados separadamente
do código. Registrar a revisão Git usada pelo nó e guardar a pasta inteira de
resultados, incluindo `provenance.json`, checkpoints e previsões.
Conferir a franquia disponível antes de iniciar os jobs.
[CLI e Stash](https://docs.cambercloud.com/docs/camber-cli/stash/)

## CARTO

O acesso estudantil pode ser concluído depois. O exportador local já produz um
GeoJSON WGS84 aceito pelo Data Explorer do CARTO.
Instalar `uv sync --locked --extra geo` para obter o pyproj.

O exemplo seleciona um evento salvo pelo treino, o primeiro instante de emissão
e o horizonte de 60 minutos. Consultar `predictions.json` no diretório do modelo
para escolher o arquivo e a rede correspondentes.

```bash
uv run --extra geo python scripts/export_carto.py --predictions results/runs/ufb_aux_pilot_20261117_base/stgnn_seed7/predictions_0000.npz --positions data/raw/Dataset_Rerelease/Models/Model_1/train/2d_nodes_static.csv --source-crs data/raw/Dataset_Rerelease/Models/Model_1/shapefiles/Nodes_2D.prj --horizon-minutes 60 --step-minutes 5 --record 0 --output results/runs/carto/model_1_60min.geojson
```

O arquivo tem pontos nas posições dos nós. A projeção vem explicitamente do
`.prj` ou de um identificador EPSG. O pyproj transforma x/y em longitude/latitude.
As propriedades incluem profundidade prevista, alvo observado, erro em metros,
probabilidade de inundação, rede, evento, índice de emissão e horizonte.
Alvos ausentes continuam nulos, com `target_observed: false`.
`synthetic_fixture` identifica dados da fixture de verificação do software.
As profundidades mantêm a referência vertical do dataset canônico.
O passo temporal é conferido com os horizontes e passos salvos na proveniência
do experimento. A referência vertical da rede acompanha o GeoJSON.

Depois do login em [CARTO Students](https://app.carto.com/students), abrir Data
Explorer → Import data e selecionar o GeoJSON. No Builder, usar `depth_pred_m`
como cor da camada e `error_m` para examinar os erros. O mapa representa valores
nos nós. A avaliação de área alagada exige a geometria das células e um protocolo
próprio. O compartilhamento do mapa deve respeitar a licença dos dados de origem.
[Importação oficial](https://docs.carto.com/carto-user-manual/data-explorer/importing-data)
