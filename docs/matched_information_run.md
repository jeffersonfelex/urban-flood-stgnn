# Rodar o estudo de informação pareada

Regras: [matched_information_protocol.md](matched_information_protocol.md). Tudo roda **numa
única máquina**, em PowerShell, na raiz do repositório. Toda etapa pode ser interrompida: repita o
mesmo comando e ela continua do ponto em que parou.

O estudo já foi executado entre 23 e 27/12/2026. As etapas 0 a 4 estão na ordem em que rodaram; a pasta pronta está em
`C:\Users\matur\urban-flood-work\runs\matched_20261223_gpu`. Para refazer só as tabelas e figuras do artigo, vá direto à
etapa 5.

## 0. Ambiente com GPU

O XGBoost roda na placa de vídeo com a versão 3.2.0 (Emenda 2 do protocolo), num ambiente separado
do travado, que não muda. Para recriá-lo:

```powershell
uv venv "$HOME\.venvs\urban-flood-xgbgpu" --python 3.12
```

```powershell
(Get-Content requirements.txt) -replace '^xgboost==3\.4\.1','xgboost==3.2.0' | Out-File "$env:TEMP\req_gpu.txt" -Encoding ascii
```

```powershell
uv pip install --python "$HOME\.venvs\urban-flood-xgbgpu\Scripts\python.exe" --index-strategy unsafe-best-match -r "$env:TEMP\req_gpu.txt"
```

```powershell
uv pip install --python "$HOME\.venvs\urban-flood-xgbgpu\Scripts\python.exe" --no-deps -e .
```

## 1. Dados

O `ufb_all` já está nesta máquina, fora do OneDrive, em
`C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742`.
Em 22/12/2026 os 140 arquivos conferiram com `configs/storage/ufb_all.json` (tamanho e SHA-256).
Em outra máquina, este comando baixa e confere (2,8 GB) e imprime a pasta:

```powershell
uv run --no-sync python -m urban_flood_stgnn.drive_storage --env-file .env pull processed/ufb_all --catalog configs/storage/ufb_all.json
```

As coordenadas (quatro CSVs, cerca de 0,7 MB, do Google Drive do projeto) já estão em
`C:\Users\matur\urban-flood-work\static`. Para baixar de novo:

```powershell
rclone copy ufb_drive:raw/Dataset_Rerelease/Models/Model_1/train C:\Users\matur\urban-flood-work\static\Model_1\train --drive-root-folder-id 1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy --max-depth 1 --include "/*d_nodes_static.csv"
```

```powershell
rclone copy ufb_drive:raw/Dataset_Rerelease/Models/Model_2/train C:\Users\matur\urban-flood-work\static\Model_2\train --drive-root-folder-id 1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy --max-depth 1 --include "/*d_nodes_static.csv"
```

## 2. Preparar as entradas

Grava coordenadas, sensores, chuvas e religações, com hash, em `inputs`. Não calcula escore. Para
se faltar coordenada, se os sensores diferirem dos registrados ou se a religação do Model_2 mover
menos de 80% das ligações.

```powershell
& "$HOME\.venvs\urban-flood-xgbgpu\Scripts\python.exe" -m urban_flood_stgnn.matched_run prepare C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742 --raw C:\Users\matur\urban-flood-work\static --output results\runs\matched_20261223_gpu
```

## 3. Piloto (dobra 0)

Ajusta os métodos sem rede neural nas dobras 1–3 e avalia na 0. Recusa rodar com código,
configuração ou protocolo sem commit, e enquanto o protocolo tiver emenda sem aprovação. Desative a
suspensão do Windows antes. Quase todo o tempo
é a escolha de hiperparâmetros do XGBoost.

```powershell
& "$HOME\.venvs\urban-flood-xgbgpu\Scripts\python.exe" -m urban_flood_stgnn.matched_run pilot C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742 --output results\runs\matched_20261223_gpu
```

A tabela fica em `results\runs\matched_20261223_gpu\pilot\report.md`. O piloto só escolhe a base das redes.

## 4. Redes e avaliação (dobras 1 a 3)

Daqui em diante é preciso PyTorch com CUDA além do XGBoost 3.2.0. As duas coisas estão no ambiente `urban-flood-cuda`
([cuda_environment.md](cuda_environment.md)), e tudo tem de rodar nele. As duas variáveis valem para os blocos seguintes:

```powershell
$P = "$HOME\.venvs\urban-flood-cuda\Scripts\python.exe"; $R = "results\runs\matched_20261223_gpu"
```

```powershell
$D = "C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742"
```

Medir o tempo de uma época e congelar as decisões do piloto:

```powershell
& $P -m urban_flood_stgnn.matched_run time $D --output $R
```

```powershell
& $P -m urban_flood_stgnn.matched_run freeze $D --output $R
```

O segundo comando escreve `configs/matched/frozen.json`, que **precisa de commit** antes do próximo passo. O arquivo já existe no
repositório, e o programa se recusa a trocá-lo. Ele guarda o hash das entradas e do código: com outro código, as etapas
abaixo param.

```powershell
& $P -m urban_flood_stgnn.matched_run contrasts $D --output $R
```

```powershell
& $P -m urban_flood_stgnn.matched_run map $D --output $R
```

```powershell
& $P -m urban_flood_stgnn.matched_run train $D --output $R
```

```powershell
& $P -m urban_flood_stgnn.matched_run evaluate $D --output $R
```

```powershell
& $P -m urban_flood_stgnn.matched_near $D --output $R
```

| Etapa | O que faz | Resultado |
|---|---|---|
| `contrasts` | valor da chuva, dos sensores e da rede, sem rede neural | `contrasts.json` |
| `map` | todas as condições, só descritivo | `map_description.json` |
| `train` | as 27 redes, cerca de 200 s por época nesta placa | `networks\` |
| `evaluate` | compara as redes entre si e com o melhor método simples | `decision.json` |
| `matched_near` | controle da Emenda 4, com vizinhos próximos no lugar dos canos | `near\near.json` |

## 5. Tabelas e figuras do artigo

Os números que o artigo usa estão em `paper/results`, em arquivos pequenos. Este comando refaz tabelas e figuras em cerca de um
minuto, sem dados nem treino:

```powershell
& $P scripts\paper_results.py
```

Para atualizar esses arquivos a partir das pastas de execução, ver [real_data_run.md](real_data_run.md).
