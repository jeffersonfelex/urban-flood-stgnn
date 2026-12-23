# Rodar o estudo de informação pareada

Regras: [matched_information_protocol.md](matched_information_protocol.md). Tudo roda **numa
única máquina**, em PowerShell, na raiz do repositório. Toda etapa pode ser interrompida: repita o
mesmo comando e ela continua do ponto em que parou.

Este roteiro vai até o piloto. Os comandos das redes só são escritos depois dele.

## 1. Dados

O `ufb_all` já está nesta máquina, fora do OneDrive, em
`C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742`.
Em 22/12/2026 os 140 arquivos conferiram com `configs/storage/ufb_all.json` (tamanho e SHA-256).
Em outra máquina, este comando baixa e confere (2,8 GB) e imprime a pasta:

```powershell
uv run --no-sync python -m urban_flood_stgnn.drive_storage --env-file .env pull processed/ufb_all --catalog configs/storage/ufb_all.json
```

Faltam só as coordenadas: quatro CSVs, cerca de 0,7 MB, lidos do Google Drive do projeto.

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
uv run --no-sync python -m urban_flood_stgnn.matched_run prepare C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742 --raw C:\Users\matur\urban-flood-work\static --output results\runs\matched_20261222
```

## 3. Piloto (dobra 0)

Ajusta os métodos sem rede neural nas dobras 1–3 e avalia na 0. Recusa rodar com código,
configuração ou protocolo sem commit, e enquanto o protocolo tiver emenda sem aprovação. Desative a suspensão do Windows antes. Estimativa de 8 a 14
horas, feita com dados sintéticos do mesmo tamanho; quase tudo é a escolha de hiperparâmetros do
XGBoost.

```powershell
uv run --no-sync python -m urban_flood_stgnn.matched_run pilot C:\Users\matur\urban-flood-work\datasets\42daaba7ec1d26d846e007ebadfe8afdd009d61bb86f749460b41e3ac0068742 --output results\runs\matched_20261222
```

A tabela fica em `results\runs\matched_20261222\pilot\report.md`. **Pare aqui:** o piloto só
escolhe a base, e a etapa seguinte depende da leitura dessa tabela.
