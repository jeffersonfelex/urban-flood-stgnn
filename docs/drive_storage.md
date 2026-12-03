# Google Drive: datasets e resultados

Pasta configurada: [dataset](https://drive.google.com/drive/folders/1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy).
A estrutura observada tem `raw` e `processed`, incluindo `processed/ufb_all`.
Os dados originais permanecem somente para leitura. Resultados novos sao enviados
para `results/NOME-ID_UNICO`, sem sobrescrever arquivos da pasta de dados.

Drive armazena arquivos; o treino roda no computador ou no no Camber/Colab.
O comando copia apenas o dataset selecionado para `UFB_STORAGE_ROOT`, verifica
SHA-256 de cada arquivo e devolve o caminho local verificado. Isso preserva os
contratos de dados do pipeline. Nao baixa `raw` nem todas as versoes do dataset.

## Configuracao privada

Instale [rclone](https://rclone.org/install/) no ambiente que executara o treino.
Nenhuma dependencia Python foi adicionada. Autorize o acesso executando:

```powershell
rclone config
```

Crie o remote `ufb_drive`, tipo `drive`, com OAuth no navegador. Como os arquivos
estao sendo enviados pelo usuario, o escopo `drive.file` nao permite ler esses
arquivos; o rclone documenta a escolha de escopos em
[Google Drive](https://rclone.org/drive/#scopes). Para somente baixar, um remote
com escopo somente leitura e suficiente; publicar exige escrita. Os comandos
do projeto aplicam o folder ID como raiz, mas isso nao restringe o escopo OAuth
da conta no provedor. Nunca exponha tokens na conversa nem os versione.

O login do conector nesta conversa nao autentica o rclone no computador/Camber.
Uma conta de servico pode ser configurada pelo proprio rclone se preferir; a
pasta precisa estar compartilhada com essa conta. Nao torne a pasta publica.

Copie `.env.example` para um `.env` privado ou configure variaveis no ambiente:

```dotenv
UFB_DRIVE_FOLDER_ID=1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy
UFB_RCLONE_REMOTE=ufb_drive
UFB_RCLONE_BIN=rclone
UFB_RCLONE_CONFIG=
UFB_STORAGE_ROOT=/workspace/urban-flood-work
UFB_STORAGE_RESERVE_GIB=5
```

Use um caminho Windows absoluto para o SSD externo se executar localmente.
O exemplo `/workspace` e do ambiente remoto, nao uma pasta a criar no seu C:.
O ambiente tem precedencia sobre o arquivo. O leitor suporta KEY=VALUE e aspas
simples/duplas, sem executar interpolacoes, comandos ou expansoes de variaveis.
Mantenha `.venv` e o arquivo de tokens do rclone fora de pastas sincronizadas.

## Conferir acesso e aguardar o upload

```powershell
python -m urban_flood_stgnn.drive_storage --env-file .env list
python -m urban_flood_stgnn.drive_storage --env-file .env list processed/ufb_all
```

Durante o upload, uma pasta visivel ainda pode estar incompleta. `pull` recusa
arquivos ausentes/tamanhos diferentes antes de copiar e confere hashes depois.
Arquivos duplicados de mesmo nome no Drive tambem sao recusados.

## Fixar e preparar uma versao

O catalogo versiona caminhos, tamanhos e SHA-256; nao contem os dados. Para uma
versao nova, gere o catalogo a partir da copia de origem completa e auditada,
antes de liberar espaco. Nao gere um catalogo parcial a partir de upload incompleto.

```powershell
python -m urban_flood_stgnn.drive_storage catalog data/processed/ufb_all --output catalogo_novo.json
python -m urban_flood_stgnn.drive_storage --env-file .env pull processed/ufb_all --catalog configs/storage/ufb_all.json
```

O catalogo `configs/storage/ufb_all.json` fixa a versao ja auditada no projeto,
derivada dos 140 checksums do handoff Camber de 17/11/2026. Outra conversao exige
outro catalogo. Nao adivinhar hashes nem substituir silenciosamente a versao.

A pasta de trabalho precisa de espaco para o dataset inteiro MAIS a reserva
(padrao 5 GiB). Isso e uma verificacao previa, nao uma reserva exclusiva do disco:
outros processos ainda podem consumir espaco durante transferencia/treino.
Downloads incompletos ficam com sufixo `.partial`; nunca sao retornados como
dataset valido. Repetir o comando reaproveita arquivos identicos; divergencias
sao recusadas. Nao ha limpeza ou remocao automatica de dados locais/remotos.
Depois de uma falha, a verificacao de espaco continua conservadora e exige o
tamanho completo do dataset alem da reserva, mesmo havendo arquivos parciais.

O caminho retornado e um snapshot identificado pelo hash do catalogo, pronto para
os comandos existentes. Nunca editar seus arquivos; uma mudanca invalida o hash.
Uma versao ja em cache e verificada novamente e pode ser usada sem rede.
O hash confirma a versao, nao a ausencia de vazamento ou a validade cientifica.

## Executar no no de computacao e arquivar resultados

```powershell
python scripts/camber_job.py --config configs/camber_cpu.json --drive-dataset processed/ufb_all --drive-catalog configs/storage/ufb_all.json --env-file .env --output /workspace/results/ufb_drive_001 --publish-drive
```

Esse comando inicia o executor completo existente (treino, calibracao em
validacao e avaliacao no teste configurado). Nao usar para a rodada de
desenvolvimento que deve abrir apenas treino/validacao. Essa rodada pode usar
o caminho retornado por `pull` com seu executor especifico. A integracao nao
altera particoes, sementes, normalizador, limiares ou restricoes de causalidade.

Para arquivar uma pasta de resultados existente, inclusive uma rodada parcial:

```powershell
python -m urban_flood_stgnn.drive_storage --env-file .env publish results/runs/NOME
```

A publicacao exige `provenance.json` ou `plan.json`, recusa links e pastas de
credenciais, copia para um destino novo e executa `rclone check`. Somente entao
grava `_TRANSFER_COMPLETE.json` com os SHA-256 da origem. Esse marcador confirma
transferencia, nao sucesso de treino. Arquivos em uso que mudem durante a copia
impedem o marcador. Falhas podem deixar uma pasta remota parcial sem marcador.
O comando nunca apaga a origem nem retoma treinos automaticamente.

Antes de remover qualquer copia local, confirmar a transferencia e a politica
de retencao. Os originais raw sao somente leitura segundo as regras do projeto.
