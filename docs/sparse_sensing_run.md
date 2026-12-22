# Rodar o experimento de sensores esparsos

Regras e critério de decisão: [sparse_sensing_protocol.md](sparse_sensing_protocol.md).
Todo o experimento roda **numa única máquina**, do começo ao fim. Comandos em
PowerShell, na raiz do repositório.

## 1. Preparar a máquina

Precisa de Git, [uv](https://docs.astral.sh/uv/) e cerca de 15 GB livres em disco.

```powershell
git clone https://github.com/jeffersonfelex/urban-flood-stgnn.git
```

```powershell
cd urban-flood-stgnn
```

```powershell
git switch codex/sparse-sensing
```

```powershell
uv sync --locked --extra dev --extra trees
```

```powershell
uv run pytest tests/test_sparse.py tests/test_hybrid.py -q
```

Mantenha a pasta do repositório e o `.venv` fora do OneDrive.

## 2. Obter os dados

Baixe a pasta `dataset/processed/ufb_all` do Google Drive
([dataset](https://drive.google.com/drive/folders/1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy)),
140 arquivos e cerca de 2,8 GB, para `data\processed\ufb_all`. O navegador serve;
`rclone` também (ver [drive_storage.md](drive_storage.md)). Cada etapa abaixo
confere os 140 arquivos contra `configs/storage/ufb_all.json` e recusa diferenças.

```powershell
$D = "data\processed\ufb_all"
```

```powershell
$R = "results\runs\sparse_main"
```

## 3. Medir o tempo nesta máquina

```powershell
uv run python -m urban_flood_stgnn.sparse time $D --output results\runs\sparse_timing_casa
```

Na máquina de medição (i7-14700, 6 threads), em 22/12/2026: uma época levou 314 s no
ST-GNN e 57 s no `gru`, com projeção de 57 h para o principal. O ST-GNN pesa 47 h.
Se a projeção aqui passar de **72 h**, não comece: o corte precisa virar emenda.

## 4. Cobertura de 10% (decide o resultado)

Desative a suspensão do Windows antes. Se o computador parar, repita o mesmo
comando: modelos concluídos são pulados.

```powershell
uv run python -m urban_flood_stgnn.sparse train $D --output $R --coverage 0.10
```

```powershell
uv run python -m urban_flood_stgnn.sparse xgboost $D --output $R --coverage 0.10
```

A avaliação abre os escores **uma vez**. Rode só depois dos dois comandos acima.

```powershell
uv run python -m urban_flood_stgnn.sparse evaluate $D --output $R --coverage 0.10
```

O resultado fica em `results\runs\sparse_main\coverage_10\evaluation\decision.json`.

## 5. Coberturas de 100% e 1%

Repita os três comandos da seção 4 com `--coverage 1.0` e depois `--coverage 0.01`.

## 6. Extra: sem a ligação entre drenagem e superfície

Cerca de 14 h a mais, só em 10% e só depois do principal.

```powershell
uv run python -m urban_flood_stgnn.sparse train $D --output $R --coverage 0.10 --models stgnn_no_coupling
```

```powershell
uv run python -m urban_flood_stgnn.sparse evaluate $D --output $R --coverage 0.10
```

## Cuidados

- **Não atualize o código no meio da execução.** `plan.json` guarda o hash do código
  e a etapa seguinte se recusa a rodar se ele mudar.
- **Copie `results\runs\sparse_main` para o Drive** ao fim de cada cobertura. A
  pasta `results/runs` não vai para o Git.
- Se a avaliação falhar no meio, não apague a pasta: guarde o erro, porque repetir
  exige registrar um desvio no protocolo.
