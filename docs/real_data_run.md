# Refazer o estudo com dados medidos

Regras: [real_data_protocol.md](real_data_protocol.md) e [alert_protocol.md](alert_protocol.md). Resultados:
[real_data_status.md](real_data_status.md). Comandos em PowerShell, na raiz do repositório.

**Os testes já foram abertos.** Cada cidade tem uma marca em `docs/real_data_test_*.txt`, os anos antigos têm a
`docs/alert_confirmation_opened.txt`, e o programa se recusa a abrir de novo. Quem quiser repetir a conta deve fazer isso numa
cópia do repositório, sem as marcas: o resultado é uma reprodução, não um teste novo.

## 0. Ambiente

O de [cuda_environment.md](cuda_environment.md), com XGBoost 3.2.0. As variáveis valem para todos os blocos:

```powershell
$P = "$HOME\.venvs\urban-flood-cuda\Scripts\python.exe"; $W = "$HOME\urban-flood-work"
```

```powershell
$D = "$W\datasets\medidos_15min"; $R = "$W\runs\measured_20261226"
```

```powershell
$env:CUDA_LAUNCH_BLOCKING = "1"
```

A última linha evita que a placa de vídeo trave em contas longas. Rode um processo por vez na placa.

## 1. Dados

Fontes, licenças e a cópia no Google Drive estão em [datasets.md](datasets.md). O que cada cidade precisa ter na sua pasta de
`$W\datasets` (`x` é onde os ZIPs da fonte foram abertos):

| Pasta | Conteúdo |
|---|---|
| `blue_heart` | `index_telemetry_data.csv` e, em `x`, os ZIPs de rede, esgoto e chuva |
| `uwo` | `extrato\uwo_nivel_chuva_*.npz`, feito pelo notebook do Drive, e o modelo SWMM em `x` |
| `bellinge` | coordenadas em `2 - Sensor data - urban drainage system` e, em `x`, os dados tratados e a chuva |
| `lombardia` | `estacoes.csv` e as pastas `nivel` e `chuva` |

Converter para o passo comum de 15 minutos. Cada comando grava o `.npz` e um `.json` com o SHA-256, e não sobrescreve:

```powershell
& $P scripts\convert_measured_levels.py blue_heart "$W\datasets\blue_heart" "$D\blue_heart.npz"
```

```powershell
& $P scripts\convert_measured_levels.py uwo "$W\datasets\uwo" "$D\uwo.npz"
```

```powershell
& $P scripts\convert_measured_levels.py bellinge "$W\datasets\bellinge" "$D\bellinge.npz"
```

```powershell
& $P scripts\convert_measured_levels.py lombardia "$W\datasets\lombardia" "$D\lombardia.npz"
```

Os anos antigos, usados só na confirmação do alerta:

```powershell
& $P scripts\convert_measured_levels.py bellinge "$W\datasets\bellinge" "$D\bellinge_old.npz" 2010-08-01 2015-05-11
```

```powershell
& $P scripts\convert_measured_levels.py lombardia "$W\datasets\lombardia" "$D\lombardia_old.npz" 2014-07-01 2019-01-01
```

## 2. Escolher, congelar e testar

`choose` compara os modelos só no período de treino. `freeze` junta as escolhas em `docs/real_data_choice.json`, que **precisa de
commit** antes do teste. `test` abre cada cidade uma vez, com o mesmo código, dados e placa da escolha.

```powershell
& $P -m urban_flood_stgnn.measured choose $D $R
```

```powershell
& $P -m urban_flood_stgnn.measured freeze $D $R
```

```powershell
& $P -m urban_flood_stgnn.measured test $D $R
```

## 3. Ler os resultados

Nenhuma previsão é refeita aqui, e os três podem ser repetidos sem limite:

```powershell
& $P -m urban_flood_stgnn.measured report $D $R
```

```powershell
& $P -m urban_flood_stgnn.measured_extra $D $R
```

```powershell
& $P -m urban_flood_stgnn.measured_alert explore $D $R
```

Eles gravam `report.json` (comparações principais), `extra.json` (medidas complementares) e `alert.json` (aviso de nível alto).
Não limite os núcleos (`OMP_NUM_THREADS`) no `measured_extra`: o XGBoost sorteia por núcleo, e a tabela do que ele usou muda até
0,04. As outras medidas não mudam.

## 4. Confirmar o alerta nos anos antigos

Treina de novo, com as variantes congeladas, e abre os anos antigos uma vez:

```powershell
& $P -m urban_flood_stgnn.measured_alert confirm $D "$W\runs\alert_20261228"
```

## 5. Tabelas e figuras do artigo

Refaz tudo a partir de `paper/results`, sem dados nem treino, em cerca de um minuto:

```powershell
& $P scripts\paper_results.py
```

Com as pastas de execução, atualiza antes os arquivos de `paper/results`:

```powershell
& $P scripts\paper_results.py --collect "$W\runs\matched_20261223_gpu" $R "$W\runs\alert_20261228" $D
```
