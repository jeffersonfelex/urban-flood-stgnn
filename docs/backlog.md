# Backlog

## B6. Confirmacao independente depois da rodada curta (24/11/2026)

New Orleans e Coogee da edicao DOI 10.25910/96sa-yk38 sao candidatos ainda nao
avaliados. A pagina do repositorio retornou HTTP 403; falta adquirir README e
arquivos, auditar datum/unidades/familias e converter sem usar alvos do destino
para normalizacao ou ajuste. `ufb_all_v1` repete os 137 IDs de `ufb_all` e nao
serve como confirmacao independente. Ver [protocolo](independent_evaluation.md).

Itens adiados de propósito. Cada um registra por que importa e o que falta decidir; nada aqui
foi resolvido.

## B1. Definição da profundidade 2D no UrbanFloodBench

**Situação.** `scripts/build_urbanfloodbench.py` mede a profundidade 2D como
`water_level - min_elevation` (profundidade **máxima** na célula). Nos 137 eventos de
`data/processed/ufb_all`:

| | Model_1 | Model_2 |
|---|---|---|
| Células acima de 0,10 m | 17% | **67%** |
| Eventos que começam com mais de 50% das células molhadas | 11 de 68 | **40 de 69** |
| Mesma taxa com profundidade média = `water_volume / area` | 3% | 17% |
| Pico mediano: acima de `min_elevation` contra volume ÷ área | 1,86 m contra 1,74 m | 2,72 m contra 1,01 m |

**Por que importa.** No Model_2 inundar vira a classe majoritária e a maioria dos eventos já
começa molhada. Isso enfraquece o peso da perda de inundação, o limiar de alerta e a
antecedência de alerta, que assumem inundação rara.

**Decidir.**
- Usar a profundidade média (`volume / area`), que muda a variável prevista em relação ao
  nível da água do Kaggle; ou manter `min_elevation` e escolher um limiar 2D maior.
- Investigar se os eventos que começam molhados são condição inicial das simulações ou efeito
  do datum. A página de dados do Kaggle não diz.

**Custo.** Refazer a ETL leva cerca de 25 minutos.

## B4. Chuva efetiva nas simulações do TU Delft (Loenen e Tuindorp)

**Situação.** O `.inp` declara o pluviômetro `R1` com formato `INTENSITY` (mm/h) e intervalo de
**1 hora**, mas o `.dat` tem registros a cada **5 minutos**. A precipitação que o SWMM de fato
usou, lida em `model.rpt` ("Total Precipitation"), não bate com o `.dat`:

| Evento (Loenen) | Relatório do SWMM | Soma do `.dat` ×5/60 | Soma do `.dat` amostrada a cada 60 min |
|---|---|---|---|
| `real_0` | 40,9 mm | 23,5 mm | 34,0 mm |
| `real_20` | 19,75 mm | 2,1 mm | 19,0 mm |
| `real_60` | 49,0 mm | 4,1 mm | 49,0 mm |

Escoamento ÷ chuva (pelo `.dat` a 5 min) deu 1,5, 8,1 e 10,8, impossível acima de 1. Logo o
`.dat` bruto não é uma entrada consistente e eu não consegui reconstruir a chuva efetiva.

**Decidir.** Usar a chuva declarada do `.dat` (inconsistente com as vazões), derivar uma chuva
equivalente de `lateral_inflow ÷ área da sub-bacia` (consistente, mas é escoamento, não chuva), ou
consultar os autores. Não converter o TU Delft antes disso.

## B5. Outros fatos do TU Delft e do Houston

- Tuindorp só tem `model.out` (binário do SWMM), sem CSVs; ler exige `swmm-toolkit` ou um parser.
- Loenen e Tuindorp não compartilham tempestades (2023 contra 2014): famílias separadas por rede.
- Divisões oficiais do Loenen: 100 de treino (80 reais, 20 sintéticos), 30 de validação e 30 de
  teste com vazão de tempo seco (DWF). Passo de 1 minuto; o contrato exige 5 minutos para
  juntar com o UrbanFloodBench.
- Houston (`train.npz`, `val.npz`, `test.npz`): passo de 1 hora e sub-regiões da mesma tempestade;
  o formato das 8 variáveis está no notebook `data_exploration.ipynb` do repositório dos autores
  e ainda não foi lido.

## B2. Gráficos e notebooks

Os notebooks e o `notebooks/figures.py` funcionam e foram vistos com dados reais, mas a revisão
visual dos gráficos para o artigo foi adiada. Falta decidir os gráficos finais depois de B1,
porque mudam a taxa de inundação e a extensão alagada.

## B3. Pendências já conhecidas

- A licença do conjunto completo do UrbanFloodBench não foi verificada (a amostra do Kaggle é
  CC BY-NC-ND 4.0).
- O mesmo número de evento vale como a mesma família nas duas redes; isso não foi verificado.
- O mínimo da base 1D usa todos os eventos rotulados, não só o treino.
- O `forecast` não devolve velocidade nem volume.
- O carregamento do dataset completo ainda guarda todos os eventos em memória durante o treino.
- Treinar nos dados reais e comparar com e sem `aux_weights` com `compare`.
