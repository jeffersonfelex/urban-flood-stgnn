# Backlog

Cada item registra o contexto, as decisões tomadas e as pendências.

## B6. Profundidade 1D e famílias do Model 04

Em 26/11/2026 foram recebidas as duas partes do Model 04, com 85 eventos.
A auditoria completa encontrou 6.614.157 de 8.174.993 níveis 1D abaixo do invert
estático por mais de 0,0001 m. A avaliação de profundidade 1D está bloqueada;
não estimar a referência vertical pelos mínimos dos alvos externos. Esclarecer
datum, definição ou mapeamento antes de incluir esse grupo.

Somente a superfície foi aceita para a etapa de transferência espacial, com
8.801 células após exclusão geométrica fixa de 104 elementos de área zero.
O histórico e os horizontes permanecem congelados. A correspondência entre
famílias geradoras das redes não foi fornecida; não assumir independência de
tempestades com base em IDs ou ausência de hietogramas normalizados repetidos.
Até esclarecer isso, reportar diferenças pontuais, sem intervalos por famílias
ou alegação de confirmação independente. Model 03 continua para a etapa seguinte,
sem reajustar a solução após consultar o Model 04. Ver `docs/datasets.md`.

**Atualização 03/12/2026** ([investigação](drain_1d_audit.md)). Os estáticos 1D
são coerentes: o CSV é igual ao shapefile e `surface = invert + depth`. O invert
é o menor invert dos condutos. `Depth <= 0` ocorre só em bueiros e no exutório.
A ordem dos CSVs dinâmicos já incorpora `node_1d_mapping`; a permutação não
explica o problema. No Model_04 o nível em t=0 é uma condição inicial fixa,
igual entre eventos e mínima em cada nó: 284/293 nós começam abaixo do invert,
mediana −0,45 m, até −8,86 m. No Model_03 a diferença é de décimos de pé.
Hipótese, sem confirmação: a cota interna do HEC-RAS difere do `InvertElev` do
shapefile. O bloqueio continua até haver resposta dos autores ou acesso à
geometria HEC-RAS. Os metadados por evento (tempo de retorno, duração, padrão
ARR) não são publicados, e as famílias seguem desconhecidas.

## B7. Confirmacao independente depois da rodada curta (24/11/2026)

Registro original: New Orleans e Coogee da edicao DOI 10.25910/96sa-yk38 eram
candidatos ainda nao avaliados (HTTP 403 no repositorio). `ufb_all_v1` repete os
137 IDs de `ufb_all` e nao serve como confirmacao independente. Ver
[protocolo](independent_evaluation.md).

**Atualizacao.** Os dois dominios novos foram adquiridos depois como Model 04
(26/11/2026) e Model 03 (02/12/2026) e avaliados uma vez, so na superficie 2D,
com a solucao congelada. Familias geradoras e 1D seguem pendentes (B6).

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

**Definição operacional.** Manter `water_level - min_elevation` como alvo 2D para a
comparação com o Kaggle e manter o volume como auxiliar opcional. A
[auditoria dos 84 eventos de treino](datasets.md#auditoria-da-profundidade-2d-do-urbanfloodbench)
verificou a consistência com `volume / area` nas duas redes. Interpretar 10 cm
como excedência local e avaliar o limiar de alerta na validação.

**Limitação da documentação pública.** A documentação do Kaggle informa a unidade
em pés e admite profundidade ou elevação para `water_level` 2D. O
[material público do artigo](https://doi.org/10.1016/j.envsoft.2026.107154) e o
[repositório complementar](https://github.com/Pyrexiaa/urbanfloodbench-2026)
consultados não confirmam o datum de `min_elevation` na edição local nem a origem
do volume positivo no instante 0 de `Model_2/event_1`. A definição operacional
adota datum comum como hipótese, sustentada pela auditoria.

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
- O mesmo número de evento agrupa as duas redes por cautela. A
  [auditoria das chuvas](datasets.md#famílias-de-chuva-no-urbanfloodbench) não encontrou
  hietogramas repetidos ou proporcionais entre partições. A origem dos cenários
  agrupados pelo mesmo número continua desconhecida.
- O cálculo da base 1D consulta todos os eventos rotulados. Em `ufb_all`, recalcular
  com apenas os 84 eventos de treino produziu as mesmas bases nos 215 nós 1D.
  Limitar o cálculo ao treino em futuras conversões.
- O `forecast` não devolve velocidade nem volume.
- O carregamento do dataset completo ainda guarda todos os eventos em memória durante o treino.
- Piloto do ST-GNN no `ufb_all` concluído com duas épocas e semente 7. A adição de
  velocidade e volume com peso 0,1 cada aumentou o RMSE de profundidade em 1,76,
  2,65 e 6,13 mm nos horizontes de 15, 30 e 60 minutos. Os intervalos pareados
  de 95% por família ficaram acima de zero nos três horizontes. Os intervalos
  do CSI incluíram zero. Configurações e comparação em
  `results/runs/ufb_aux_pilot_20261117/`. Usar o modelo sem auxiliares como
  referência até replicar com múltiplas sementes.
  O piloto usa histórico de 60 minutos e emissões a cada 120 minutos
  (`stride: 24` no passo de 5 minutos). Os pesos auxiliares foram fixados em 0,1
  antes da execução. Como o teste já foi examinado, as próximas comparações
  nessa partição dão continuidade à exploração desses resultados.
