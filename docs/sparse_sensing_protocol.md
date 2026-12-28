# Protocolo proposto: previsão onde não há sensor

> **Não executar.** Desenho substituído em 22/12/2026, antes de qualquer treino, por
> [matched_information_protocol.md](matched_information_protocol.md). Mantido como registro.

Rascunho de 22/12/2026. **Nenhum treino foi iniciado e nenhum escore foi calculado.**
Precisa ser aprovado e commitado antes do primeiro treino. Mudança posterior vira
emenda, com data e motivo, escrita antes de ver os novos erros. Não altera a
solução congelada (`linear_trend`) nem os resultados já registrados.

Aprovação (22/12/2026, antes de qualquer treino do estudo): o usuário aprovou o
rascunho e pediu um teste de tempo. A cronometragem treina uma época por modelo na
dobra 0 só para medir segundos; não calcula escore e os pesos são descartados.

Detalhes de implementação (mesma data, `src/urban_flood_stgnn/sparse.py`): um
horizonte só conta como aprovado se passar contra os cinco comparadores ao mesmo
tempo; a climatologia entra no ST-GNN e no `gru` como coluna estática extra.

Emenda 1 (22/12/2026, antes de qualquer treino do estudo, após a revisão de
integridade):

- O *teacher forcing* do treino vale só nos nós com sensor. Antes, o código
  entregava ao ST-GNN e ao `gru` o valor verdadeiro dos nós ocultos.
- O `gru` **não recebe medição de sensor** nos nós ocultos: ele mede o que se
  ganha ao passar mensagens. Os comparadores sem grafo que usam as medições são a
  interpolação e o XGBoost.
- A condição de superfície vale **em cada horizonte aprovado**, não na média dos
  três.
- O alvo do XGBoost é a profundidade menos a climatologia. Com 100% de cobertura
  ele treina em todos os nós.
- A climatologia dos eventos de treino inclui o próprio evento (XGBoost e redes).
  A dobra avaliada fica de fora.
- Extras treinados depois são avaliados numa pasta separada (`evaluation_extra`),
  sem mudar a decisão principal.

Cronometragem (22/12/2026, i7-14700, 6 threads, 624 janelas por época): 314 s no
ST-GNN, 57 s no `gru`, 289 s sem acoplamento. Projeção sequencial: 57 h para o
principal (ST-GNN 47 h, `gru` 8,6 h, XGBoost 1,2 h) e 14,5 h para o extra 1, sem
contar a avaliação. Abaixo do teto de 72 h.

Ambiente (22/12/2026, antes de qualquer treino do estudo): por decisão do usuário,
o experimento roda na máquina de casa dele, em CPU com o lock do projeto, inteiro
numa única máquina. O hardware e o tempo real vão no relatório. Roteiro:
[sparse_sensing_run.md](sparse_sensing_run.md).

## Pergunta

Quando só parte da rede tem sensor, o grafo de drenagem e superfície reduz o erro
de profundidade nos pontos sem sensor, em comparação com métodos sem grafo que
recebem as mesmas medições?

**H1:** com 10% dos nós monitorados, o ST-GNN supera todos os comparadores da
seção "Comparadores" nos nós sem sensor.

## Relação com trabalhos anteriores

| Trabalho | O que já faz | Quanto foi lido |
|---|---|---|
| He et al. 2025, J. Hydrology 663, 134306 | prevê nível futuro em drenagem com 10% dos nós monitorados; compara com MLP e STGCN | só a prévia |
| He et al. 2025, J. Hydrology 10.1016/j.jhydrol.2025.132681 | reconstrói o nível atual em drenagem com poucos sensores | só a prévia |
| IGNNK (Wu et al., arXiv 2006.07527) | krigagem indutiva com grafo, sem previsão e sem alagamento | artigo inteiro |
| C-STRIDE (arXiv 2609.39005) | campo de profundidade em bacia fluvial a partir de 6 estações | trechos principais |

A combinação grafo + poucos sensores + previsão **não é nova**. A contribuição
pretendida é a avaliação: drenagem e superfície acopladas, comparadores fortes sem
grafo e contagem honesta do que o grafo acrescenta. Antes de qualquer alegação de
novidade, ler o texto completo dos dois artigos de He.

## Cenário e hipóteses declaradas

- O modelo é um substituto de simulador: no **treino**, a profundidade de todos os
  nós é conhecida, porque vem da simulação. Na **previsão**, só os nós com sensor
  têm histórico. Um sistema treinado apenas com medições reais não teria isso.
- A chuva observada até a emissão é conhecida em todos os nós. Nenhuma chuva
  futura é usada.
- Dados simulados. Nada aqui é validação de campo.

## Dados e partições

- Só o treino de `ufb_all`: 84 eventos, 47 famílias, nas dobras já gravadas em
  `configs/hybrid/folds.json`. Cada dobra é avaliada por modelos treinados nas
  outras três, então os 84 eventos recebem previsão fora da amostra.
- **Validação e teste não são abertos.** Model_03 e Model_04 não são usados.
- O estudo é **exploratório**: o treino já foi usado no desenvolvimento e a
  configuração de partida foi escolhida na validação.
- A regra de família (mesmo número de evento nas duas redes) continua não
  verificada.
- Tamanho dos grafos: Model_1 tem 3.733 nós (17 de drenagem); Model_2 tem 4.497
  (198 de drenagem).

## Sensores

- Coberturas: **100%, 10% e 1%** dos nós de cada rede, sorteados por tipo de nó,
  com pelo menos um sensor por tipo.
- Sorteios com as sementes 7, 19 e 43, a mesma semente do modelo. O conjunto é
  fixo para todos os eventos, janelas, métodos e dobras daquela semente. O de 1%
  está contido no de 10%.
- Com 10%, são cerca de 374 e 450 sensores; com 1%, cerca de 38 e 45. Na drenagem
  do Model_1, são só 2 e 1 sensores.
- O mascaramento acontece **na origem**: um código único entrega a cada método o
  histórico com os nós ocultos apagados. Os alvos ficam em objeto separado. Não
  usar `sensor_dropout` nem `hybrid.base_features` sobre o evento original.

## Referência comum a todos os métodos

A **climatologia do nó** é a profundidade média daquele nó nos eventos de treino da
dobra. Todos os métodos a recebem. Nos nós ocultos, ela substitui o histórico, com
o indicador de "não observado" ligado. A interpolação age sobre a anomalia
(profundidade menos climatologia).

## Comparadores

| Nome | O que usa nos nós sem sensor |
|---|---|
| `climatology` | só a climatologia (piso, sem sensores) |
| `idw_persistence` | anomalia dos sensores interpolada, mantida constante |
| `idw_trend` | a mesma interpolação, extrapolada pela reta do histórico de 60 min |
| `xgboost_sensors` | os 4 sensores mais próximos (última anomalia, inclinação, distância), chuva, atributos estáticos, tipo do nó, climatologia e horizonte |
| `gru` | o ST-GNN sem mensagens entre nós |

- Distância: menor caminho no grafo, ignorando a direção, somando o comprimento das
  ligações. As ligações entre drenagem e superfície não têm comprimento e contam
  como 0 m; a distância mínima é 1 m. A interpolação usa os 8 sensores mais
  próximos, com peso 1/distância.
- Nos nós com sensor, as duas interpolações usam a própria medição.
- `xgboost_sensors`: grade de 8 combinações (profundidade 4/6, taxa 0,05/0,1,
  300/600 árvores, subamostragem 0,8), escolhida por validação interna nas três
  dobras de treino. Treina com 10% dos nós ocultos de cada janela.
- O XGBoost tem busca de hiperparâmetros e o ST-GNN não. Declarar no artigo.

## Modelo com grafo

Medido em 22/12, só pela estrutura do grafo, sem ler profundidades. Fração dos nós
ocultos que alcançam algum sensor:

| Cobertura | Saltos | Direção atual | Dois sentidos |
|---|---|---|---|
| 10% | 1 | 20–22% | 36–38% |
| 10% | 3 | 52–57% | 94–95% |
| 1% | 3 | 8% | 23–28% |

A configuração do estudo anterior (1 camada) não serve aqui: a maioria dos nós
ocultos não receberia informação de sensor no histórico. Fica fixado, **sem busca**:

- 3 camadas de mensagens, como previsto em `docs/protocol.md`;
- ligações de superfície nos dois sentidos, com a declividade de sinal trocado no
  sentido inverso;
- o restante igual ao estudo anterior: dimensão 16, lote 2, taxa 0,001, histórico
  de 60 min, horizontes de 15, 30 e 60 min, `stride` 24, 12 épocas sem perda de
  vazão mais 3 só de regressão, sem parada antecipada;
- entrada nos nós ocultos: climatologia e indicador de ausência, no treino e na
  previsão; perda calculada em todos os nós.

Com 1% de sensores o alcance continua baixo. Essa cobertura é um teste de limite.

## Métricas e regra de decisão

- Avaliadas **nos nós sem sensor** (em 100%, em todos os nós). RMSE, MAE, viés e
  CSI no limiar do nó, por evento, horizonte e tipo de nó. Média das sementes dentro
  do evento, depois média macro por evento.
- Intervalos: diferença pareada por evento, bootstrap por família
  (`metrics.cluster_bootstrap`, semente 7, 1.000 repetições).

**O grafo ajuda** somente se, com 10% de cobertura, no grupo "todos", valerem:

1. RMSE do ST-GNN pelo menos **5% menor que o de cada um** dos cinco comparadores,
   em pelo menos dois dos três horizontes;
2. nesses horizontes, o limite superior do intervalo de 95% da diferença pareada
   contra cada comparador abaixo de zero;
3. nesses mesmos horizontes, RMSE de superfície também menor que o de cada
   comparador.

Se não, o resultado é negativo, é registrado como está e não se abre nova busca.
Coberturas de 100% e 1%, drenagem, CSI e os extras são **descritivos** e não mudam
a decisão. São muitas comparações; o artigo não fala em significância.

## Extras, em ordem, só depois do principal

1. **Sem acoplamento:** ST-GNN com `no_coupling`, em 10%.
2. **IGNNK adaptado para prever o futuro**, em 10%.
3. **Posição dos sensores:** sorteio contra uma regra baseada só na estrutura da
   rede, em 10%. A regra é fixada em emenda antes de rodar.

## Orçamento e corte

- Principal: 36 treinos do ST-GNN (3 coberturas × 4 dobras × 3 sementes) e 36 do
  `gru`. Extra 1: mais 12.
- Antes de iniciar, medir RAM e disco livres e cronometrar uma época do ST-GNN de 3
  camadas. A referência anterior, com 1 camada, foi de 117 s por época.
- Teto de **72 h** de parede para o principal. Se a projeção passar, cortar nesta
  ordem, por emenda antes de qualquer erro: extras, `gru` em 100% e 1%, depois a
  cobertura de 1%. Não reduzir épocas, sementes ou dobras.
- **Data de corte 10/01/2027:** sem o experimento principal completo, o artigo do
  IJCNN leva a versão atual corrigida.

## Antes do primeiro treino

1. Teste de vazamento: trocar o histórico dos nós ocultos não muda nenhuma previsão,
   em nenhum método.
2. Teste de causalidade: trocar profundidade e chuva depois da emissão não muda
   nenhuma previsão.
3. Teste de que os conjuntos de sensores são iguais entre métodos e encaixados.
4. Climatologia e normalização calculadas só nos eventos de treino de cada dobra.
5. Revisão pelo agente `research-integrity-reviewer`.
6. Gravar os conjuntos de sensores e seu hash.
