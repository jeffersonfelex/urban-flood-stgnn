# Protocolo proposto: informação pareada em pontos sem sensor

Rascunho de 22/12/2026. **Aguarda aprovação do usuário.** Nenhum escore foi calculado e não
houve treino além da cronometragem de uma época por modelo, com pesos descartados. Substitui
o desenho de [sparse_sensing_protocol.md](sparse_sensing_protocol.md), que fica como
registro e não deve ser executado. Depois de aprovado e commitado, qualquer mudança vira
emenda com data e motivo, escrita antes de ver novos erros. Não altera a solução congelada
(`linear_trend`) nem os resultados já registrados.

## Pergunta

Em pontos sem sensor, quando o grafo de drenagem e superfície acrescenta algo que um
modelo sem grafo, com a mesma chuva observada e os mesmos sensores, não extrai?

Hipóteses bilaterais: o grafo pode ajudar, não mudar nada ou piorar. Não se assume que
sensores sejam redundantes quando a chuva é exata, nem que seu valor cresça com o erro da
chuva.

## Dados e partições

- Só o treino de `ufb_all`: 84 eventos, 47 famílias, dobras de
  `configs/hybrid/folds.json`. **Validação, teste, Model_03 e Model_04 não são abertos.**
- São simulações hidráulicas com chuva uniforme no espaço, não observações de campo.
- Janelas como no estudo anterior: histórico de 60 min, passo de 5 min, `stride` 24.
  Horizontes de 15, 30 e 60 min. Nenhuma chuva futura.

| Dobra | Famílias | Eventos Model_1 | Eventos Model_2 | Uso |
|---|---:|---:|---:|---|
| 0 | 11 | 10 | 11 | só piloto |
| 1 | 12 | 10 | 11 | decisão |
| 2 | 12 | 11 | 10 | decisão |
| 3 | 12 | 12 | 9 | decisão |

- A decisão usa 63 eventos de 36 famílias; no Model_2, 30 eventos, um por família.
- Cada dobra de decisão é avaliada por modelos treinados nas outras três, inclusive a 0.
- A regra de família (mesmo número de evento nas duas redes) não é verificada.
- O treino já foi usado no desenvolvimento. O estudo é **exploratório**.
- No treino, a profundidade de todos os nós é conhecida, porque vem do simulador. Um sistema
  treinado só com medições reais não teria isso.
- **Base 1D:** a profundidade de drenagem usa o menor nível simulado em todos os eventos
  rotulados. Recalcular só com os 84 de treino deu as mesmas bases nos 215 nós
  ([B3](backlog.md)). A base ainda inclui eventos da dobra avaliada; declarar.

## Mapa de condições

**Sensores** `k` por rede: 0, 5, 1% e 10%, encaixados. As sementes 7, 19 e 43 definem o
sorteio, o modelo e a perturbação da chuva.

- 1% e 10% são os conjuntos de `configs/sparse/sensors.json`. O arquivo guarda índices
  ordenados, sem a ordem do sorteio. O conjunto de 5 usa a mesma permutação de
  `sensor_mask`: o primeiro nó de drenagem e os quatro primeiros de superfície.
- Total: 5; 38 (Model_1) ou 45 (Model_2); 374 ou 450. Na drenagem são 1; 1 ou 2; 2 ou 20.
- **Nós avaliados:** os que ficam ocultos com 10%, portanto em todo o mapa. São os mesmos
  para todo `k`, erro de chuva e método, e mudam só com a semente. No Model_2, 178 nós de
  drenagem em 4.047 (4,4%). As 12 células de área zero do Model_1 não têm profundidade e ficam
  fora. Conferir antes do piloto se algum sensor sorteado caiu nelas; se caiu, emendar.
- Com `k` = 0, IDW é a climatologia e os demais métodos usam só chuva e atributos.

**Erro da chuva** `CV`: 0, 0,25 e 0,5, só na entrada.

- **A chuva é uma série única por evento, entregue a todos os nós, inclusive os de drenagem.**
  Os dados convertidos não têm chuva nos nós 1D e o código atual a troca por uma constante
  (a média do treino). Sem essa correção, só o grafo levaria chuva à drenagem, e o desfecho (b)
  teria um ganho artificial. A série é lida das células 2D válidas; um teste confirma a entrega.
- Chuva de entrada = chuva verdadeira × `b` × `e_t`. O viés `b` é sorteado **por evento**;
  o ruído `e_t`, por passo de 5 min, independente.
- Os dois são lognormais de média 1. O de `b` tem o `CV` da célula e o de `e_t` tem
  `CV/2`. Com `CV` 0 a chuva é a original. Passo seco continua seco.
- Cada evento tem três realizações gravadas, com hash, iguais para todos os métodos. Os
  modelos simples treinam com as três. A rede sorteia uma por janela e época (624 janelas).
  A avaliação usa uma por semente. Os sorteios normais são os mesmos nas células com `CV`
  0,25 e 0,5.
- Os alvos vêm sempre da simulação original. A normalização usa a chuva original dos
  eventos de treino da dobra, igual para todos.

## Informação pareada

| Informação, conhecida na emissão | Só chuva | Demais métodos |
|---|---|---|
| Chuva (perturbada): último passo, médias de 15, 30, 60 e 180 min, acumulado e tempo desde o início do evento | sim | sim |
| Climatologia do nó, atributos estáticos, tipo e coordenadas do nó | sim | sim |
| Histórico de 60 min nos `k` sensores | não | sim |
| Estado inicial ou histórico dos nós ocultos | **não** | **não** |

- O acesso é igual, mas a representação difere: as redes leem as séries de 12 passos e os
  modelos simples leem resumos (última anomalia, inclinação e médias). Declarar.
- O tempo desde o início é contado do começo da simulação. Em operação seria preciso definir
  o início da chuva. Declarar.
- Climatologia: profundidade média do nó nos eventos de treino da dobra. Nas dobras
  internas é recalculada sem a dobra interna avaliada.
- A máscara é aplicada na origem por um código único. Um nó oculto carrega a climatologia
  e o indicador de ausência.
- `climatology` e IDW não usam toda a informação recebida. São pisos, não rivais pareados.
- **Coordenadas:** `1d_nodes_static.csv` e `2d_nodes_static.csv` têm `position_x` e
  `position_y` nas duas redes. Conferido em 22/12 no começo dos CSVs e nos arquivos de
  projeção do Drive: em cada rede, 1D e 2D usam a mesma zona State Plane, em pés (Tennessee
  no Model_1, California II no Model_2). Converter para metros. O `ufb_all` não as contém;
  entram num arquivo próprio com hash, normalizadas por rede. Se faltar algum nó, parar antes
  do piloto e emendar.

## Métodos

**Sem grafo** (distância euclidiana; nunca caminho na rede):

| Nome | Descrição |
|---|---|
| `climatology` | média do nó |
| `idw` | anomalia dos 8 sensores mais próximos, peso 1/distância, mantida constante |
| `rain_only` | XGBoost só com chuva e atributos do nó |
| `global_ridge` | última anomalia e inclinação de todos os sensores + chuva → campo inteiro; ridge ou kernel ridge RBF, escolhido nas dobras internas |
| `global_pod` | as mesmas entradas → coeficientes dos modos POD do campo |
| `xgb_near` | XGBoost com os 4 sensores mais próximos + chuva + atributos |

**Com topologia, sem mensagens:** `xgb_graph` é `xgb_near` mais atributos de vizinhança
(grau por tipo de ligação, média dos atributos estáticos e da climatologia dos vizinhos,
distância pela rede aos mesmos sensores). **Não é um modelo sem grafo**: fica fora da
escolha da base e do comparador da regra, e serve para interpretar o resultado.

- Os modelos simples são ajustados para cada célula do mapa, o que os favorece. Os globais
  são ajustados por rede. O XGBoost tem um modelo para drenagem (todos os nós ocultos) e
  um para superfície (10% dos nós ocultos por janela).
- Os hiperparâmetros são escolhidos nas dobras internas, dentro de cada dobra externa, na
  célula primária, e reutilizados no resto do mapa. XGBoost: a grade de 8 do estudo
  anterior. Ridge: penalidade em {0,1; 1; 10; 100; 1000}, com entradas padronizadas. RBF: a
  mesma penalidade, com largura igual à mediana das distâncias. POD: 90%, 95% ou 99% da
  variância.
- **O ST-GNN não tem busca.** Declarar no artigo.

**ST-GNN residual** e controles, com a mesma base, orçamento e sementes. As três variantes
recebem, em cada nó, a previsão da base e as entradas de sensores do `xgb_near`. Assim
`no_messages` também tem acesso às medições, e a comparação não repete o achado 1:

| Variante | Diferença |
|---|---|
| `graph_real` | ligações reais, superfície nos dois sentidos |
| `graph_rewired` | ligações religadas |
| `no_messages` | mesma rede, sem mensagens |

- Previsão = base + correção. A última camada da correção começa em zero, então o modelo
  parte exatamente da base. O corte em 0 m entra só na avaliação.
- **Base:** o método sem grafo com menor RMSE no piloto (dobra 0), na célula primária e no
  desfecho (a). É um só método para todo o mapa, ajustado por célula.
- **Resíduos fora da amostra:** nas três dobras de treino, cada evento recebe a base
  ajustada nas outras duas. Hiperparâmetros, climatologia e normalização dessa base também
  usam só essas duas. Na dobra avaliada, a base é ajustada nas três. A diferença de tamanho
  de treino entre os dois casos é declarada.
- As mensagens leem a memória da GRU, não só a entrada codificada. Assim a informação de
  um sensor avança até 3 saltos por passo do histórico. No desenho anterior eram 3 saltos em
  todo o histórico (o rollout acrescentava outros, só pela profundidade prevista), e com 1%
  só 23–28% dos nós ocultos alcançavam um sensor.
- 3 camadas, dimensão 16, lote 2, AdamW com taxa 0,001 e 15 épocas, sem parada antecipada.
  A perda é a média, com pesos iguais, do erro quadrático médio de drenagem e do de superfície
  nos nós ocultos da célula sorteada. Sem isso a drenagem quase não pesaria.
- Rollout de 12 passos. A base é ajustada para os 12, com o passo como atributo no XGBoost e
  como saída nos modelos globais (ver decisão pendente 1).
- *Teacher forcing* só nos nós com sensor: 1, 0,67 e 0,33 nas três primeiras épocas, 0 nas
  doze seguintes, sem reinício.
- Uma rede por variante, dobra e semente (27 treinos). Cada lote sorteia uma célula: metade
  das vezes a primária, metade uma das outras 11.
- **Religação:** troca de destinos entre pares de ligações do mesmo tipo, preservando grau
  de entrada e de saída por tipo, sem laços nem duplicatas. Todo par recíproco é trocado
  junto: superfície, drenagem e troca drenagem–superfície. Os atributos seguem a ligação.
  São 10 tentativas por ligação e uma religação por semente. Registrar a fração efetivamente
  trocada, sobretudo na drenagem do Model_1 (17 nós), e o alcance dos sensores, que tende a
  crescer na rede religada.
- Se menos de 80% das ligações de algum tipo no Model_2 forem trocadas, parar e emendar. No
  Model_1, só registrar.
- Superar a rede religada indica valor da **vizinhança real**. Não separa hidráulica de
  proximidade espacial, que a religação também destrói.

## Desfechos e regra de decisão

**Célula primária, fixada antes de qualquer escore:** `k` = 1%, `CV` 0,25, horizonte de
30 min.

- **(a)** todos os nós avaliados das duas redes;
- **(b)** só os nós de drenagem avaliados do Model_2.

O desfecho (b) **nasceu de uma análise exploratória** na validação: com todos os nós
medidos, o híbrido errou menos que o XGBoost na drenagem do Model_2 (10,62 contra 10,98 cm,
execução em GPU, 13 eventos, sem intervalo). Na drenagem do Model_1 e na superfície das duas
redes ocorreu o contrário. **Esse ganho tem uma explicação concorrente:** naquele estudo os nós
de drenagem também recebiam chuva constante, e só o ST-GNN podia trazê-la da superfície.

Métrica: RMSE por evento, média das três sementes dentro do evento, depois média com peso
igual por evento. Para cada desfecho, o **grafo ajuda** somente se:

1. o RMSE de `graph_real` for ao menos **5% menor** que o do melhor método sem grafo. Os
   candidatos são os seis da tabela "Sem grafo", e o melhor é o de menor RMSE **nas próprias
   dobras de decisão**, o que desfavorece o grafo;
2. o intervalo da diferença pareada contra `graph_rewired` ficar todo abaixo de zero;
3. o intervalo contra `no_messages` ficar todo abaixo de zero.

Intervalos: bootstrap por família, semente 7, 10.000 repetições, **97,5%** (Bonferroni para
dois desfechos). As condições 2 e 3 precisam valer juntas e não pedem outra correção.

Redução relativa = 1 − média(`graph_real`) / média(melhor sem grafo), recalculada em cada
reamostra de famílias, com o melhor fixado na amostra completa; quantis 1,25% e 98,75%. O
`cluster_bootstrap` atual só dá diferença absoluta e 95%, e precisa ser estendido.

Leitura de cada desfecho, na primeira linha que se aplicar:

1. **O grafo ajuda:** a regra foi cumprida.
2. **Falta especificidade:** a condição 1 passa, mas 2 ou 3 falha. O ganho não pode ser
   atribuído às ligações reais.
3. **O grafo piora:** o intervalo da redução fica todo abaixo de 0.
4. **Ganho menor que a margem:** o limite superior da redução fica abaixo de 5%.
5. **Inconclusivo:** os demais casos.

Se a regra passar e `xgb_graph` tiver RMSE igual ou menor que `graph_real`, a conclusão é
que a **topologia** ajuda, não que as mensagens sejam necessárias.

Os intervalos refletem a variação entre famílias, não a de treinos e sorteios de sensores,
que têm só três sementes. Com 30 famílias em (b), a cobertura pode ficar abaixo da nominal. O
artigo não fala em significância nem em confirmação.

**Descritivo, sem mudar a decisão:** o resto do mapa, os outros horizontes, MAE, viés, CSI
no limiar do nó, drenagem e superfície por rede, e eventos que começam secos ou molhados.
Um evento começa molhado se mais de 50% das células passam de 10 cm no instante 0; esse
rótulo usa a simulação, serve só para separar resultados e nenhum método o recebe.

## Piloto (dobra 0)

- Treina nas dobras 1–3 e avalia na 0, só com métodos sem rede neural, em todo o mapa e com
  os dois desfechos separados.
- Define **apenas** a base. Célula, margem, regra e hiperparâmetros não mudam depois dele.
- Os erros internos nas dobras 1–3 servem só para escolher hiperparâmetros. São gravados, não
  relatados, e não mudam base, célula, margem ou regra. Depois a dobra 0 entra no treino da
  decisão. Declarar.
- Espaço para o grafo: erro do melhor método simples, em cm, e quanto ele cai de `k` = 1%
  para 10%. É uma referência, não um limite do que o grafo pode ganhar.

## Orçamento

- Pela medição de 22/12 (314 s e 57 s por época): 18 treinos com mensagens e 9 sem, de 15
  épocas, somam 23,6 h + 2,1 h = **25,7 h**. Não inclui a avaliação das 12 células, os
  ajustes da base nem o custo das novas entradas.
- Medir de novo antes de treinar. **Teto: 40 h** no total. Se a projeção passar,
  parar e pedir decisão. Retirar células do mapa quase não reduz os 27 treinos; a primeira
  opção é a previsão direta. Não cortar sementes, dobras nem controles.
- As previsões da base ocupam cerca de 1,5 GB por dobra, semente e realização (12 células,
  12 passos, `float32`). Gerar por dobra e semente e apagar depois do treino.
- **10/01/2027:** sem redes prontas, avisar e propor a versão reduzida.

## Antes do primeiro escore

1. Trocar o histórico dos nós ocultos, ou qualquer dado após a emissão, não muda nenhuma
   previsão, em nenhum método.
2. A chuva perturbada nunca chega aos alvos.
3. Todos os métodos recebem a mesma janela mascarada e a mesma realização de chuva, inclusive
   nos nós de drenagem.
4. Conjuntos de sensores encaixados; nós avaliados iguais em todo o mapa.
5. A religação preserva grau e tipo.
6. A correção inicial é zero.
7. Nenhum resíduo de treino vem de base que viu o evento.
8. Sensores, chuvas, coordenadas e religações gravados com hash.
9. Revisão pelo `research-integrity-reviewer`.

## Literatura

Nenhum trabalho abaixo pode sustentar alegação de novidade antes da leitura completa.

| Trabalho | O que se sabe | Lido | O que derrubaria a novidade |
|---|---|---|---|
| He et al. 2025, *J. Hydrology* 663, [134306](https://doi.org/10.1016/j.jhydrol.2025.134306) | GNN com atributos físicos para prever nível em toda a rede com poucos sensores | só a prévia, em sessão anterior | comparar com modelo sem grafo que recebe os mesmos sensores e a mesma chuva |
| He et al. 2025, *J. Hydrology* 652, [132681](https://doi.org/10.1016/j.jhydrol.2025.132681) | STGCN reconstrói 527 nós a partir de 7 sensores | resumo | idem, ou controle de topologia |
| Liu et al., *Water Research* 308, [126917](https://doi.org/10.1016/j.watres.2026.126917) | atenção modulada pela topologia, com previsão e monitoramento esparso | resumo | ablação da topologia com informação igual |
| Zheng et al. 2026, *Water Research* 300, [125930](https://doi.org/10.1016/j.watres.2026.125930) (PubMed 41997102) | GNN com sensores esparsos e chuva incerta, sem chuva explícita na entrada | resumo | mapa de número de sensores × erro da chuva |
| Kirschstein & Sun, ICML 2024, [arXiv 2405.19836](https://arxiv.org/abs/2405.19836) | em rios, retirar as ligações quase não muda o erro; sem rede religada e sem estações ocultas | texto lido por agente automático, não pelos autores | já responde à pergunta para rios medidos; o artigo precisa se posicionar em relação a ele |
| Ding et al., [arXiv 2511.04556](https://arxiv.org/abs/2511.04556) | reconstrói vazão com 5 de 76 condutos, sem grafo | resumo | não derruba; reforça a necessidade do reconstrutor global |
| El Ghabi et al. 2026, HydroGNN, [código](https://github.com/ImaneELGHABI/HydroGNN_release) | reconstrução em drenagem com 1% de sensores (Bellinge, Tuindorp) | só a descrição do depósito no Zenodo | comparação pareada com modelo sem grafo |
| Wang et al., [arXiv 2410.05536](https://arxiv.org/abs/2410.05536) | discorda de Kirschstein & Sun: atribui o resultado à compressão de informação e adensa o grafo | trecho de busca | não derruba; é a objeção mais provável a um resultado negativo |

**Ler na íntegra antes de fechar o protocolo:** os dois He, Liu, Zheng,
Kirschstein & Sun e Ding. **Antes de escrever:** Wang e HydroGNN, achados nesta busca.

O que restaria como contribuição, se as leituras confirmarem: avaliação com informação
pareada em drenagem e superfície acopladas, controle de topologia por religação e o mapa de
sensores × erro da chuva. Grafo com poucos sensores **não é novo**.

## Decisões pendentes do usuário

1. **Previsão direta em vez de rollout.** O texto acima segue o pedido (rollout com
   *teacher forcing*). Recomendação: prever as três correções de uma vez a partir do
   histórico. Elimina o *teacher forcing*, reduz os passos da rede de 24 para 12 e as
   previsões guardadas da base de 12 para 3 passos.
2. **Intervalo também contra o melhor método sem grafo.** A regra pedida usa só a
   estimativa pontual de 5%. Sem intervalo, "ajuda" pode sair de uma diferença que
   inclui zero. Recomendação: exigir também que o intervalo da redução fique acima de zero.
3. **Margem de 5% em (b).** O ganho exploratório foi de 3,3%, em outra condição e com a chuva
   ausente na drenagem.
   Recomendação: manter 5%. Ajustar a margem ao efeito já visto enfraqueceria o teste.
4. **Ruído por passo de `CV/2`.** O pedido não fixava o valor.
5. **Metade dos lotes na célula primária.** Com sorteio uniforme ela receberia 1/12 do
   treino, enquanto os modelos simples são ajustados para ela.
