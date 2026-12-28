# Protocolo: informação pareada em pontos sem sensor

**Aprovado pelo usuário em 22/12/2026**, no texto do commit `564f4c8`. Revisado antes por
parecer externo (Claude Science) e pelo `research-integrity-reviewer`. Nenhum escore foi calculado e não
houve treino além da cronometragem de uma época por modelo, com pesos descartados. Substitui
o desenho de [sparse_sensing_protocol.md](sparse_sensing_protocol.md), que fica como
registro e não deve ser executado. A partir daqui, qualquer mudança vira
emenda com data e motivo, escrita antes de ver novos erros. Não altera a solução congelada
(`linear_trend`) nem os resultados já registrados.

## Pergunta

Alvo: 42º IAHR World Congress (escolha do usuário em 22/12/2026).

**Principal:** com poucos sensores e chuva incerta, o que mais ajuda a prever alagamento onde
não há medição: a chuva, os sensores ou a rede de drenagem e superfície?

**Segunda pergunta:** com a mesma chuva e os mesmos sensores, uma rede neural de grafo extrai
algo que um modelo sem grafo não extrai?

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
  rotulados. Recalcular só com os 84 de treino deu as mesmas bases nos 215 nós (item B3 de
  [backlog.md](backlog.md), pendências conhecidas da conversão). A base ainda inclui eventos da dobra avaliada; declarar.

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
- O nome da célula é só o `CV` do viés. Por passo, o total é 28% na célula 0,25 e 57% na 0,5.
  Na média de 60 min o ruído independente cai para 3,6% e 7,2%, então o viés domina.
- `CV/2` é um cenário, não uma calibração. Erros de atraso e chuva não detectada **não** são
  simulados. Declarar.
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

- As redes recebem os resumos de chuva, os de sensores do `xgb_near` e as séries de 12 passos.
  Os demais sensores chegam pela base, se ela for global, ou pelas mensagens. Vencer
  `no_messages` pode refletir acesso a mais sensores. Declarar.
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

**Contribuição de cada fonte** (resultado principal; regra na seção de desfechos). O mesmo XGBoost, com a
mesma grade e escolha separada para cada versão, recebe: só chuva
(`rain_only`); só sensores (`xgb_near_norain`); chuva e sensores (`xgb_near`). Cada um tem uma versão com atributos de rede; com os dois, ela é o
`xgb_graph`. Sem sensores, essa versão não recebe a distância pela rede até eles.

- "Sem chuva" retira todos os resumos de chuva e o tempo desde o início. Roda em `k` = 5, 1% e
  10% e não depende do `CV`. O `global_ridge` também tem essa versão.
- A contribuição de uma fonte depende da ordem. Relatar as duas: chuva antes e depois dos
  sensores, e o contrário. O ponto de partida, sem as duas fontes, é a `climatology`,
  que não é um XGBoost: o primeiro contraste mistura fonte e tipo de modelo. Declarar.
- As versões sem chuva têm menos informação, então não são candidatas a base nem a comparador.
- Coordenadas, atributos do nó e climatologia ficam em todas as versões. "Chuva" inclui o tempo
  desde o início. Declarar.
- "Rede", aqui, são atributos de vizinhança dados ao XGBoost, não mensagens. O valor das
  mensagens é a segunda pergunta.

**Ajuste dos modelos simples:**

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
- **Previsão direta:** a rede lê os 12 passos do histórico e emite de uma vez as correções de
  15, 30 e 60 min. Não há rollout nem *teacher forcing*. A base é ajustada para os mesmos três
  horizontes, com o horizonte como atributo no XGBoost e como saída nos modelos globais. No
  XGBoost, o alvo de cada horizonte é dividido pelo seu desvio-padrão no treino, para que 60 min
  não domine o ajuste.
- 3 camadas, dimensão 16, lote 2, AdamW com taxa 0,001 e 15 épocas, sem parada antecipada.
- **Perda:** só nos nós ocultos. O erro quadrático de cada grupo (rede × tipo de nó) é dividido
  pelo erro quadrático médio da base fora da amostra no mesmo grupo, célula e horizonte,
  calculado só no treino da dobra. O divisor é calculado por semente, nos mesmos nós da perda e nas
  três realizações da chuva. Depois tira-se a média dos horizontes e dos grupos presentes no
  lote. Com correção zero, a perda esperada é 1. A avaliação usa só os nós ocultos com 10%.
- Motivo: na validação já registrada, a drenagem do Model_2 tem 4,4% dos nós e 48% do erro
  quadrático do XGBoost em 30 min. Sem ponderação ela já pesa. Com pesos iguais por tipo e sem
  essa divisão, ficaria com cerca de 95% da perda. A drenagem do Model_1 (17 nós) passa a pesar
  tanto quanto os outros grupos. Declarar.
- **Convergência, medida só na perda de treino:** um treino convergiu se a perda média das
  épocas 13–15 diferir da média das épocas 10–12 em no máximo 2%, para mais ou para menos.
  Se algum dos 27 não convergir, todos recebem mais 5 épocas, uma única vez, se couber no teto,
  continuando do estado do otimizador. A conta é refeita nas épocas 18–20 contra 15–17.
  Avaliam-se sempre os pesos da última época.
- Se ainda falhar, ou se não couber, **todas** as leituras da regra levam o aviso, com a lista
  das variantes não convergidas. Se for um controle, "o grafo ajuda" não é declarado: relata-se
  "regra cumprida, controle não convergido". Tudo isso é decidido antes de abrir os escores
  das redes.
- Uma rede por variante, dobra e semente (27 treinos). Cada lote sorteia uma célula: metade
  das vezes a primária, metade uma das outras 11. Cada secundária recebe cerca de 4,5% do
  treino: o mapa é descritivo, e uma célula secundária sem ganho não prova que o grafo não ajuda.
- **Religação:** troca de destinos entre pares de ligações do mesmo tipo, preservando grau
  de entrada e de saída por tipo, sem laços nem duplicatas. Todo par recíproco é trocado
  junto: superfície, drenagem e troca drenagem–superfície. Os atributos seguem a ligação.
  São 10 tentativas por ligação e uma religação por semente. Registrar a fração efetivamente
  trocada, sobretudo na drenagem do Model_1 (17 nós), e o alcance dos sensores, que tende a
  crescer na rede religada.
- Se menos de 80% das ligações de algum tipo no Model_2 forem trocadas, parar e emendar. No
  Model_1, só registrar.
- Superar a rede religada indica valor da **vizinhança real**. Não separa hidráulica de
  proximidade espacial, que a religação também destrói. Sem outro controle, nenhum ganho é
  atribuído à hidráulica.
- **Controle opcional**, só se a regra passar: trocar as ligações de drenagem e de troca por
  vizinhos euclidianos, mantendo a superfície. São 9 treinos a mais; construção e custo exigem
  emenda antes de rodar.

## Desfechos e regra de decisão

**Célula primária, fixada antes de qualquer escore:** `k` = 1%, `CV` 0,25, horizonte de
30 min.

- **(a)** todos os nós avaliados das duas redes;
- **(b)** só os nós de drenagem avaliados do Model_2.

Os dois **não são independentes**: a drenagem do Model_2 também pesa muito em (a). Superfície e
drenagem são sempre relatadas separadas, por rede.

O desfecho (b) **nasceu de uma análise exploratória** na validação: com todos os nós
medidos, o híbrido errou menos que o XGBoost na drenagem do Model_2 (10,62 contra 10,98 cm,
execução em GPU, 13 eventos, sem intervalo). Na drenagem do Model_1 e na superfície das duas
redes ocorreu o contrário. **Esse ganho tem uma explicação concorrente:** naquele estudo os nós
de drenagem também recebiam chuva constante, e só o ST-GNN podia trazê-la da superfície. O
Model_1 tinha a mesma falha e lá o híbrido piorou, o que enfraquece essa explicação sem
descartá-la. O ganho não pode ser atribuído à topologia.

Métrica: RMSE por evento, média das três sementes dentro do evento, depois média com peso
igual por evento.

### Resultado principal: o que mais ajuda

Na célula primária, o modelo completo é o `xgb_graph` (chuva, sensores e rede). A contribuição
de cada fonte é o aumento relativo do RMSE quando só ela é retirada: RMSE sem a fonte / RMSE do
completo − 1, recalculado em cada reamostra de famílias (quantis 0,2% e 99,8%).

| Fonte | Modelo sem ela |
|---|---|
| Chuva | sensores + rede |
| Sensores | chuva + rede |
| Rede | `xgb_near` |

- São 3 contribuições e 3 diferenças entre elas, em 2 desfechos: 12 intervalos, cada um com
  nível de 99,6% (Bonferroni), bootstrap por família, semente 7, 50.000 repetições.
- Uma fonte **acrescenta às outras duas** se o intervalo da sua contribuição ficar todo acima de zero, e
  **atrapalha** se ficar todo abaixo. Se incluir zero, não há conclusão sobre ela.
- Uma fonte é **a que mais acrescenta** só se o intervalo da sua contribuição e os das suas
  diferenças contra as outras duas ficarem todos acima de zero. Sem isso, relatar "sem ordem
  definida", mesmo que as estimativas sejam diferentes.
- Fontes redundantes podem ter contribuição pequena ao serem retiradas uma a uma. Isso não quer
  dizer que não ajudam. Por isso as contribuições de chuva e de sensores sozinhos, contra a
  `climatology`, também são relatadas, sem mudar a conclusão.
- Com 30 a 36 famílias, quantis tão extremos são instáveis, e o poder não foi estimado. Declarar.
- A resposta vale para esta célula: 1% de sensores, `CV` 0,25 e 30 min. O resto do mapa
  mostra, só como descrição, como ela muda com o número de sensores e o erro da chuva.
- Pode ser calculado antes dos treinos das redes. Para isso, ficam commitados antes: código,
  configuração, base, religação (com o teste de 80%), tempo por época e se as 5 épocas extras
  cabem no teto. As redes são treinadas e relatadas seja qual for este resultado.

### Segunda pergunta: as mensagens do grafo

Para cada desfecho, o **grafo ajuda** somente se:

1. o RMSE de `graph_real` for ao menos **5% menor** que o do melhor método sem grafo. Os
   candidatos são os seis da tabela "Sem grafo", e o melhor é o de menor RMSE **nas próprias
   dobras de decisão**, o que desfavorece o grafo. O intervalo da redução também precisa ficar
   todo acima de zero;
2. o intervalo da diferença pareada contra `graph_rewired` ficar todo abaixo de zero;
3. o intervalo contra `no_messages` ficar todo abaixo de zero.

Intervalos: bootstrap por família, semente 7, 10.000 repetições, **97,5%** (Bonferroni para
dois desfechos). As condições 2 e 3 precisam valer juntas e não pedem outra correção.

Redução relativa = 1 − média(`graph_real`) / média(melhor sem grafo), recalculada em cada
reamostra de famílias, com o melhor fixado na amostra completa; quantis 1,25% e 98,75%. O
`cluster_bootstrap` atual só dá diferença absoluta e 95%, e precisa ser estendido.

Leitura de cada desfecho, na primeira linha que se aplicar:

1. **O grafo ajuda:** a regra foi cumprida.
2. **Falta especificidade:** a condição 1 passa inteira (5% e intervalo), mas 2 ou 3 falha. O
   ganho não pode ser atribuído às ligações reais.
3. **Erra mais que o melhor sem grafo:** o intervalo da redução fica todo abaixo de zero. Só se
   diz que as mensagens pioram se o intervalo contra `no_messages` ficar todo acima de zero.
4. **Ganho pequeno:** o intervalo fica todo acima de zero, mas a redução é menor que 5%. É
   relatado à parte, com as condições 2 e 3, e não conta como "ajuda".
5. **Sem ganho relevante:** o intervalo inclui zero e seu limite superior fica abaixo de 5%.
   Não exclui piora; relatar também o limite inferior.
6. **Inconclusivo:** os demais casos.

**Poder limitado em (b).** Com a variação entre os 13 eventos do estudo anterior, 30 famílias
dariam erro-padrão de 1,0 a 1,2 ponto percentual na redução. Um ganho real de 5% passaria na
condição 1 cerca de metade das vezes; para 80%, precisaria ser de uns 6%. Aquele estudo tinha
todos os nós medidos; com 1 ou 2 sensores na drenagem a variação pode ser maior. O poder da regra
completa é igual ou menor, porque ela também exige 2 e 3. O de (a) não foi estimado.

Se a regra passar e `xgb_graph` tiver RMSE igual ou menor que `graph_real`, a conclusão é
que a **topologia** ajuda, não que as mensagens sejam necessárias.

Os intervalos refletem a variação entre famílias, não a de treinos e sorteios de sensores,
que têm só três sementes. Com 30 famílias em (b), a cobertura pode ficar abaixo da nominal. O
artigo não fala em significância nem em confirmação.

**Descritivo, sem mudar a decisão:** o resto do mapa, os outros horizontes, MAE, viés, CSI
no limiar do nó, e eventos que começam secos ou molhados.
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
  épocas, somam 23,6 h + 2,1 h = **25,7 h** com rollout. A previsão direta passa de 24 para 12
  passos e deve custar menos, mas **não foi medida**. O total não inclui a avaliação das 12
  células, os ajustes da base, as novas entradas nem as 5 épocas extras.
- Medir de novo antes de treinar. **Teto: 40 h** no total. Se a projeção passar,
  parar e pedir decisão. Retirar células do mapa quase não reduz os 27 treinos. Não cortar sementes, dobras nem controles.
- As previsões da base ocupam cerca de 0,4 GB por dobra, semente e realização (12 células,
  3 horizontes, `float32`), ou 1,1 GB nas três realizações. Gerar por dobra e semente e apagar depois do treino.
- O custo das versões do XGBoost também não foi medido. Medir no piloto.

## Cronograma (IAHR)

Prazos conferidos em 22/12/2026 em [iahr2027.org](https://www.iahr2027.org/abstract-submission.htm).

| Até | Entrega |
|---|---|
| 24/12 | protocolo aprovado e commitado |
| 29/12 | código, testes, revisão de integridade e piloto |
| 05/01 | resultado principal (XGBoost nas dobras 1–3) |
| 10/01 | redes prontas; se não, o resumo sai só com o resultado principal |
| 13/01 | resumo revisado pelos autores (até 300 palavras, em inglês, no modelo oficial) |
| **15/01** | **prazo oficial do resumo** |
| 16/01 a 15/03 | artigo completo, opcional, até 8 páginas |

O resumo só traz números já calculados e não promete resultado das redes. Também não alega
novidade sem as leituras da seção Literatura.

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

**Ler na íntegra antes de alegar qualquer novidade ou escrever o artigo:** todos os da tabela.
Zheng vem primeiro, por tratar de sensores esparsos e chuva incerta. O protocolo pode ser
aprovado antes, porque o desenho não depende da novidade. O risco é descobrir depois que parte
da pergunta já foi respondida.

O que restaria como contribuição, se as leituras confirmarem: avaliação com informação
pareada em drenagem e superfície acopladas, controle de topologia por religação e o mapa de
sensores × erro da chuva. Grafo com poucos sensores **não é novo**.

## Emenda 1 (aprovada pelo usuário em 22/12/2026, no texto do commit `7baed85`)

**Motivo.** A conferência pedida em "Mapa de condições" achou 3 sensores em células do Model_1 sem
profundidade (`surface_3706`, `surface_3708` e `surface_3710`), só na semente 7 e só no nível de
10%. Feita nos 84 eventos de treino, antes de qualquer escore.

**Mudança.** Esses três sensores são descartados: o Model_1 fica com 371 em vez de 374 nessa
semente. Nada mais é sorteado de novo. A célula primária (1%), o nível de 5 e os nós avaliados não
mudam, e os conjuntos continuam encaixados.

## Emenda 2 (troca para a GPU pedida pelo usuário em 23/12/2026)

**Motivo.** Tempo. Nesta máquina, com dados sintéticos do tamanho real (585 mil linhas, 43
colunas), uma árvore leva 0,142 s na CPU e 0,034 s na GTX 1050 com profundidade 4, e 0,178 s contra
0,083 s com profundidade 6. O erro nesses dados foi equivalente (0,1202 contra 0,1185 e 0,1047
contra 0,1048).

**Mudança.** Todos os ajustes do XGBoost, em todas as etapas, rodam em CUDA com a versão 3.2.0. A
3.4.1 do ambiente travado não funciona nessa placa (*compute capability* 6.1). O ambiente é
separado e tem as mesmas versões do `uv.lock` nas demais bibliotecas. O programa recusa XGBoost
treinado em outro dispositivo e grava dispositivo e versão no plano de cada pasta.

**O que não muda.** Dados, dobras, sementes, grade, atributos, linhas, métricas e regras. Os outros
métodos simples continuam em CPU. O dispositivo das redes será escolhido na medição de tempo, antes
do primeiro treino, e valerá para todas.

**Piloto interrompido.** O piloto em CPU foi parado depois de 31 ajustes (climatologia, IDW, ridge,
POD e `rain_only`, só na semente 7). Nenhum escore dele foi lido. O piloto recomeça do zero em
outra pasta e nada do primeiro é reaproveitado.

## Emenda 3 (redes na GPU, autorizada pelo usuário em 23/12/2026)

**Motivo.** O usuário pediu para passar tudo para a GPU e continuar o treino sem parada, se o piloto
cumprir as quatro condições registradas em `matched_information_status.md` antes de existir a tabela.

**Mudança.** As 27 redes treinam e preveem em CUDA, com PyTorch 2.6.0+cu118. Todas usam a mesma placa
e o mesmo ambiente. A partir da medição de tempo, tudo roda num só ambiente, com esse PyTorch e o
mesmo XGBoost 3.2.0 do piloto. O programa grava a versão do PyTorch no plano das redes e recusa
continuar com outra.

**Sem repetição exata.** Um passo do grafo real do Model_2 leva 1,22 s na GPU no modo
determinístico, 0,41 s no modo livre e 1,42 s na CPU. Usa-se o modo livre nas três variantes, porque
o determinístico sozinho passaria de 30 h. As somas sobre as ligações variam nas últimas casas entre
execuções, então repetir o treino não reproduz os mesmos pesos. Cada rede é treinada uma só vez, os
pesos ficam gravados e nenhuma é refeita depois de vista. Declarar no artigo.

**O que não muda.** Arquitetura, inicialização (sorteada na CPU, com as mesmas sementes), lotes,
perda, épocas, regra de convergência, métricas, regra de decisão e teto de 40 h. A comparação usa a
mesma precisão (`float32`) nas três variantes.

## Emenda 4 (controle com vizinhos euclidianos, autorizada em 25/12/2026)

**Autorização.** O usuário incluiu este treino na lista do que queria que fosse feito ("quero que você faz [...]
Treino extra do grafo: mostra se o ganho vem da rede de drenagem ou só da proximidade entre os pontos") e, depois
de receber o pedido de aprovação, escreveu: "não tem problema se passar de 40 horas o treino". Isso foi lido
como autorização. Ele não usou a palavra "aprovo", e a leitura foi informada na resposta.

Escrita em 25/12/2026, **depois** de ver o resultado da segunda pergunta e antes de treinar qualquer
rede deste controle. É o controle opcional previsto no protocolo. A regra passou em (b), com o aviso de
convergência, e não em (a).

**Pergunta.** `graph_real` erra 0,19 cm menos que `graph_rewired` em (b). A religação destrói os canos
reais e também a proximidade: o comprimento mediano dos canos passa de 97 m para cerca de 1.000 m. O ganho
vem do traçado real dos canos ou só de ligar poços próximos?

**Construção de `graph_near`.**

- Drenagem: os canos são trocados pela árvore geradora mínima euclidiana dos poços. As duas redes reais são
  árvores, então o número de ligações é o mesmo (16 e 197), sem nenhum parâmetro para escolher.
- Canos reais que já estão na árvore ficam como estão. Os outros recebem as ligações que faltam, a mais
  curta com a mais curta, com sentido sorteado por semente. Os atributos ficam na posição, como na religação.
- Troca drenagem–superfície: cada poço liga-se à célula mais próxima. A superfície não muda.

**Alcance, medido só na estrutura.** Mudam 41% dos canos do Model_2 e 25% dos do Model_1 (4 de 16). Na troca,
o Model_2 muda em 5% dos poços e o Model_1 em nenhum: os poços já estavam ligados à célula mais próxima. O
controle testa, portanto, o traçado dos canos, e só na parte que difere da vizinhança. Uma diferença
pequena é o resultado mais provável.

**Treino.** 9 redes (3 dobras × 3 sementes), com arquitetura, inicialização, lotes, perda, base e 15 épocas
iguais às de `graph_real`. A base é refeita e precisa reproduzir a gravada. A convergência usa a mesma regra
e é registrada antes dos escores. As redes e os escores anteriores só são lidos; tudo fica em `near/`.

**Leitura**, só para (b), na célula primária, com intervalos de 97,5% por família (duas comparações),
semente 7 e 10.000 repetições. Vale a primeira linha que se aplicar:

1. **O traçado real acrescenta além da proximidade:** `graph_real` − `graph_near` todo abaixo de zero.
2. **O traçado real é pior que a proximidade:** a mesma diferença toda acima de zero.
3. **A proximidade reproduz o ganho:** essa diferença inclui zero e `graph_near` − `graph_rewired` fica todo
   abaixo de zero. Não há então evidência de que o traçado real acrescente.
4. **Inconclusivo:** os demais casos.

(a) é relatado só como descrição. A leitura da segunda pergunta **não muda** com este controle, e o aviso de
convergência vale também para ele. Com três sementes, os intervalos não cobrem a variação entre treinos.
Mesmo na leitura 1, nada é atribuído à hidráulica além do traçado dos canos.

**Custo.** 9 × 15 épocas de cerca de 204 s são 7,7 h, mais cerca de 1,2 h para refazer as bases e alguns
minutos de avaliação, só na célula primária. O estudo gastou cerca de 29 h até aqui; com o controle ficaria
perto de 38 h, abaixo do teto de 40 h. Código: `matched_near.py`, sem alterar o código congelado.

## Emenda 5 (fim do teto de 40 h, 25/12/2026)

Por decisão do usuário ("não tem problema se passar de 40 horas o treino, o importante é escolher o melhor
modelo"), o teto de 40 h deixa de valer daqui em diante. Nada do que já foi treinado, escolhido ou avaliado muda:
as 27 redes continuam como estão. Treinar por mais tempo as 13 que não convergiram seria uma análise posterior ao
resultado e exigiria emenda própria.

## Notas de implementação

Escritas em 22/12/2026, com o código e antes de qualquer escore. Fixam pontos que o texto
aprovado deixava abertos; não mudam pergunta, célula, margem nem regra.

1. **Linhas do XGBoost.** Os 10% de nós de superfície de cada janela são divididos entre as três
   realizações da chuva. Na drenagem, todos os nós ocultos entram com as três.
2. **Versões só com chuva.** Não dependem de `k`: há um ajuste por `CV`, com os nós ocultos da
   célula de 1%. Por isso, na célula primária, todas as versões treinam com os mesmos nós.
3. **Escolha de hiperparâmetros.** Menor RMSE em 30 min nos nós ocultos da célula primária, média
   simples das dobras internas. Separada para drenagem e superfície no XGBoost, e por rede nos
   métodos globais. Usa as três realizações da chuva, sem corte em 0 m; no XGBoost, com os mesmos
   10% de nós de superfície por janela.
4. **Correção da rede.** A saída é multiplicada pelo RMSE da base no treino, por rede, tipo de nó e
   horizonte, na célula primária. Só define a unidade da saída; é igual nas três variantes.
5. **Lotes.** Cada lote tem janelas de uma só rede. Janelas, células e realizações sorteadas são
   as mesmas nas três variantes.
6. **Teto de 40 h.** A projeção soma todas as etapas: piloto, contrastes, resto do mapa, base,
   15 épocas e avaliação. As 5 épocas extras só são autorizadas se couberem depois disso.
7. **Travas.** Etapas que calculam escores exigem código, configuração e protocolo commitados. As
   que vêm depois do piloto exigem também `configs/matched/frozen.json`, com base, religação,
   tempos e hashes, inclusive o do código das regras de decisão.
8. **Entrada da base na rede.** A previsão da base entra como anomalia em relação à climatologia
   das mesmas dobras em que a base foi ajustada. Com a climatologia das três dobras, a entrada de
   treino carregaria a média do próprio evento.
9. **Otimizador.** Sem *weight decay* e com norma do gradiente limitada a 5, como nos treinos
   anteriores do projeto.
10. **Série de chuva.** "Células 2D válidas" são as que têm profundidade. As 12 células de área
    zero do Model_1 trazem chuva zero e ficam fora da leitura; nas demais a chuva é uniforme nos 84
    eventos de treino. Os nós de drenagem não têm chuva em nenhum deles.

## Decisões incluídas nesta versão

Aprovadas pelo usuário em 22/12/2026:

1. Previsão direta, no lugar do rollout com *teacher forcing* do pedido original.
2. Intervalo acima de zero também contra o melhor método sem grafo, além dos 5%.
3. Margem de 5% mantida em (b). O ganho exploratório foi de 3,3%, em outra condição;
   ajustar a margem ao efeito já visto enfraqueceria o teste.
4. Ruído por passo de `CV/2`.
5. Metade dos lotes na célula primária.
6. Perda dividida pelo erro da base por grupo, célula e horizonte.
7. Convergência com limite de 2%, uma extensão de 5 épocas e aviso em todas as leituras.
8. Leitura dos artigos exigida antes de escrever, não antes de aprovar.

9. Alvo IAHR: a contribuição de cada fonte é o resultado principal, e o grafo neural, a segunda
   pergunta.
