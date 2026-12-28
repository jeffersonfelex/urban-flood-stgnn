# Protocolo: previsão com dados medidos em quatro cidades

**Regras de 25/12/2026, escritas e commitadas antes de calcular qualquer erro de previsão com estes dados.**
Substituem o rascunho que cobria só o Blue Heart (commit `b63c20e`). É um estudo separado: não altera a
[informação pareada](matched_information_protocol.md) nem a solução congelada (`linear_trend`), e os dados
medidos nunca entram no mesmo treino que as simulações.

**Autorização.** Depois de receber o rascunho para aprovar, o usuário respondeu em 25/12/2026: "Faça o cálculo
de erro de previsão", "Não seria mais interessante utilizamos todos os dataset que fizemos?", "Faça a etl de
todos os datasets se for necessário para melhorar o modelo", "Utilize o melhor método sendo o modelo linear ou
não linear" e "não tem problema se passar de 40 horas o treino, o importante é escolher o melhor modelo, seja
ele linear, ou não linear quero o melhor modelo". Foi lido como ordem para calcular, com três mudanças: todas as
cidades que servem à pergunta, escolha do melhor modelo e nenhum teto de tempo. O usuário não leu este texto
final antes do commit.

**Revisão.** Antes do commit, um agente conferiu a conversão e outro conferiu o código e estas regras. Apontaram seis
defeitos nos dados convertidos e, no estudo, nove pontos a corrigir e 14 menores. Os 15 primeiros foram corrigidos; os
menores foram corrigidos ou declarados aqui. Nenhum erro de previsão tinha sido calculado.

## Perguntas

Num ponto de onde o medidor foi retirado:

1. Com que erro o melhor modelo prevê o nível 15, 30 e 60 min à frente?
2. O que vale mais, a leitura dos outros sensores ou a chuva? Nas simulações foram os sensores.
3. Escolher os vizinhos pelo caminho dos canos é melhor que pela linha reta?
4. Treinar com as quatro cidades juntas é melhor que com uma só?

O cenário é uma campanha temporária: todos os pontos são medidos por um a quatro anos e depois só alguns
continuam. O que se prevê é o nível dentro do esgoto ou do rio, não a água na rua.

## Dados

| Cidade | O que mede | Treino | Teste | Medidores | Eventos no treino | Eventos no teste |
|---|---|---|---|---:|---:|---:|
| Eastbourne, Reino Unido (Blue Heart) | esgoto | 01/07/2024 a 30/06/2025 | 01/07/2025 a 30/04/2026 | 73 | 43 | 43 |
| Fehraltorf, Suíça (UWO) | esgoto | 2019 e 2020 | 2021 | 11 | 105 | 49 |
| Odense, Dinamarca (Bellinge) | esgoto | 12/05/2015 a 31/12/2018 | 01/01/2019 a 11/10/2020 | 5 | 163 | 84 |
| Milão, Itália (ARPA Lombardia) | rios urbanos | 2019 a 2021 | 2022 a 2024 | 5 | 94 | 87 |

As fontes e licenças estão em [datasets.md](datasets.md). Ficam de fora os conjuntos em que não dá para esconder
um ponto e prevê-lo pelos outros: Luleå e Graz medem um só local; o FloodNet só publica as curvas dos eventos
acima de 10 mm, sem chuva; as passagens inferiores italianas são uma lista de ocorrências, sem série de nível.

**Preparação** (`scripts/convert_measured_levels.py`), igual nas quatro cidades:

- Passos de 15 min, em UTC. O nível no instante T é a última leitura entre T − 15 min e T; a chuva é a soma no
  mesmo intervalo. Nada é interpolado e nenhuma leitura entra num passo anterior a ela.
- Quando a fonte não diz a que lado do intervalo a chuva se refere, vale o lado mais tarde. Em Bellinge a fonte
  espalha cada 0,2 mm pelos minutos anteriores à basculada; aqui ele volta ao minuto dela. Assim a chuva nunca
  chega antes da hora.
- Códigos de falha e leituras além de 10 m são retirados. As que a fonte põe em dúvida podem servir de entrada,
  porque na hora ninguém saberia, mas nunca de alvo. O mesmo vale para uma leitura que fica igual por um dia ou
  mais: o sensor parou ou o cano está vazio.
- **Nível usual.** O zero de cada medidor é arbitrário e muda com a manutenção. Por isso tudo é medido em relação à
  mediana do próprio medidor nos 30 dias antes do evento, com ao menos 7 dias de leituras. O alvo é a subida
  acima desse nível. No ponto escondido ele só define o zero da avaliação e nunca é mostrado ao modelo.

**O que já foi visto antes destas regras**, sem calcular nenhum erro de previsão:

- Blue Heart: falhas, marcas de qualidade, chuva dos eventos e distribuição geral dos níveis do período todo;
- Bellinge: cobertura por ano, distribuição geral dos valores brutos de todos os anos e, por acidente, duas leituras
  do teste;
- Lombardia: cobertura, códigos de falha, mínimo, mediana e máximo dos arquivos de 2011 a 2024, chuva por ano;
- UWO: os níveis de 2019 e 2020; de 2021, só contagens e a chuva total;
- nas quatro, as datas dos eventos do teste, quantos têm medidores funcionando e quantas leituras a conversão retira;
- só no treino: amplitude, correlação entre medidores, atraso entre chuva e nível. No Blue Heart e em Bellinge, os
  modelos foram ajustados no treino para medir o tempo de máquina, sem olhar o erro.

## Eventos, medidores e sorteios

Tudo é definido só com o treino.

- **Chuva da cidade:** mediana dos pluviômetros com registro em 90% do treino ou mais. Um pluviômetro sem registro
  recebe a mediana dos outros.
- **Evento:** 5 mm ou mais, juntando chuvas separadas por até 12 h secas. A janela vai do primeiro passo com
  chuva até 6 h depois do último. Não entram eventos nos primeiros 7 dias da série. Um evento que cruzasse a data de
  corte seria partido nela; nenhum cruza.
- **Previsões:** a cada 30 min, para 15, 30 e 60 min à frente. No treino, o intervalo cresce até caber em 5.000
  instantes. Nenhuma chuva futura.
- **Medidores:** só entram os que cumprem tudo isto no treino:
  - leitura válida em 90% dos instantes de ao menos 75% dos eventos. Com 80%, quatro eventos em que a telemetria do
    Blue Heart inteira falhou tirariam 32 medidores;
  - o nível responde à chuva: o P99 nos eventos fica ao menos 50 mm acima do P99 com 24 h sem chuva;
  - a subida (P99 menos mediana) não é menor que a descida (mediana menos P1);
  - está ligado à rede, nas cidades que a publicam;
  - um só a cada 25 m, o mais completo.
- **Quem fica escondido.** No Blue Heart: 10 sorteios de 5, 10 e 20 sensores, em conjuntos encaixados, e
  avaliação nos que ficam escondidos mesmo com 20. Nas outras, com menos de 20 medidores: um escondido por vez,
  com todos os outros como sensores.
- **Célula principal:** 30 min à frente, com 10 sensores no Blue Heart e todos menos um nas outras.

## Entradas

| Informação | O que entra |
|---|---|
| todas as versões | hora do dia, fim de semana e o passado do próprio medidor **no treino** (média, variação e relação com os outros) |
| sensores | leitura atual, variação em 30 min e em 2 h e diferença para a média do último dia; uma leitura vale por até 1 h |
| chuva | total dos últimos 15 min a 7 dias, em dez janelas, e o total de cada pluviômetro em 1 h e 3 h |

Cada modelo é ajustado em três versões: só chuva, só sensores e os dois. A leitura do medidor escondido nunca
entra. Há duas diferenças entre os modelos. Das somas de 1 h e 3 h, o XGBoost recebe só as do pluviômetro mais
próximo. E um sensor sem leitura recebe o valor esperado pelos outros no `linear` e no `kernel`, é trocado pelo
vizinho seguinte no XGBoost e é marcado como ausente na rede.

## Candidatos

| Nome | Tipo | O que é | Variantes comparadas |
|---|---|---|---:|
| `linear` | linear | regressão ridge, uma por medidor | 18: penalidade, com ou sem a variação recente |
| `kernel` | não linear | a mesma regressão mais um núcleo gaussiano; alvo que falta no treino recebe o valor da regressão | 56 |
| `trees` | não linear | XGBoost com os cinco sensores vizinhos mais úteis | até 27: ordem dos vizinhos, profundidade, árvores |
| `trees_all` | não linear | o mesmo, treinado com as quatro cidades, com peso igual | 3 |
| `network` | não linear | rede recorrente (GRU) que lê as últimas 12 h; média corrente dos pesos e de 3 sementes | 10 durações de treino |
| `mean` | combinação | média de `linear`, `kernel`, `trees` e `network` | – |

No `trees_all` saem do treino as chuvas das outras cidades que coincidem com um evento a prever. As árvores rodam no
processador; `kernel` e `network`, no dispositivo pedido.

**Listas ampliadas em 26/12/2026, com todos os testes fechados.** A primeira rodada começou às 23h29 de 25/12 e foi
parada aos seis minutos, ainda na versão só com chuva: `kernel` e `trees` tinham escolhido valores na borda das listas.
Uma varredura em dois dos quatro blocos do treino, com poucos sorteios, mostrou onde fica o melhor de cada modelo.
Mudou, para todas as cidades e versões:

- `kernel`: largura até 8 e ruído até 100 (eram 2 e 30);
- `trees`: profundidade 3, 6 e 12, com 50 a 600 árvores (eram 3 e 6, com 150 ou 600);
- `network`: treino de 300 a 6.000 passos (era até 3.000), e a previsão usa a média corrente dos pesos. Com ela, a rede
  errou menos em 47 das 50 comparações da varredura, feitas nas quatro cidades com várias durações de treino.

O `linear` ficou igual. A rodada nova usa outra pasta e refaz tudo.

**Sem rede de grafo.** No Blue Heart seriam 14.843 poços para 73 medidores. Nas simulações, em que o
nível de todos os pontos é conhecido no treino, o ganho do grafo foi de 2% no geral e 6% na drenagem, e parte das
redes não convergiu. Aqui a rede de canos entra pela ordem dos vizinhos no `trees`.

## Escolha do modelo

- **Erro:** RMSE de cada medidor escondido no evento, dividido pelo desvio-padrão dele nos eventos do treino; média
  dos medidores e sorteios, depois dos eventos, com peso igual. Conta o par com alvo em metade dos instantes e o
  evento com metade dos pares. O erro em mm também é relatado.
- O treino é dividido em quatro blocos seguidos de eventos. Cada bloco é previsto por modelos ajustados nos
  outros três.
- **Em cada cidade e versão vence o menor erro na célula principal**, linear ou não. As variantes do `trees` são
  escolhidas só nela; as dos outros, em cada número de sensores e horizonte.
- **Modelo geral:** o de menor erro médio nas quatro cidades, na versão com sensores e chuva. A cidade com o maior
  erro pesa mais.
- Enquanto o teste de todas as cidades estiver fechado, novas variantes podem ser acrescentadas, com data e motivo
  neste arquivo, para todas as cidades e versões e numa pasta nova.
- A escolha fica em `real_data_choice.json`, commitada antes de abrir o teste. Os erros desta etapa são os menores
  entre muitas variantes e não são relatados como desempenho.

## Teste, uma única vez

Depois que o teste de uma cidade abre, nada muda em nenhuma: modelos, medidores, eventos ou cidades. Todos os
candidatos são ajustados no treino inteiro, avaliados e relatados, não só o escolhido. Duas referências: a **média do
medidor por hora do dia** nos eventos do treino, que não usa nenhuma leitura nova, e a **última leitura do próprio
medidor**, o mínimo que se teria com ele no lugar.

| Comparação | Referência | Candidato |
|---|---|---|
| valor dos sensores | melhor modelo só com chuva | melhor com os dois |
| valor da chuva | melhor modelo só com sensores | melhor com os dois |
| sensores contra chuva | melhor modelo só com chuva | melhor só com sensores |
| modelo escolhido contra o linear | `linear` | modelo escolhido |
| canos contra linha reta | `trees`, vizinhos em linha reta | `trees`, vizinhos pelos canos |
| quatro cidades contra uma | `trees` | `trees_all` |

- Mede-se a redução do erro, em %, nos mesmos eventos da célula principal. O intervalo tem 95% corrigido para seis
  comparações, ou seja, 99,2%. Sorteiam-se semanas, 50.000 vezes, semente 7. Como há de 25 a 65 semanas, as caudas
  são alargadas pela distribuição t.
- **Acrescenta:** intervalo todo acima de zero. **Acrescenta pouco:** o mesmo, com estimativa abaixo de 5%.
  **Atrapalha:** todo abaixo de zero. **Sem conclusão:** inclui zero.
- Só há conclusão geral se todas as cidades com a comparação tiverem a mesma leitura; "acrescenta" e "acrescenta
  pouco" contam como a mesma. Senão, relata-se cidade a cidade. Onde o `linear` for o escolhido, o não linear conta
  como sem ganho.
- Relata-se também em quantos sorteios, ou em quantos medidores escondidos, o candidato erra menos.
- Número de sensores, outros horizontes, erro em mm e estação do ano são descritivos.

## Medidas complementares

**Acrescentadas em 26/12/2026, com todos os testes fechados.** O usuário perguntou por outras medidas de avaliação e
respondeu "Pode incluir" às cinco abaixo. O programa (`measured_extra.py`) só tinha sido testado com dados inventados.
Quem decide o melhor modelo e as seis comparações continua sendo o RMSE; estas medidas são descritivas e todas são
relatadas, boas ou ruins. Saem das previsões de 30 min da célula principal, para todos os modelos e as duas
referências, e contam só os pares de medidor e evento que entram no erro principal.

| Medida | Como é calculada |
|---|---|
| NSE | por medidor escondido: 1 menos o erro quadrático sobre a variação do nível em torno da média dele nos eventos do teste; relatam-se os quartis |
| erro no pico | no instante em que o nível medido chega ao máximo do evento, previsto menos medido: módulo, em mm e em desvios-padrão do treino, e viés; média dos medidores, depois dos eventos |
| alerta | nível acima do P95 do próprio medidor nos eventos do treino: acertos, avisos falsos, perdidos, recall, precisão, F1 e CSI, somando todos os pares |
| ROC-AUC | por medidor, a chance de um nível acima desse limite receber previsão maior que um abaixo; depois a média |
| duração da chuva | ganho total do XGBoost por entrada, com a variante escolhida e ajuste só no treino, nas versões só com chuva e com os dois: parte da chuva, dos sensores e das outras entradas e, dentro da chuva, a de cada uma das dez janelas |

- O modelo escolhido é comparado com o `linear` na redução do erro no pico e no ganho de CSI, com intervalos de 95% por
  semanas, sem correção para várias comparações.
- O limite indica nível alto para aquele ponto, dentro do esgoto ou do rio, não água na rua.
- Os modelos são ajustados para o erro médio, e por isso tendem a prever picos baixos e a avisar pouco. O ROC-AUC não
  depende disso.
- A acurácia não é destacada: como o nível alto é raro, um modelo que nunca avisa acertaria quase sempre.
- As janelas de chuva se sobrepõem (a de 1 h contém a de 15 min), então o ganho se reparte entre elas. Ele mostra o que o
  XGBoost usou, não a causa, e não existe nos outros modelos.

**Duas medidas acrescentadas em 28/12/2026, com os testes já abertos.** O usuário perguntou se ROC e F1 tinham sido
calculados, recebeu a lista do que faltava e respondeu "Adicione para mim". As duas só descrevem: não mudam a escolha do
modelo nem as seis comparações, e são relatadas como saírem.

| Medida | Como é calculada |
|---|---|
| PR-AUC | por medidor, a precisão média (*average precision*) quando o limite de aviso desce aos poucos; depois a média dos medidores com níveis altos e não altos, como no ROC-AUC. Ao lado vai o valor de uma previsão sem informação, que é a parte de níveis altos de cada medidor |
| parte recuperada do medidor | (erro da média por hora − erro do modelo) / (erro da média por hora − erro da última leitura do próprio medidor), com o erro principal |

- A PR-AUC foi definida aqui antes de ser calculada. Ela completa o ROC-AUC, que pode parecer bom demais quando o nível alto
  é raro.
- A parte recuperada foi pensada depois de ver os erros, e os valores de 30 min já eram conhecidos quando esta nota foi escrita.
  Repetir a última leitura não é o melhor uso possível de um medidor no lugar: contra um modelo que também a usasse, a parte
  recuperada seria provavelmente menor.

## Ocorrências na comparação (26/12/2026, testes fechados)

- **A placa de vídeo reiniciou duas vezes**, às 5h26 e às 6h07, no `kernel` da Lombardia. O Windows reinicia a placa
  quando uma conta passa de 2 s, e as maiores, divididas entre processos, passavam. Só ficam salvas partes completas:
  as interrompidas foram refeitas do início, com um processo por vez na placa.
- O `kernel` de Bellinge só com sensores rodava durante a primeira queda e terminou. As variantes escolhidas foram
  recalculadas: a maior diferença foi de 1,1 × 10⁻¹¹ no erro e de 2 × 10⁻⁶ mm nas previsões.
- O teste roda com um processo por vez na placa e com `CUDA_LAUNCH_BLOCKING=1`, que envia as contas em pedaços menores
  sem mudar o que se calcula. Uma conta do tamanho do teste, feita só com dados do treino, passou assim.
- Na célula principal, algumas escolhas ficaram na borda das listas: o número de árvores, nas quatro cidades, e a rede
  com 300 passos, só com chuva, no Blue Heart e na Lombardia. As listas não foram ampliadas de novo, e esses modelos
  podem estar um pouco abaixo do que conseguiriam.

## Ordem de execução

1. Commit destas regras e do código, com os testes: nada posterior à emissão nem do medidor escondido entra.
2. `measured choose`: comparação no treino. O programa recusa rodar com regras ou código fora de commit e recusa
   reaproveitar resultado de outro código, dado, dispositivo (CPU ou GPU) ou lista de variantes.
3. `measured freeze` e commit da escolha.
4. `measured test`: abre o teste de cada cidade uma vez, com o mesmo código, dados e dispositivo da escolha. Ao abrir,
   deixa a marca `real_data_test_CIDADE.txt` nesta pasta, e com ela nada mais pode ser escolhido nem repetido.
5. Se o programa parar antes de gravar os erros, a falha é registrada aqui e corrigida sem mudar a escolha. Só então
   a marca é apagada e o teste repetido.
6. `measured report` e `measured_extra`: as seis comparações e as medidas complementares.
7. Registrar o resultado como sair, mesmo que seja negativo.

## Limites a declarar

- São quatro cidades, e em duas há só cinco medidores.
- O modelo precisa de uma campanha anterior no ponto escondido. Nada aqui vale para um ponto nunca medido, nem para os
  pontos em que o nível quase não responde à chuva.
- Prevê-se a subida acima do nível usual, não a cota da água.
- Escolher eventos de 5 mm ou mais usa o total final da chuva. O resultado vale para esses eventos, e até a versão
  só com sensores sabe que está dentro de um.
- Bombas e operação mudam o nível sem chuva, e os modelos não sabem disso.
- Supõe-se que cada leitura chega na hora. Um atraso de telemetria pioraria o resultado.
- As falhas não são aleatórias, e a rede pode mudar entre o treino e o teste.
- As perguntas 3 e 4 são respondidas só com o XGBoost. Os cinco vizinhos pelos canos e em linha reta coincidem em 79%
  no Blue Heart e 89% na UWO: "sem conclusão" não quer dizer que os canos não importam.
- `trees_all` mede se dados de outras cidades ajudam, não uma previsão possível na época: parte desse treino é
  posterior ao início do teste, e em Bellinge todo ele é.
- Na escolha, cada bloco tem treino antes e depois dele; no teste, o treino é sempre anterior.
- Os intervalos não cobrem a variação entre treinos, entre sorteios de sensores nem entre cidades.
- O artigo que descreve o Blue Heart ainda está em revisão
  ([essd-2026-569](https://doi.org/10.5194/essd-2026-569)). A chuva de Bellinge só pode ter uso não comercial.
