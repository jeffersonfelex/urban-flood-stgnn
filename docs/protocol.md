# Protocolo experimental

## Pergunta e população de avaliação

Avaliar se mensagens hidráulicas tipadas e dependentes do estado melhoram previsão
e identificação de pontos críticos em eventos e redes não usados no treino. A
população inicial consiste em cenários hidráulicos simulados de datasets públicos.
Não extrapolar conclusões diretamente para sensores reais ou cidades não avaliadas.

## Entradas e causalidade

Janela histórica de 120 minutos; saídas em 15, 30, 60 e 120 minutos. Disponibilizar
somente chuva e estados até a emissão. Os estados hidráulicos simulados usados como
histórico representam uma hipótese de observabilidade, que precisa constar no artigo.

Separar famílias/eventos antes de criar janelas. Ajustar médias e desvios apenas no
treino. Profundidade e chuva ausentes usam o último valor disponível por até dois
passos, depois a média do treino; as máscaras originais são mantidas. Alvos ausentes
são excluídos da perda e das métricas. Não usar interpolação com dados futuros.

O rollout começa no último estado histórico e realimenta a profundidade prevista.
Chuva futura e sua disponibilidade ficam zeradas no espaço normalizado, indicando
ausência de informação. Esse procedimento não significa ausência física de chuva.
Teacher forcing decresce de 1 a 0 na primeira metade do treinamento e é proibido
em avaliação. Não há experimento com chuva futura conhecida nesta implementação.

## Modelos e diferenças de comparação

| Modelo | Especificação implementada |
|---|---|
| ST-GNN | Codificadores por tipo, 3 camadas de mensagens relacionais, gates dependentes do estado, GRU e cabeças de profundidade, inundação e vazão |
| Persistência | Repete última profundidade causalmente disponível; sem previsão de vazão |
| GRU | Recorrência independente por nó, com parâmetros compartilhados e atributos físicos |
| XGBoost | Um regressor por passo futuro; último valor, média, desvio, máximo, máscaras e atributos; sem vazão |
| CNN | Convoluções 2D em raster explícito e GRU; avaliação só na superfície e sem vazão |
| GNN | Média do histórico como atributos e mensagens relacionais; sem memória recorrente |
| Graph-WaveNet local | Convoluções causais dilatadas 1/2/4, gates, difusão dirigida e suporte adaptativo derivado de atributos; decoder GRU |
| DCRNN local | GRU com duas ordens de difusão nos sentidos direto/reverso |

As variantes Graph-WaveNet e DCRNN não reproduzem os repositórios originais. Em
particular, o suporte adaptativo usa atributos estáticos em lugar de embeddings
de IDs para permitir transferência. O decoder e as cabeças multitarefa são locais.
Para alegar comparação com a arquitetura original, adicionar reprodução auditada
em um experimento separado. O conjunto comum de todos os modelos é profundidade
de superfície, quando disponível; comparações 1D excluem CNN.

Configuração principal: dimensão 64, Adam com taxa 0,001, batch 8, até 100 épocas,
parada após 10 épocas sem melhora e seleção pela média do RMSE normalizado nos
horizontes da validação. Usar seeds 7, 19 e 43. `configs/benchmark.json` representa
uma configuração fixa, sem busca automática de hiperparâmetros. Se houver busca,
limitar a oito configurações por família e selecionar antes de consultar o teste.

O suporte adaptativo denso de Graph-WaveNet usa memória quadrática e é limitado
a 4096 nós por execução. Redes maiores exigem particionamento auditado, com o
mesmo domínio de avaliação para modelos comparados. Não recortar a rede silenciosamente.

A perda soma MSE de profundidade normalizada, MSE de vazão normalizada disponível
e BCE de inundação. BCE usa peso positivo calculado no batch, limitado a 100.
O balanço das tarefas e o efeito desse peso devem ser discutidos nas limitações.
Não há restrição explícita de conservação de massa.

## Calibração, seleção e cenários

Após selecionar o melhor checkpoint pela validação, ajustar regressão logística
dos scores de inundação na validação e escolher limiar por F1 em 0,05–0,95. Congelar
ambos antes do teste. Se a validação tiver só uma classe, usar prevalência constante
e registrar aviso; não interpretar a calibração como validada nesse cenário.

Experimentos obrigatórios no dataset adquirido:

1. Comparação multihorizonte, com entradas e splits comuns.
2. Remoção das relações 1D–2D (`no_coupling`).
3. Gates estáticos (`static_gates`).
4. Regressão sem cabeça de classificação treinada (`regression_only`).
5. Transferência A→B e B→A, sem ajuste e com 10% das famílias de treino destino.
6. Eventos extremos e perda de 30% dos sensores de profundidade.
7. Sensibilidade do limiar superficial: 0,05, 0,10 e 0,20 m, com configurações
   de dados e calibrações registradas separadamente.

Na transferência, normalização permanece a da origem. A validação destino só é
usada no cenário com ajuste; zero-shot usa validação origem. A fração de ajuste é
arredondada para cima por família, com quantidade efetiva registrada. Não confundir
10% dos eventos com 10% das janelas altamente correlacionadas.

No modo `sensor_dropout`, cada evento perde um conjunto fixo de sensores em todas as
janelas, sorteado por seed e identidade do evento (falha persistente, não ruído por janela).
Ele recalibra a validação para o cenário de sensores escolhido.
Uma análise adicional de robustez com calibrador fixo deve usar o mesmo checkpoint
e datasets de teste mascarados, preservando os alvos e seus manifestos originais.

## Métricas e intervalos

Relatar MAE/RMSE em metros por horizonte e por tipo de nó. Para vazão: MAE/RMSE/NSE
em m³/s e viés de volume por rollout, calculado com o passo temporal. NSE fica
indefinido quando a variância é praticamente zero. Não somar volumes de janelas
sobrepostas nem interpretar a soma de erros de arestas como balanço de massa.

Para inundação: PR-AUC (average precision), CSI, precisão, recall, F1, Brier,
FP/(TP+FP) e FP/(FP+TN). Ranking usa relevância binária de inundação e recall/NDCG
nos dez nós com maior probabilidade; quando N<10, usar todos os nós disponíveis.

Erro de pico e de instante do pico são calculados dentro de cada rollout. Alerta
positivo significa alguma probabilidade acima do limiar no horizonte máximo.
Antecedência usa a primeira emissão elegível anterior ao início observado; reportar
separadamente os inícios perdidos. Inícios já ocorridos antes do histórico disponível
não entram no denominador. Falsos alertas consecutivos são agrupados por nó e evento.

Extremos são eventos cuja chuva média espacial acumulada excede o percentil 90 dos
eventos de treino. Eventos com chuva incompleta ficam sem classificação de extremo.
Reportar número de eventos, desempenho extremo e degradação frente ao conjunto geral.

NSE por evento agrega nós e janelas; a variância espacial entre nós o infla, então
não comparar com NSE calculado por nó na literatura. CSI, precisão e recall ficam
indefinidos quando o denominador é nulo (por exemplo, evento seco sem alarmes); esses
eventos saem das médias e do bootstrap, e o número de eventos usados é reportado.

`summary.json` traz intervalos bootstrap de 95% por evento para RMSE e CSI, separadamente
por seed. Eles tratam eventos como independentes e não são testes de superioridade.
Comparações entre modelos ou ablações usam `compare`: diferenças candidato − baseline
pareadas por evento, com cada evento médio entre as seeds disponíveis, e reamostragem
de famílias de chuva inteiras, pois a mesma tempestade em redes diferentes gera eventos
dependentes. O comando também conta os eventos favoráveis ao candidato. Não há correção
para múltiplos horizontes e métricas; com poucas famílias de teste o intervalo percentil
é instável. Seeds variam inicialização, ordem dos batches e teacher forcing.

Latência é medida por emissão, após construção
dos tensores; memória reportada é o pico do processo, não memória exclusiva do modelo.

## Critério de conclusão

Aceitar o estudo com hipóteses confirmadas ou refutadas se os resultados forem
rastreáveis, os experimentos essenciais estiverem completos e as limitações
estiverem claras. Resultados sintéticos nunca substituem validação em dados públicos.
