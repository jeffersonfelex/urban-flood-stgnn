# Matriz de literatura (candidatos)

## Verificação para o manuscrito (04/12/2026)

Só o que está marcado como lido pode sustentar afirmações em `paper/main.tex`.

| Chave BibTeX | DOI conferido | Leitura | O que o texto confirma |
|---|---|---|---|
| `lim2026urbanfloodbench` | 10.1016/j.envsoft.2026.107154 | completa (24/11, PDF oficial) | 4 redes 1D–2D; competição dá chuva futura e aquecimento; vencedor LSTM por nó; nenhum método vence todas as subtarefas |
| `acosta2026dualfloodgnn` | 10.24963/ijcai.2026/713 | métodos, resultados e ablações (24/11) | conservação local/global; condições de contorno futuras; inundação fluvial 2D |
| `burrichter2023` | 10.3390/w15091760 | completa (Chrome, 04/12) | 1D/2D Mike+, Gelsenkirchen; 60 min a cada 5 min; chuva "prevista" = medida; previsão de extravasamento como entrada; GCN melhor em RMSE/CSI; sem transferência para outras bacias |
| `bentivoglio2023` | 10.5194/hess-27-4227-2023 | resumo, introdução e métodos (~1/3 literal; resto por resumo automático) | rollout a partir do estado inicial; ruptura de dique 2D, DEMs sintéticos; generaliza a topografias não vistas; MAE 0,04 m |
| `kazadi2024` | 10.1017/eds.2024.19 | resumo, introdução e legendas | LISFLOOD-FP, Harvey/Houston, 30 m, passo 1 h; prevê com estados passados e atributos estáticos; uso de chuva futura não confirmado |
| `garzon2024`, `garzon2026` | 10.1016/j.watres.2024.122396; 10.1016/j.watres.2025.125079 | texto completo lido pelo usuário em 04/12/2026; resumos conferidos no OpenAlex | metamodelo GNN autorregressivo do SWMM (cargas nodais) com transferência a partes não vistas da rede; transferência entre duas redes holandesas exige normalização e ajuste fino |
| sem chave ainda (Chu et al., 2026) | 10.1016/j.wroa.2026.100636 (aberto, PMC13895009) | trechos do corpo do texto por extração automática, por Claude, em 23/12/2026: dados, comparação de grafos, limitações; suplemento não lido | KIGWN: SWMM, 392 nós, Pequim; entradas são chuva (30 min) e atributos fixos, sem sensores; um passo à frente; grafo da rede (R² 0,944) supera proximidade (0,885) e grafo aprendido (0,912), os três juntos 0,975; nenhum controle com a rede religada nos trechos lidos |
| sem chave ainda (Zheng et al., 2026) | 10.1016/j.watres.2026.125930 (impresso no PDF) | texto completo lido por Claude em 27/12/2026, no PDF enviado ao usuário; figuras só pelas legendas, suplemento não lido; **falta a leitura dos autores** | STGCN em duas etapas: prevê com a chuva de uma estação e corrige com poucos sensores de nível; Hangzhou, 8.316 nós, treino em 9.000 cenários SWMM divididos ao acaso; 10 min à frente; 5% a 0,1% dos nós medidos; compara três tipos de centro de tempestade × seis níveis de sensores; NSE médio acima de 0,90 com 0,1%; eventos reais: 3, com 8 sensores de entrada e 2 reservados; comparadores: a mesma rede sem o conhecimento prévio e o SWMM; sem persistência, modelo linear ou outro sem grafo, sem controle de topologia e sem quantificar incerteza (os autores declaram este último limite) |

**Zheng et al. 2026 e a nossa contribuição (27/12/2026).** Atualiza a tabela de literatura de
[matched_information_protocol.md](matched_information_protocol.md), que fica como registro do que se sabia antes.

- **Já existe:** cruzar a escassez de sensores com a complexidade da chuva. O nosso mapa de sensores × erro da chuva não
  pode ser apresentado como ideia nova. Lá varia a forma espacial da chuva; aqui, o erro da chuva medida.
- **Não aparece no texto:** quanto cada fonte acrescenta com a informação pareada, comparadores sem grafo e controle do
  traçado da rede. Isso vale para este artigo, não para a área inteira.
- **Resultado que parece contrário ao nosso:** eles relatam *recall* perto de 1 para extravasamento sob chuva real; nós
  perdemos 70% a 80% das leituras altas nos esgotos. Lá são 10 min, três eventos e uma cidade, e a classificação de todos os
  nós só pode ter o SWMM como referência, porque há 10 sensores (dedução nossa, não frase do artigo). Aqui são 30 min,
  níveis medidos e quatro cidades. O artigo completo precisa explicar essa diferença.
- O resumo do artigo diz que não exige chuva explícita, mas o método usa a série de uma estação como entrada.

Levantamento inicial feito em 23/10/2026 por busca semântica (Consensus), com DOIs
conferidos no Crossref. A classificação abaixo vem apenas dos resumos: ler o texto
completo antes de citar, comparar números ou delimitar a novidade. `garzon2026` e
`kazadi2024` já estão em `paper/references.bib`.

| Referência | Escopo segundo o resumo | Relação com este estudo |
|---|---|---|
| Garzón et al., 2024, *Water Research*, [10.1016/j.watres.2024.122396](https://doi.org/10.1016/j.watres.2024.122396) | GNN autorregressiva como metamodelo SWMM de cargas nodais; transferência para partes não vistas da rede | Baseline 1D e H3; verificar sobreposição com o dataset Tuindorp |
| Garzón et al., 2026, *Water Research*, [10.1016/j.watres.2025.125079](https://doi.org/10.1016/j.watres.2025.125079) | Componentes de GNN (camada, profundidade, janela) e transferência entre duas redes holandesas | H3: relata que transferência entre domínios exige normalização e ajuste fino |
| Zhang et al., 2024, *Water Research*, [10.1016/j.watres.2024.122142](https://doi.org/10.1016/j.watres.2024.122142) | Surrogate GNN do roteamento em drenagem com restrições de balanço e de inundação | Usa escoamento futuro como condição de contorno: emulação, não nowcasting; referência para a limitação sem conservação de massa |
| Burrichter et al., 2023, *Water*, [10.3390/w15091760](https://doi.org/10.3390/w15091760) | Previsão de alagamento pluvial treinada em simulações 1D/2D acopladas; camadas de convolução em grafo com melhor RMSE e CSI | Mais próximo de H1; ler para saber se as trocas 1D–2D são relações explícitas |
| Bentivoglio et al., 2023, *HESS*, [10.5194/hess-27-4227-2023](https://doi.org/10.5194/hess-27-4227-2023) | SWE-GNN em malha de volumes finitos; perda multipasso com currículo | Analogia entre mensagens e fluxos; comparar com o teacher forcing decrescente |
| Kazadi et al., 2024, *Environmental Data Science*, [10.1017/eds.2024.19](https://doi.org/10.1017/eds.2024.19) | FloodGNN-GRU para inundação 2D (LISFLOOD-FP, Houston) | Referência metodológica de superfície; já citada |
| Farahmand et al., 2023, *Scientific Reports*, [10.1038/s41598-023-32548-x](https://doi.org/10.1038/s41598-023-32548-x) | ASTGCN para nowcasting urbano por setor censitário, com dados de sensoriamento humano | Uso do termo nowcasting; unidade espacial e dados diferentes |
| Luo et al., 2024, *Journal of Hydrology*, [10.1016/j.jhydrol.2024.130937](https://doi.org/10.1016/j.jhydrol.2024.130937) | LSTM em grafo heterogêneo para previsão multipasso em bacia hidrográfica | Termo "grafo heterogêneo" já usado; bacia, não drenagem urbana |
| Yang et al., 2024, *Journal of Hydrology*, [10.1016/j.jhydrol.2024.131998](https://doi.org/10.1016/j.jhydrol.2024.131998) | Aprendizado profundo informado por física para inundação urbana em grade; níveis observados como condição inicial | Contexto de surrogates em grade e uso de estados observados |
| Dang et al., 2024, *Applied Soft Computing*, [10.1016/j.asoc.2023.111031](https://doi.org/10.1016/j.asoc.2023.111031) | Modelos de ML clássicos como surrogates de MIKE+ 1D–2D (Ho Chi Minh) | Baselines não espaciais sobre simulação acoplada |

## Implicações para a delimitação da novidade

- Metamodelos GNN de drenagem 1D com transferência já existem (Garzón 2024, 2026).
  A contribuição não pode ser "GNN para drenagem" nem "transferência" isoladamente.
- Trabalhos que condicionam o modelo a forçantes futuras (Zhang 2024) resolvem
  emulação. O artigo precisa separar explicitamente esse caso do nowcasting com
  chuva apenas observada, como já indica o protocolo.
- O espaço plausível é a combinação de relações 1D–2D tipadas, gates dependentes do
  estado, rollout causal e avaliação de transferência por família. Isso depende de
  confirmar, pela leitura de Burrichter 2023 e de trabalhos de 2025–2026, que essa
  combinação não foi avaliada.

## Buscas pendentes

- Grafos heterogêneos com acoplamento explícito drenagem–superfície (2024–2026).
- Publicações associadas ao UrbanFloodBench e ao UrbanFloodCast.
- GNN com restrições de conservação de massa em redes de drenagem.
- Antecedência de alerta e incerteza de chuva prevista em sistemas de alerta urbanos.
