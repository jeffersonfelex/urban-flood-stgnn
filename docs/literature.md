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
