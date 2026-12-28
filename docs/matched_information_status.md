# Informação pareada: estado em 22/12/2026

> **Atualização de 25/12/2026:** protocolo aprovado e estudo avaliado. Os resultados estão nas seções
> "Resultado principal" e "Segunda pergunta", no fim. O texto abaixo registra o estado de 22/12.
>
> **Atualização de 26/12/2026:** o teste com dados medidos em quatro cidades terminou, com
> [resultados](real_data_status.md) próprios. A Emenda 5 do [protocolo](matched_information_protocol.md) retirou o teto
> de 40 h.
>
> **Atualização de 27/12/2026:** o controle com vizinhos euclidianos (Emenda 4) terminou. Resultado na última seção.

A Etapa 1 de [prompts/matched_information.md](prompts/matched_information.md) está
**incompleta**. Os achados foram conferidos. Faltam a literatura, o protocolo e a
revisão pelo `research-integrity-reviewer`. **Nenhum escore pode ser calculado antes
da aprovação do protocolo.** Não execute `sparse_sensing_run.md`: ele roda o desenho
anterior.

## Treinos e escores

Nesta máquina não há treino nem escore do estudo de sensores esparsos. Só existe
`results/runs/sparse_timing_20261222/timing.json` (uma época por modelo, sem escore).
A máquina de casa ainda precisa ser conferida: procurar pastas `coverage_*` em
`results/runs`.

## Conferência dos achados

| # | Resultado | Observação |
|---|---|---|
| 1 | confirmado | o `gru` vê climatologia e chuva nos nós ocultos, nunca sensores; a emenda 1 do protocolo já declarava isso |
| 2 | confirmado | `neighbors()` usa Dijkstra no grafo para IDW e XGBoost |
| 3 | confirmado | todos os métodos veem só 60 min de chuva; não há reconstrutor global |
| 4 | confirmado no documento | não refeito: os brutos não estão nesta máquina |
| 5 | confirmado, com ressalva | ver abaixo |
| 6 | confirmado | no rollout, cada passo acrescenta `message_layers` saltos, mas só pela profundidade prevista |
| 7 | confirmado | na drenagem, 1% são 1 sensor no Model_1 e 2 no Model_2 |
| 8 | confirmado, com ressalva | ver abaixo |

**Achado 5.** Nos 12 treinos locais, a perda da fase 2 vai de 0,0004–0,0005 (teacher
forcing 1) para 0,012–0,017 (teacher forcing 0). As duas medem tarefas diferentes, um
passo à frente contra rollout, então a subida sozinha não prova piora do modelo. O
problema é o pouco treino em rollout: 3 de 15 épocas. No `sparse.py` o teacher forcing
só age nos nós com sensor, o que reduz o efeito nos nós ocultos.

**Achado 8.** Média dos três horizontes, em cm, na execução em CPU salva localmente:

| Rede e grupo | Híbrido | XGBoost |
|---|---:|---:|
| Model_2, drenagem | 10,58 | 10,98 |
| Model_2, superfície | 2,16 | 2,11 |
| Model_1, drenagem | 7,16 | 7,00 |
| Model_1, superfície | 1,71 | 1,68 |

O 10,62 do artigo vem da execução em GPU. O ganho **não se repete na drenagem do
Model_1**.

## Pontos para decidir no protocolo

1. **Margem de 5% no desfecho (b).** O ganho exploratório foi de 3 a 4%, com 100% dos
   nós medidos. A regra pode falhar mesmo que o efeito se repita.
2. **Poder.** As dobras 1–3 têm 30 eventos do Model_2 (11, 10 e 9), um por família.
3. **Base 1D.** `dry_bases_1d` usa o menor nível simulado em **todos** os eventos
   rotulados, inclusive validação e teste. É um deslocamento constante por nó, mas
   entra no alvo do desfecho (b). Declarar ou recalcular só com o treino.
4. **Resíduos fora da amostra.** Dentro de cada dobra externa, a base precisa de dobras
   internas por família; reaproveitar previsões que viram a dobra avaliada vaza.
5. **Dobra 0.** Ela escolhe o modelo base e depois entra no treino das dobras 1–3.
   Declarar.

## Coordenadas

Existem na superfície: `2d_nodes_static.csv` tem `position_x` e `position_y`, usados
por `scripts/export_carto.py`. Para a drenagem, falta conferir `1d_nodes_static.csv`
ou os shapefiles. O `ufb_all` não guarda coordenadas, então são necessários os brutos.

## O que levar para casa

- `data/processed` e `data/raw` estão **vazios nesta máquina**. Baixar `ufb_all` como
  na seção 2 de [sparse_sensing_run.md](sparse_sensing_run.md).
- Dos brutos, bastam os arquivos estáticos e os shapefiles dos Models 1 e 2.
- `results/runs` não vai para o Git. Os manifestos estão em `results/backup_20261203/`;
  o log de 04/12 mostra o envio ao Drive em 100%, mas a conferência dos hashes no
  destino não foi registrada.
- `hybrid.py` em `develop` aceita CUDA; `sparse.py` só foi escrito e medido em CPU.

## Atualização de 22/12/2026, na segunda máquina

- Rascunho em [matched_information_protocol.md](matched_information_protocol.md), à espera de
  aprovação. Nenhum treino ou escore foi executado.
- Nesta máquina, que guarda `hybrid_cuda_20261205`, não há pasta `coverage_*` nem `sparse_*`.
  `data/processed` e `data/raw` estão vazios.
- Achado 8 conferido em `event_metrics.json` da execução em GPU: drenagem do Model_2, 10,62
  (híbrido) contra 10,98 cm; drenagem do Model_1, 7,30 contra 7,00 cm.
- Coordenadas 1D e 2D existem nos CSVs estáticos das duas redes, na mesma projeção por rede.
- Base 1D: B3 em [backlog.md](backlog.md) já registra que usar só o treino dá as mesmas bases.
- Hashes do backup de 04/12: `AGENTS.md` registra a conferência no destino (1.282/1.282). A
  frase acima, que diz o contrário, está desatualizada.
- **Achado novo:** os nós 1D não têm chuva em `ufb_all` (`build_urbanfloodbench.py` só a mapeia
  nas células 2D) e `causal_fill` a troca pela média do treino. Vale para `sparse.py` e para o
  estudo híbrido. O XGBoost previu a drenagem sem chuva; o ST-GNN podia recebê-la da
  superfície. O ganho do achado 8 pode vir disso. Vem da leitura do código; falta confirmar nos
  NPZ, que não estão nesta máquina.
- Revisão pelo `research-integrity-reviewer` feita sobre o rascunho; as correções foram
  incorporadas, e a versão corrigida não passou por segunda revisão.
- `src/urban_flood_stgnn/matched.py` traz as partes que não dependem das decisões pendentes:
  sensores encaixados, chuva única entregue também à drenagem, erro da chuva e religação.
  Faltam os modelos simples, o ST-GNN residual, a regra de decisão e os comandos.
- Parecer externo (Claude Science) e segunda revisão do `research-integrity-reviewer`
  incorporados ao protocolo. Conferido em `event_metrics.json`: a drenagem do Model_2 tem 4,4%
  dos nós e 48% do erro quadrático do XGBoost em 30 min. O parecer citou razão de 28 vezes
  entre os erros quadráticos médios de drenagem e superfície; aqui deu 20.
- **Para o artigo:** citar a chuva ausente na drenagem como explicação concorrente e não
  atribuir à topologia o ganho no Model_2.
- **Alvo trocado para o IAHR 2027** por escolha do usuário em 22/12. Vale sobre as menções ao
  IJCNN no prompt original e no `AGENTS.md`. As regras do IJCNN (4 a 6 páginas, `\blindtrue`)
  deixam de valer. Protocolo aprovado pelo usuário em 22/12.

## Código pronto, 22/12/2026

- Etapa 2 concluída: `matched_simple.py` (métodos sem rede neural), `matched_graph.py` (ST-GNN
  residual), `matched_run.py` (etapas e regras de decisão) e testes em `test_matched_study.py`.
  Comandos em [matched_information_run.md](matched_information_run.md). **Nenhum escore calculado.**
- `ufb_all` está nesta máquina em `C:\Users\matur\urban-flood-work\datasets` e conferiu com o
  catálogo (140/140). O trecho acima que diz que os dados faltam olhava só `data/processed`.
- Conferido nos 84 eventos de treino, sem escore: 624 janelas nas dobras 1–3; chuva ausente em
  todos os nós de drenagem (confirma o achado novo); chuva uniforme nas células com profundidade;
  religação do Model_2 move de 97,5% a 100% das ligações de cada tipo.
- Três sensores caíram em células sem profundidade: Emenda 1 do protocolo, aprovada pelo usuário.
- A revisão do código achou um vazamento nas entradas de treino das redes (climatologia que incluía
  o próprio evento). Corrigido antes de qualquer treino, com teste.
- O XGBoost é o custo dominante. A projeção pode passar do teto de 40 h; se passar, `freeze` recusa
  e a decisão volta ao usuário.

## Piloto migrado para a GPU, 23/12/2026

- O piloto em CPU (`results/runs/matched_20261222`) foi parado a pedido do usuário, sem leitura de
  escore. O novo roda em `results/runs/matched_20261223_gpu`, do zero (Emenda 2 do protocolo).

## Autorização para seguir sem parada, 23/12/2026

O usuário autorizou, antes de existir a tabela do piloto: se o resultado for como esperado, passar
tudo para a GPU e continuar o treino. Depois completou: só se for bom e interessante continuar. Isso substitui as paradas depois do piloto e antes do treino.
"Como esperado" foi definido aqui, com o piloto em andamento e sem leitura de nenhum escore. As
quatro condições precisam valer:

1. o piloto termina com os 183 ajustes e nenhum RMSE ausente ou infinito no mapa;
2. na célula primária, nos desfechos (a) e (b), o melhor método sem grafo erra ao menos 10% menos
   que a `climatology`: há sinal para prever;
3. nos dois desfechos, o melhor erro cai ao menos 5% de `k` = 1% para 10%, a mesma margem exigida
   do grafo: a informação espacial ainda reduz erro, e sobra espaço para ele;
4. a projeção do projeto inteiro, com as redes medidas na GPU, fica em até 40 h.

As margens de 10% e 5% entraram depois do complemento do usuário, ainda sem leitura de escore.
Se uma falhar, nada depois do piloto roda e a decisão volta ao usuário. Cumprir as condições não é
evidência de que o grafo ajuda. Base, célula, margem e regras continuam as do protocolo.

## Resultado do piloto, 23/12/2026

Terminou às 06:11 em `results/runs/matched_20261223_gpu`: 183 ajustes, uma tentativa, nenhum valor
inválido. RMSE em 30 min na célula primária (1% de sensores, `CV` 0,25), dobra 0, em cm:

| Método | (a) todos os nós | (b) drenagem do Model_2 |
|---|---:|---:|
| `global_ridge` | 2,56 | 11,28 |
| `global_pod` | 2,90 | 13,40 |
| `xgb_graph` | 3,96 | 16,13 |
| `xgb_near` | 3,98 | 16,02 |
| `rain_only` | 7,92 | 37,81 |
| `idw` | 10,51 | 49,28 |
| `climatology` | 13,10 | 56,40 |

- **Base:** `global_ridge`. Com 10% de sensores ela cai para 2,10 e 8,93 cm.
- **Condições registradas antes:** 1 cumprida; 2 cumprida (80,4% e 80,0% abaixo da climatologia,
  mínimo 10%); 3 cumprida (quedas de 18,1% e 20,8%, mínimo 5%). A 4 depende da medição de tempo.
- **Atenção ao ler o resultado principal:** na drenagem do Model_2 o `xgb_near` piora com mais
  sensores (13,79, 16,02 e 18,85 cm com 5, 1% e 10%). Não é defeito: ele só vê os 4 mais próximos,
  que com 1% ou mais são quase todos de superfície. Só 10% a 28% dos nós de drenagem têm um sensor
  de drenagem entre os 4, contra 41% a 100% com 5 sensores. As contribuições medidas com o XGBoost
  valem para essa forma de usar sensores, não para sensores em geral. O método não foi mudado.
- É uma dobra e só escolhe a base. Não é resultado do estudo.

## Tempo medido e decisões congeladas, 23/12/2026

- Uma época na GPU: 204 s (`graph_real`), 207 s (`graph_rewired`) e 36 s (`no_messages`).
- Projeção do projeto inteiro: 35,9 h, das quais 5,7 h já gastas no piloto. Cabe no teto de 40 h, e a
  condição 4 está cumprida. O estudo continua com a autorização registrada acima.
- As 5 épocas extras somariam 5,6 h e **não cabem** no teto. Pela regra do protocolo, se alguma rede
  não convergir em 15 épocas, todas as leituras levam o aviso. Mudar isso exige emenda antes de abrir
  os escores das redes.
- `configs/matched/frozen.json` fixa base, entradas, tempos e hashes. A execução continua em
  `C:\Users\matur\urban-flood-work\runs\matched_20261223_gpu`, fora do OneDrive.

## Resultado principal, 23/12/2026

Terminou às 11:43 em `contrasts.json`: 99 ajustes nas dobras 1–3, uma tentativa, nenhum valor
inválido, 63 eventos e 36 famílias em (a), 30 e 30 em (b). Célula primária: 1% de sensores, `CV`
0,25, 30 min. Aumento relativo do RMSE do XGBoost completo quando uma fonte é retirada, com
intervalo de 99,6%:

| Fonte retirada | (a) todos os nós | (b) drenagem do Model_2 |
|---|---|---|
| Sensores | +96,4% [78,5; 116,3], acrescenta | +137,7% [104,4; 178,0], acrescenta |
| Chuva | +10,8% [2,5; 19,4], acrescenta | −7,7% [−17,4; 1,8], sem conclusão |
| Rede (atributos) | +0,6% [−0,2; 1,5], sem conclusão | +1,2% [−0,2; 2,5], sem conclusão |

Pela regra, os **sensores são a fonte que mais acrescenta** nos dois desfechos.

RMSE médio em cm:

| Método | (a) | (b) |
|---|---:|---:|
| `global_ridge` | 2,99 | 13,22 |
| `global_ridge_norain` | 3,13 | 13,82 |
| `global_pod` | 3,14 | 14,47 |
| `xgb_graph` (completo) | 4,14 | 16,67 |
| `xgb_near` | 4,16 | 16,87 |
| `xgb_near_norain_net` | 4,59 | 15,39 |
| `xgb_near_norain` | 4,61 | 15,49 |
| `rain_only_net` | 8,13 | 39,62 |
| `rain_only` | 8,20 | 39,69 |
| `idw` | 10,82 | 52,72 |
| `climatology` | 13,72 | 62,70 |

**Conferência.** As seis contribuições foram refeitas a partir dos arquivos de escore, com outro
código e outro sorteio de reamostras: estimativas iguais e limites com diferença de até 0,5 ponto.
Todos os métodos têm os mesmos eventos, e nenhuma família cruza dobras.

**Limites que precisam ir para o artigo:**

- **A contribuição da chuva em (a) vem de uma semente.** Por semente (7, 19 e 43): −3,4%, +33,0% e
  −1,1%. Quase tudo está na superfície do Model_1 com a semente 19, em que o erro sem chuva sobe de
  3,94 para 6,87 cm; nas outras duas a mudança ali é de 2% a 3%. O `global_ridge` repete o padrão
  (+0,6%, +11,5% e +0,9%). O intervalo só cobre a variação entre famílias, como o protocolo já
  declara, e não a do sorteio de sensores. A leitura "acrescenta" segue a regra, mas não sustenta uma
  afirmação geral. Que a chuva compense um sorteio ruim de sensores é hipótese, com um só caso.
- Os sensores acrescentam nas três dobras (87% a 102% em (a)), nas três sementes (65% a 129%) e em
  todos os 63 eventos.
- O XGBoost não é o melhor método: erra 39% mais que o `global_ridge` em (a) e 26% mais em (b). As
  contribuições valem para ele, que só usa os 4 sensores mais próximos.
- "Rede" aqui são atributos dados ao XGBoost. O resultado não responde se as mensagens do ST-GNN
  ajudam.
- Os recortes por semente, dobra e rede são descritivos, feitos depois de ver o resultado.

Barra da segunda pergunta: a condição 1 exige que `graph_real` erre ao menos 5% menos que o melhor
método sem grafo, hoje o `global_ridge`: até 2,84 cm em (a) e 12,56 cm em (b), com intervalo acima
de zero. O treino das 27 redes começou às 11:43.

## Convergência das redes, 24/12/2026

As 27 redes terminaram as 15 épocas às 5h20 de 24/12 (13,4 h de épocas). O treino foi pausado a pedido do
usuário das 22h39 às 2h03 e retomou da última época salva, a 7 de `graph_real`, dobra 3, semente 19. Esta
leitura usa só a perda de treino (`networks/convergence.json`); nenhum escore de rede foi aberto.

- **Pela regra do protocolo, 13 das 27 não convergiram**, com mudança de −5,7% a +11,4%: as três variantes
  da dobra 2 (sementes 19 e 43) e da dobra 3 (sementes 7 e 43), e `no_messages` da dobra 3 com semente 19.
  As 5 épocas extras não cabem no teto congelado, então todas as leituras do grafo levam o aviso.
- **A causa principal é o sorteio dos lotes, não a rede.** Nesses casos a perda da base sem correção, nos
  mesmos lotes, mudou de −4,6% a +13,7%. As três variantes sobem e descem juntas (correlação de 0,995 ou
  mais entre as mudanças de uma época para outra). A regra compara épocas com lotes de dificuldade
  diferente e não desconta isso. É um defeito da regra, que só apareceu no treino.
- **Descontar a base não elimina o aviso.** Na razão perda da rede / perda da base nos mesmos lotes, 22 das
  27 mudam no máximo 2%. As outras cinco ainda caíam de 2,0% a 2,5%: `graph_real` e `graph_rewired` da
  dobra 1 com semente 43 e as três variantes da dobra 3 com semente 7. Esta conta é descritiva: a regra não
  foi trocada.
- Na época 15 essa razão fica entre 0,920 e 0,979, ou seja, 2% a 8% menos erro quadrático que a base no
  treino. A média das épocas 13 a 15 é 0,952 em `graph_real`, 0,958 em `graph_rewired` e 0,957 em
  `no_messages`. Um resultado sem ganho deve ser escrito como "não ajudou com 15 épocas".
- **Decisão do usuário, 23/12/2026**, antes de abrir qualquer escore das redes e com 16 delas prontas (4 fora
  da regra): a regra de convergência fica como está, sem emenda e sem épocas extras, e todas as leituras do
  grafo levam o aviso. A avaliação está autorizada assim que o treino e o mapa terminarem.

## Segunda pergunta: resultado do grafo, 25/12/2026

O mapa (450 ajustes) terminou às 23h48 de 24/12 e a avaliação das 27 redes, à 1h09 de 25/12, cada um sem
erro. Resultado em `decision.json`, com o código do commit `7d63910`. Célula primária: 1% de sensores, `CV`
0,25, 30 min. O melhor método sem grafo nas dobras de decisão é o `global_ridge`, nos dois desfechos.
Intervalos de 97,5% por família.

| | (a) todos os nós | (b) drenagem do Model_2 |
|---|---|---|
| `graph_real`, RMSE em cm | 2,93 | 12,44 |
| `graph_rewired` | 2,94 | 12,63 |
| `no_messages` | 2,96 | 12,80 |
| `global_ridge` | 2,99 | 13,22 |
| Redução contra o `global_ridge` | 2,1% [1,2; 3,0] | 5,9% [4,0; 7,8] |
| Diferença contra `graph_rewired`, cm | −0,016 [−0,026; −0,004] | −0,19 [−0,26; −0,12] |
| Diferença contra `no_messages`, cm | −0,031 [−0,049; −0,015] | −0,36 [−0,53; −0,22] |
| **Leitura pela regra** | **ganho pequeno** (não conta como ajuda) | **regra cumprida, controle não convergido** |

**"O grafo ajuda" não é declarado em nenhum dos dois desfechos.** Em (b) as três condições passaram, mas 13
das 27 redes, entre elas controles, não convergiram pela regra. O aviso vale também para (a). Não convergidas:
as três variantes da dobra 2 (sementes 19 e 43) e da dobra 3 (sementes 7 e 43), e `no_messages` da dobra 3
com semente 19.

**Conferência.** Tudo foi refeito a partir dos arquivos de escore, com outro código, outro sorteio e 40.000
reamostras: estimativas iguais e limites com diferença de até 0,03 ponto percentual. A base avaliada junto com as redes
repete o `global_ridge` com diferença máxima de 2×10⁻¹⁰ m. Não há escore repetido ou inválido, e nenhuma
família cruza dobras.

**De onde vem o ganho de 5,9% em (b)** (descritivo):

- A rede sem mensagens já erra 3,2% menos que o `global_ridge`. As mensagens tiram mais 2,8% do erro que sobra,
  e as ligações reais, só **1,5%** (0,19 cm) em relação às religadas. Mais da metade do ganho não depende
  das mensagens.
- Contra a rede religada, `graph_real` ganha em 26 de 30 eventos, mas a vantagem se concentra na
  semente 7: 3,4%, 0,6% e 0,5% nas sementes 7, 19 e 43. Em 2 das 9 combinações de dobra e semente ela é
  negativa. O intervalo só cobre a variação entre famílias, não a de treinos e sorteios de sensores.
- Contra o `global_ridge`, o ganho aparece nas nove combinações (1,7% a 9,1%), mas a média passa de 5% só
  nas dobras 2 e 3 (6,1% e 7,2%; na dobra 1, 4,9%) e nas sementes 7 e 19 (8,5% e 5,3%; na 43, 4,1%).
- Nas quatro combinações em que as três variantes convergiram, os ganhos são de 6,4%, 1,8% e 3,0% contra
  `global_ridge`, `graph_rewired` e `no_messages`. Nas outras cinco, 6,0%, 1,4% e 2,0%. O recorte não sugere
  que a falta de convergência tenha criado o ganho, mas não substitui a regra.

**Onde o ganho não aparece** (descritivo, 30 min):

- Fora da drenagem do Model_2 a mudança contra o `global_ridge` fica entre −0,5% e +0,4% (drenagem do Model_1 e
  superfície das duas redes).
- No mapa, a rede só supera com folga o melhor método sem grafo com 1% de sensores. A tabela traz a redução do
  RMSE com `CV` 0 / 0,25 / 0,5; negativo quer dizer que a rede erra mais.

| Sensores | (a) | (b) | Melhor sem grafo |
|---|---|---|---|
| 0 | −12,5 / −10,2 / −8,5% | −18,5 / −11,5 / −6,1% | `rain_only` |
| 5 | −9,4 / −11,9 / −13,7% | −41,1 / −49,4 / −54,6% | `xgb_near` |
| 1% | +2,0 / +2,1 / +1,8% | +6,3 / +5,9 / +5,4% | `global_ridge` |
| 10% | +0,1 / −0,1 / −0,4% | +0,9 / +0,4 / −0,2% | `global_ridge` |

- Com 0 ou 5 sensores a rede parte de uma base fraca: a base foi escolhida no piloto para 1% e vale para o mapa
  todo. A célula primária também recebeu metade do treino. As outras células não provam que o grafo não
  ajuda ali; mostram que esta rede não serve para elas.
- Em 15 e 60 min o ganho em (b) é de 5,1% e 4,2%.

**O que pode ser escrito:** com 1% de sensores, a correção por rede reduz em 5,9% o erro do melhor método sem
grafo na drenagem do Model_2; a parte ligada à vizinhança real é de cerca de 1,5%, e os controles não convergiram pela
regra. Não se atribui ganho à hidráulica: a religação também destrói a proximidade espacial. O controle opcional
com vizinhos euclidianos (9 treinos) exigiria emenda antes de rodar e cerca de 8 h de GPU. Foi feito em 27/12; ver a
última seção.

SHA-256: `decision.json` `abb0eb429bf61d87382a943659803f1886b4b6fb91db2eb14fc4c8a12317e1cb`,
`contrasts.json` `6015e7abdf971a77d904fd7d3e5ef7cea46d548175dc5d4adfdc75dd67e12727`,
`map_description.json` `5620673db788b9128fd5d91303167ee32a90f8ee32d7408aee002aff2bd7693f`. A pasta da execução
(1,2 GB) existe só neste computador, sem backup.

## Mapa completo, 25/12/2026

Só descrição: sem intervalo e sem decisão. Horizonte de 30 min. A figura central é `paper/figures/matched_map.pdf`,
gerada por `scripts/matched_map.py`, que confere a célula primária com `decision.json`. Cada célula mostra o
menor RMSE médio entre os métodos que recebem todas as fontes e, entre parênteses, a diferença para o melhor
método de outra família. Diferença menor que 1% aparece como empate. Os controles `graph_rewired` e `no_messages`
e as versões sem chuva ficam fora.

- 0 e 5 sensores: o XGBoost erra menos nos dois desfechos (6% a 35% menos que a segunda família).
- 1%: a rede erra menos, por 2% em (a) e 5% a 6% em (b).
- 10%: empate entre a rede e o `global_ridge`.

**Contribuição de cada fonte no XGBoost completo**, aumento do RMSE ao retirá-la, com `CV` 0 / 0,25 / 0,5:

| Desfecho | Sensores | Sem os sensores | Sem a chuva | Sem os atributos da rede |
|---|---|---|---|---|
| (a) | 5 | +55 / +84 / +113% | +27 / +24 / +20% | +1,0 / +0,9 / +0,8% |
| (a) | 1% | +63 / +96 / +132% | +12 / +11 / +10% | +0,9 / +0,6 / +0,8% |
| (a) | 10% | +68 / +102 / +135% | +6 / +4 / +1% | +1,1 / +1,6 / +1,3% |
| (b) | 5 | +103 / +159 / +211% | −7 / −2 / −2% | +0,1 / +1,1 / +0,1% |
| (b) | 1% | +87 / +138 / +187% | −12 / −8 / −7% | +1,1 / +1,2 / +0,6% |
| (b) | 10% | +72 / +106 / +141% | −7 / −8 / −10% | −0,3 / +0,4 / +0,2% |

- Os sensores são a fonte que mais acrescenta nas 18 combinações.
- Em (a), a chuva perde valor quando há mais sensores e quando ela é mais imprecisa. Com 10%, o
  `global_ridge` sem chuva erra 0,5% a 1,2% menos que com chuva.
- Em (b), retirar a chuva do XGBoost reduz o erro em todas as células.
- Em (b), o XGBoost piora com mais sensores: 15,3, 16,7 e 19,3 cm com 5, 1% e 10% (`CV` 0,25). Hipótese, não
  testada: ele só vê os 4 sensores mais próximos, e com mais sensores de superfície o de drenagem sai dessa lista.
- O `global_ridge` não é sempre linear: a versão com kernel RBF foi escolhida em 3 das 9 combinações de dobra e
  semente no Model_2 e em 1 das 9 no Model_1.

## Controle com vizinhos euclidianos (Emenda 4), 27/12/2026

As 9 redes terminaram às 22h39 de 27/12 (7,8 h de épocas, com uma pausa a pedido do usuário) e a avaliação, às
22h44, sem erro. Resultado em `near/near.json`, com o código do commit `2fe41d1`. Célula primária: 1% de sensores,
`CV` 0,25, 30 min. Intervalos de 97,5% por família.

| | (a) todos os nós, só descrição | (b) drenagem do Model_2 |
|---|---|---|
| `graph_real`, RMSE em cm | 2,93 | 12,44 |
| `graph_near` | 2,94 | 12,62 |
| `graph_rewired` | 2,94 | 12,63 |
| `no_messages` | 2,96 | 12,80 |
| `graph_real` − `graph_near`, cm | −0,019 [−0,027; −0,010] | −0,188 [−0,252; −0,134] |
| `graph_near` − `graph_rewired`, cm | +0,003 [−0,009; +0,015] | −0,003 [−0,100; +0,093] |

**Leitura pela regra, em (b): 1, o traçado real acrescenta além da proximidade, com o aviso de convergência.** Trocar
os canos reais por ligações entre poços próximos aumenta o erro em 0,19 cm. Isso é 1,5% do erro e cerca de um quarto
dos 0,78 cm ganhos contra o `global_ridge`. Não apareceu diferença entre ligar poços próximos e religar ao acaso.

**A leitura da segunda pergunta não muda:** "o grafo ajuda" continua sem ser declarado.

**Conferência.** Refeito a partir dos arquivos de escore, com outro código, outro sorteio e 40.000 reamostras:
estimativas iguais e limites com diferença de até 0,002 cm. Não há escore repetido ou inválido, e nenhuma família cruza
dobras. A perda da base é idêntica nas quatro variantes em todas as épocas, o que confirma os mesmos lotes.
`decision.json`, `contrasts.json` e `map_description.json` mantêm os hashes já registrados.

**Quanto o resultado se sustenta** (descritivo, (b)):

- `graph_real` erra menos em 29 de 30 eventos e em 8 das 9 combinações de dobra e semente.
- Por semente (7, 19 e 43): 2,3%, 1,7% e 0,6%. Por dobra: 1,7%, 1,1% e 1,6%. É mais uniforme que a comparação com
  `graph_rewired`, mas a semente 43 quase não mostra efeito.
- Nas quatro combinações em que as duas redes convergiram, 1,8%; nas outras cinco, 1,1%.

**Limites:**

- Pela regra, 5 das 9 redes novas não convergiram: dobra 2 (sementes 19 e 43) e dobra 3 (as três). Com as 27 anteriores,
  são 18 de 36.
- O intervalo cobre a variação entre famílias, não a de treinos e sorteios de sensores, que são só três.
- As ligações trocadas (41% dos canos do Model_2) recebem os atributos de outro cano. O controle não separa o efeito do
  traçado do efeito de perder o atributo certo.
- A emenda foi escrita depois de ver o resultado da segunda pergunta. É uma rede só, em simulações, e o efeito fica abaixo
  da margem de 5% usada no estudo.

**O que pode ser escrito:** na drenagem do Model_2, cerca de um quarto do ganho de 5,9% desaparece quando os canos reais
são trocados por ligações entre poços próximos. Não se atribui nada à hidráulica além do traçado.

SHA-256: `near/near.json` `f964205b41f19bbc4a6be9a399ab0244a40a9d1f5d00dc57aa4ba5a34e8d0141`,
`near/networks/convergence.json` `e048e6ec14c12b447e16fe25fd0e3d14b89b8590d7511e78cc095e330a1bae8e`. A pasta da execução tem agora
2,2 GB e continua só neste computador, sem backup.
