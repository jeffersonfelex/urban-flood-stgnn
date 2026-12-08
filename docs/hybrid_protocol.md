# Protocolo proposto: ST-GNN com correção residual por XGBoost

Rascunho de 04/12/2026 (item 7 dos próximos passos). **Nenhum treino foi iniciado.**
Este documento só define as regras antes de qualquer execução. Ele não muda a
solução congelada (`linear_trend`) nem os resultados já registrados. Precisa ser
aprovado e commitado antes do primeiro treino; qualquer mudança posterior
precisa ser registrada como emenda, com data e motivo, antes de ver os novos erros.

Emenda 1 (04/12/2026, antes de qualquer treino): cinco ajustes após revisão:
reuso da validação, famílias não verificadas, comparação obrigatória com o
XGBoost isolado, origem dos resíduos e teto de custo. Também corrige a contagem
de famílias.

Aprovação e preparação (04/12/2026, antes de qualquer treino do estudo):

- O usuário aprovou o protocolo com a emenda 1.
- **Ambiente:** CPU com o lock do projeto (Python 3.12.13, PyTorch 2.14.1+cpu,
  6 threads). A seleção do `depth_only` foi feita em CUDA; os 12 treinos do
  estudo rodam todos em CPU, e o artigo deve declarar essa diferença.
- **Épocas fixas, sem parada antecipada:** fase 1 sem perda de vazão
  (`ablation=none`, `flow_weight=0`) por 12 épocas, seguida de 3 épocas
  `regression_only`, nas mesmas condições da continuação (`hidden_dim=16`,
  `message_layers=1`, `batch_size=2`, `stride=24`, taxa 0,001, histórico de 60 min).
  12 é a mediana das melhores épocas da referência (11, 12 e 13). A dobra deixada
  de fora nunca escolhe época, para que os resíduos continuem fora da amostra.
- **Dobras:** `configs/hybrid/folds.json` (SHA-256
  `a0106e15afd7df73c89094e3438942431162d180af68262543434dbf3f16d729`), gerado
  por `scripts/hybrid_prepare.py folds` só com o manifesto: 47 famílias em dobras
  de 11, 12, 12 e 12 famílias, com 21 eventos cada.
- **Custo medido:** uma época na dobra 0 (63 eventos de treino, 624 janelas) levou
  117 s, avaliando os 21 eventos deixados de fora
  (`configs/hybrid/timing_fold0_20261204.json`, SHA-256
  `4a6b30798c287c576b65283335229c43e4d107542d4844def3a9454940f0c5b6`). Projeção:
  15 épocas × 12 treinos ≈ 5,8 h, abaixo do teto de 24 h. Nenhum array de
  validação ou teste foi aberto, e o escore da dobra não foi gravado.
- **Dados:** `processed/ufb_all` baixado do Drive e conferido contra
  `configs/storage/ufb_all.json` (140 arquivos, 2.827.503.482 bytes).

Emenda 2 (04/12/2026, antes de qualquer treino do estudo): detalhes de implementação
que o rascunho não fixava, gravados em `src/urban_flood_stgnn/hybrid.py`:

- **Estágios separados:** `stage1` e `stage2` abrem só arrays do treino. Antes de
  qualquer estágio, o CLI confere o hash do `folds.json` aprovado e os 140 arquivos
  do `ufb_all` contra o catálogo. Um estágio se recusa a rodar se `hybrid.py` mudou
  desde o início da execução.
- `evaluate` confere se os 12 modelos e os 6 XGBoost existem e grava seus hashes em
  `started.json` antes de abrir a validação. Depois disso, a pasta fica travada.
  Avaliar os mesmos artefatos de novo, em qualquer pasta, é desvio de protocolo. O
  teste nunca é aberto.
- **Estágio 1:** pesos finais após 12 + 3 épocas, sem escolher a melhor época. O
  teacher forcing da fase 1 cai 0,1 por época e chega a 0 na época 11, como nas
  execuções de referência de 20 épocas. A fase 2 recomeça em 1 e cai em 3 épocas,
  como na continuação. Cada dobra tem seu próprio normalizador. Na validação, a
  previsão é a média, em metros, dos 4 modelos de cada semente, truncada em 0. Nos
  resultados, esse comparador se chama `stgnn_fold_mean`: não é o checkpoint
  `depth_only` selecionado.
- **Diferença entre treino e aplicação do estágio 2:** o XGBoost aprende resíduos
  de modelos individuais fora da dobra, mas na validação recebe a média dos 4,
  que é mais suave. Não há vazamento, e o efeito tende a prejudicar o híbrido. O
  relatório deve declarar isso.
- **Atributos do estágio 2**, por nó, janela e horizonte: previsão do estágio 1 (só
  no híbrido), última profundidade observada (preenchimento causal), inclinação
  OLS do histórico de 60 min, sem truncar (a mesma reta da tendência linear), última chuva e chuva
  média do histórico, os 5 atributos estáticos do nó, tipo do nó e horizonte em
  minutos. Um único modelo cobre os três horizontes.
- **Alvos:** no híbrido, profundidade observada menos a previsão do estágio 1. No
  XGBoost isolado, profundidade observada menos a última profundidade observada.
  As duas previsões são truncadas em zero.
- **Linhas de treino do estágio 2:** 10 % dos nós de cada janela, sorteados com
  semente fixa por semente e janela. Os ~4.100 nós por janela dariam ~10 milhões de
  linhas, e a grade com validação interna ficaria acima do teto de custo.
- **Grade:** 8 combinações (profundidade 4/6, taxa 0,05/0,1, 300/600 árvores,
  subamostragem 0,8), escolhidas pelo menor RMSE médio nas 4 dobras internas,
  separadamente por semente e por modelo (híbrido e isolado).
- **Métricas:** por evento, horizonte e grupo de nós (todos, drenagem e superfície):
  RMSE, MAE, viés e CSI no limiar `flood_threshold` de cada nó. A média das sementes
  é feita dentro de cada evento, seguida da média macro por evento.
- **RMSE geral e de superfície** da regra de elegibilidade: média sobre os três
  horizontes da média macro por evento, nos grupos "todos" e "superfície".
- **Intervalos:** diferença pareada por evento, candidato menos comparador, no grupo
  "todos", com bootstrap por família (`metrics.cluster_bootstrap`, semente 7, 1.000
  repetições). "Abaixo de zero" significa limite superior do IC 95 % menor que zero.
- **Descritivo, fora da regra:** a diferença pareada entre o híbrido e o
  `stgnn_fold_mean`, que mostra o que o estágio 2 acrescenta.
- **Revisão:** o subagente de integridade revisou o código antes de qualquer
  execução. Não achou vazamento de validação, teste ou futuro. Os ajustes que ele
  pediu estão nesta emenda: cronograma do teacher forcing, inclinação sem truncar,
  trava da avaliação, conferência das entradas e testes da regra de decisão.

Emenda 3 (05/12/2026, antes de qualquer treino do estudo): troca de máquina e de
dispositivo do estágio 1. Aprovada pelo usuário no chat em 05/12/2026 ("Pode rodar"),
antes do primeiro treino. O estágio 1 também passa a imprimir uma linha por época, só
para acompanhamento.

- **Motivo:** a máquina da emenda 1 (20 núcleos, T400) está desligada. Nesta máquina
  (i5-10400F com 6 núcleos, 16 GB de RAM, Windows 10 19045), uma época da dobra 0 em
  CPU levou 607 s (`configs/hybrid/timing_fold0_20261205_gtx1050host_cpu.json`):
  15 épocas × 12 treinos ≈ 30,4 h, acima do teto de 24 h. Pela regra do teto, a
  execução em CPU aqui foi interrompida antes de começar, sem reduzir épocas nem dados.
- **Mudança:** os 12 treinos do estágio 1 rodam em CUDA, numa NVIDIA GeForce GTX 1050
  (2 GB, sm_61), com PyTorch 2.6.0+cu118 e Python 3.12.14 num ambiente separado do
  lock (`C:/Users/matur/.venvs/urban-flood-cu118`), `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  e 6 threads. Uma época da dobra 0 levou 382 s, com pico de 639 MiB de VRAM
  (`configs/hybrid/timing_fold0_20261205_gtx1050host_cuda.json`): projeção de ≈ 19,1 h
  para o estágio 1.
- **O que não muda:** dados (mesmo catálogo SHA-256), dobras, sementes, épocas,
  cronograma do teacher forcing, grade, atributos, métricas e regra de decisão. O
  estágio 2 (XGBoost) e a inferência da avaliação continuam em CPU.
- **Consistência:** os 12 treinos usam o mesmo dispositivo e o mesmo ambiente. Não
  misturar com treinos em CPU nem tratá-los como réplicas do lock CPU. Algoritmos
  determinísticos em modo de aviso não garantem identidade numérica entre backends.
  A seleção do `depth_only` também foi feita em CUDA com PyTorch 2.6.0+cu118, mas em
  outra GPU (T400). O artigo deve declarar máquina, GPU e ambiente.
- **Custo:** o estágio 2 e a avaliação não foram cronometrados. A regra das 30 h
  acumuladas vale para a execução inteira: passou disso, interromper e registrar
  como incompleta.
- **Código:** `hybrid.py` ganha `--device cpu|cuda` (padrão `cpu`, que mantém as
  emendas 1 e 2). O mesmo `--device` deve ser passado a todos os estágios, pois o
  `plan.json` trava as configurações. Só o treino do estágio 1 usa o dispositivo, e
  os pesos são salvos em CPU. Sem CUDA disponível, o comando falha em vez de cair
  para CPU. Um teste novo treina o estágio 1 em CUDA e confere os pesos salvos.

## Pergunta e hipótese

A correção residual por XGBoost reduz o erro de profundidade do ST-GNN a ponto de
superar a persistência e a tendência linear, usando só informação disponível na
emissão?

H1: na validação, o híbrido tem RMSE geral e de superfície menor que o melhor dos
dois baselines causais (persistência e tendência linear), com diferença pareada
por família abaixo de zero.

Arquiteturas parecidas já aparecem na competição UrbanFloodBench (3º lugar: GNN
heterogênea + XGBoost, com chuva futura). A combinação não é, sozinha, uma
contribuição nova. Um resultado negativo é publicável e deve ser registrado.

## Dados e o que cada partição pode confirmar

| Partição | Uso | Pode confirmar? |
|---|---|---|
| Treino antigo (84 eventos, Models 1/2) | estágio 1, resíduos fora da amostra, estágio 2 | não |
| Validação antiga (28 eventos) | elegibilidade e seleção, uma única vez | não, só seleciona; já usada para escolher `depth_only` |
| Teste antigo (25 eventos) | exploratório, já consultado | não |
| Model_04 e Model_03 | já consultados com a solução congelada | não confirmam ajuste posterior |
| Domínio novo com famílias verificadas | avaliação confirmatória | sim, se auditado antes do escore |

Sem um domínio novo, o estudo é **exploratório de desenvolvimento**, e o artigo
deve dizer isso.

### Reuso da validação

A variante `depth_only` foi escolhida por ter o menor RMSE geral na validação
(2,779 cm na continuação limitada). Usar a mesma validação para a elegibilidade
do híbrido a consulta pela segunda vez, o que favorece o candidato. Por isso a
elegibilidade é tratada como decisão de desenvolvimento, nunca como evidência de
ganho, e o artigo deve declarar esse reuso. Não há partição antiga limpa: o
teste já foi consultado.

### Famílias de tempestade

Segundo `results/runs/local_extended_cpu_20261118_5seeds/provenance.json`, os
eventos estão em 79 famílias: 47 no treino (84 eventos), 16 na validação (28) e
16 no teste (25), sem família compartilhada entre partições. A família é
definida pelo número do evento: o mesmo número nas redes 1 e 2 conta como a mesma
tempestade. **Essa regra não foi verificada contra os metadados de geração.** As
dobras e o bootstrap por família dependem dela. Se ela estiver errada, eventos
dependentes podem cair em dobras diferentes e os intervalos ficam estreitos
demais. O artigo deve declarar essa hipótese.

Antes do primeiro treino, gravar `folds.json` com a atribuição de famílias às
dobras, feita por sorteio com semente fixa (7) e balanceada pelo número de
eventos. Gravar também o hash do arquivo. Com 47 famílias, cada dobra tem cerca
de 11 a 12 famílias.

## Estágio 1: ST-GNN

- Configuração fixa: a variante `depth_only` da continuação limitada
  (`results/runs/continuation_resume_20261126`), sem nova busca de arquitetura.
- Sementes 7, 19 e 43; 71 e 101 só se o híbrido for elegível (mesma regra da
  triagem CUDA).
- Resíduos para treinar o estágio 2 vêm de **validação cruzada por família dentro
  do treino**: K = 4 dobras com famílias inteiras de tempestade (`folds.json`);
  cada dobra é prevista por um ST-GNN treinado nas outras três. Nunca usar
  resíduos dentro da amostra do próprio treino.
- Na validação, o estágio 1 é a **média das previsões dos 4 modelos das dobras**
  de cada semente. Não há treino final no treino completo. Assim, os resíduos
  usados no treino e na aplicação vêm dos mesmos modelos, e os 3 treinos finais
  deixam de ser necessários. O comparador ST-GNN isolado usa a mesma média.
- Normalização, máscaras e limiares calculados só no treino de cada dobra.

## Estágio 2: XGBoost residual

- Alvo: profundidade observada menos a previsão do estágio 1, por nó e horizonte.
- Entradas permitidas, todas conhecidas na emissão: previsão do estágio 1, último
  estado observado, inclinação do histórico (a mesma da tendência linear), chuva
  observada até a emissão, atributos estáticos do nó, tipo do nó e horizonte.
- Proibido: chuva ou estados após a emissão, rótulos de fase (subida, pico,
  recessão), ID de evento ou de família, qualquer estatística do teste ou dos
  domínios externos.
- Hiperparâmetros: grade pequena fixada aqui (profundidade 4/6, taxa
  0,05/0,1, 300/600 árvores, subamostragem 0,8), escolhida por validação cruzada
  interna nas mesmas dobras por família. A validação antiga não escolhe
  hiperparâmetros.

## Comparadores e orçamento

Mesmos eventos, horizontes (15, 30 e 60 min) e janelas:

1. persistência;
2. tendência linear (solução congelada);
3. XGBoost isolado, com as mesmas entradas menos a previsão do estágio 1;
4. ST-GNN isolado (`depth_only`);
5. híbrido.

Orçamento máximo: 12 treinos do ST-GNN (4 dobras × 3 sementes), sem treinos
finais. Registrar o tempo de parede, o hardware e o ambiente (CPU com lock ou CUDA
separado; não misturar). Não acrescentar sementes, dobras ou variantes depois de
ver a validação.

Teto de custo: antes de iniciar, medir RAM, VRAM e disco livres e cronometrar
uma época da primeira dobra. Se a projeção para os 12 treinos passar de **24 h de
parede**, parar e registrar o motivo. Não reduzir épocas nem dados para caber.
Isso exigiria uma nova emenda antes de qualquer erro de validação. Se uma
execução iniciada passar de 30 h acumuladas, interromper e registrar o resultado
como incompleto.

## Métricas e regra de decisão

- RMSE, MAE e viés de profundidade por horizonte, rede e tipo de nó; CSI nos
  limiares congelados; macro por evento.
- Diferenças pareadas candidato menos comparador com `compare` (bootstrap por
  família de tempestade); média de sementes distinta de ensemble.
- **Elegível** só se, na validação, valerem as três condições:
  1. o híbrido tem RMSE geral e de superfície menores que persistência,
     tendência linear e **XGBoost isolado**;
  2. o intervalo de 95 % da diferença pareada contra a tendência linear fica
     abaixo de zero em pelo menos dois dos três horizontes;
  3. o mesmo vale contra o XGBoost isolado.

  Sem a condição 3, um ganho poderia vir só do XGBoost com a inclinação do
  histórico, sem contribuição do ST-GNN, e não poderia ser chamado de benefício
  do híbrido.
- Se o XGBoost isolado cumprir as condições 1 e 2 e o híbrido não, registrar
  isso como achado sobre o XGBoost, não sobre o híbrido. Não abrir uma nova busca
  a partir desse resultado.
- Se não for elegível: registrar o resultado negativo e parar. Sem nova busca.
- Se for elegível: congelar pesos, hashes e escolha antes de qualquer avaliação
  confirmatória num domínio novo.

## Riscos conhecidos

- A validação tem só 16 famílias. Os intervalos por bootstrap de família serão
  largos, e a regra de dois horizontes pode falhar mesmo com ganho real pequeno.
- As famílias seguem uma regra não verificada (ver acima).
- O 1D segue bloqueado nos domínios externos; o híbrido só poderia ser avaliado
  fora deles na superfície.
- A GPU T400 de 4 GB limita lotes e tempo; medir antes de iniciar.

## Resultado (07/12/2026): híbrido não elegível

Execução única em `results/runs/hybrid_cuda_20261205` (ignorada pelo Git). Estágio 1 em
CUDA (12 treinos, 15,5 h somadas), estágio 2 em CPU (1 h 31 min) e avaliação em CPU
(cerca de 17 min). Com os trechos perdidos, o acumulado ficou em cerca de 19 h, abaixo
das 30 h.

Interrupções no estágio 1, sem mudar código, plano ou configurações: o processo
suspenso pelo operador foi encerrado durante a pausa (05/12, `seed7_fold1`) e o PC
desligou inesperadamente (06/12, `seed19_fold2`). Os dois modelos incompletos
recomeçaram do zero e os concluídos foram mantidos. Parte do estágio 1 rodou com
prioridade de processo alta.

RMSE macro por evento, horizontes e sementes, em cm (28 eventos, 16 famílias):

| Modelo | Geral | Superfície |
| --- | ---: | ---: |
| XGBoost isolado | 2,410 | 1,880 |
| Híbrido | 2,428 | 1,930 |
| ST-GNN (média das dobras) | 2,809 | 2,292 |
| Tendência linear | 2,961 | 2,141 |
| Persistência | 2,979 | 2,225 |

- O híbrido falhou nas condições 1 e 3: erro maior que o XGBoost isolado, e o intervalo
  de 95 % da diferença pareada entre os dois inclui zero nos três horizontes.
- O XGBoost isolado cumpriu as condições 1 e 2 (abaixo da tendência linear em 30 e 60
  min, não em 15 min). Pela regra, é um achado sobre o XGBoost, não sobre o híbrido.
- Nenhuma nova busca. A solução congelada continua `linear_trend`. A validação já tinha
  sido usada e as famílias seguem regra não verificada: não é evidência de ganho.

SHA-256: `decision.json` `15bc6415728ede9c2e7e6dfd4137bf9c644d8ee38595b934b5d8bf2499bff36b`; `event_metrics.json`
`2b5312c05fe711f3e437b4a026d1dc50c7ac578ab2083aed04686161bfe5e905`; `started.json` `e35b04fb74113bc48966a436359ce7f8b421532ef1ca20ec8e364f37303e49e9`.
