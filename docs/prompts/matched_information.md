# Prompt: informação pareada (IJCNN 2027)

Texto original do pedido de 22/12/2026. Para continuar em outra máquina, abra o
Claude Code na raiz do repositório, no ramo `feature/matched-information`, e envie:

> Siga docs/prompts/matched_information.md. Leia antes
> docs/matched_information_status.md: a conferência dos achados já foi feita.
> Continue da Etapa 1 (literatura e protocolo) e PARE onde o prompt manda.

Duas atualizações em relação ao texto: o ramo já existe e saiu de `develop`, que
contém `codex/sparse-sensing`; o artigo mais recente agora está em `paper/`.

---

Responda em português. Leia antes: AGENTS.md, docs/claude_science_briefing.md,
docs/sparse_sensing_protocol.md, docs/hybrid_protocol.md, src/urban_flood_stgnn/sparse.py,
hybrid.py e models.py. O artigo mais recente está em .cache/wt-ijcnn/paper, não em paper/.

OBJETIVO
Reorientar o estudo de sensores esparsos para o IJCNN 2027 (prazo 31/01/2027, 4 a 6 páginas,
duplo-cego). Nenhum treino ou escore desse estudo existe ainda; confirme isso primeiro.
Nova pergunta: "Em pontos sem sensor, quando o grafo de drenagem e superfície acrescenta algo
que um modelo sem grafo, com a mesma chuva observada e os mesmos sensores, não extrai?"
O artigo precisa se sustentar com resultado positivo ou negativo.

REGRAS
- Crie o ramo feature/matched-information a partir de codex/sparse-sensing. Commits locais
  podem; push, PR e merge só com meu OK. Use as opções de Git indicadas no AGENTS.md para
  evitar a manutenção automática.
- Não abra validação, teste, Model_03 nem Model_04. Não altere resultados existentes.
- Não calcule nenhum escore antes de o novo protocolo estar aprovado por mim e commitado.
- Não invente resultado, referência ou DOI. Resultado negativo é registrado como está.
- PARE nos pontos marcados e espere minha resposta.

ACHADOS DE UMA AUDITORIA EXTERNA (confira cada um no código e diga se discordar)
1. sparse.py: o `gru` não recebe medição nos nós ocultos, então ST-GNN x gru mistura
   "ter grafo" com "ter informação dos sensores".
2. sparse.py, neighbors(): IDW e XGBoost escolhem sensores pelo caminho no grafo. Os
   comparadores "sem grafo" usam a topologia.
3. Faltam: modelo só com chuva desde o início do evento e reconstrutor global
   (sensores -> campo inteiro).
4. docs/datasets.md: a chuva é uniforme no espaço nos 137 eventos.
5. hybrid.py, train_fixed: a fase 2 reinicia o teacher forcing em 1. Só 3 de 15 épocas treinam
   com ele em 0. Nos logs do stage1, a perda da fase 2 vai de ~0,0005 para 0,012-0,017.
   Isso afeta sobretudo o estudo com 100% dos nós medidos, que está no artigo.
6. models.py: as mensagens usam a entrada codificada, não a memória da GRU. No histórico, a
   informação anda no máximo message_layers saltos; no rollout, só pela profundidade prevista.
7. 10% e 1% dos nós são 374-450 e 38-45 sensores. Falta um caso com poucos sensores.
8. Na validação já usada, o híbrido errou ~3% menos que o XGBoost na drenagem do Model_2
   (10,62 x 10,98 cm) e mais na superfície. É exploratório: 13 eventos, sem intervalo.

ETAPA 1 - PROTOCOLO (sem treinar)
Escreva docs/matched_information_protocol.md, substituindo o anterior sem apagá-lo, com:
- Sensores k: 0, 5, 1% e 10%, encaixados, reaproveitando configs/sparse/sensors.json. O conjunto
  de 5 fica dentro do de 1%, com ao menos 1 na drenagem. Avaliar sempre nos mesmos nós, os que
  ficam ocultos em todas as coberturas.
- Erro da chuva: só na entrada, nunca nos alvos; a mesma série perturbada para todos os métodos.
  Viés lognormal SORTEADO POR EVENTO, com CV 0, 0,25 e 0,5, mais ruído por passo. Não use fator
  constante, porque o modelo aprenderia a corrigi-lo.
- Informação pareada: todos os métodos com sensores recebem chuva acumulada desde o início do
  evento, climatologia, atributos estáticos e as mesmas medições. O modelo só com chuva NÃO
  recebe o estado inicial dos nós ocultos.
- Comparadores: climatologia; IDW; só chuva; reconstrutor global (ridge ou kernel ridge
  multi-saída, e POD); XGBoost com sensores próximos; XGBoost com e sem atributos de vizinhança.
  Para distância sem grafo, procure coordenadas nos CSVs brutos ou shapefiles. Se não houver,
  declare a limitação.
- Modelo proposto: ST-GNN residual. Parte da previsão do melhor modelo simples, escolhido só no
  piloto, e aprende a correção, com a última camada iniciada em zero. Os resíduos de treino vêm
  de previsões fora da amostra, por família.
- Controles com a mesma base e o mesmo orçamento: grafo real, grafo religado preservando o grau
  e o tipo de aresta, e sem mensagens.
- Treino: teacher forcing chega a 0 cedo e não reinicia. Uma única ST-GNN por dobra e semente,
  treinada com k e erro de chuva sorteados, avaliada em todo o mapa.
- Dobras: a 0 é só piloto; a decisão usa as dobras 1-3, com as sementes 7, 19 e 43.
- Célula primária fixada antes (proposta: k=1%, CV 0,25, 30 min), com dois desfechos primários:
  (a) todos os nós ocultos das duas redes;
  (b) só os nós de drenagem ocultos do Model_2, que são ~4% da rede e somem na média geral.
  Registre que (b) veio de uma análise exploratória anterior.
- Regra para cada desfecho: o grafo ajuda se o RMSE for ao menos 5% menor que o do melhor modelo
  sem grafo e se os intervalos por família contra o grafo religado e contra "sem mensagens"
  ficarem abaixo de zero, com correção para dois testes. O resto do mapa é descritivo.
- Hipóteses bilaterais: não assuma que sensores são redundantes com chuva exata, nem que seu
  valor cresce com o erro da chuva.
- Secundário: CSI e resultados separados por drenagem/superfície e por eventos que começam
  secos/molhados.
- Literatura: liste o que preciso ler na íntegra antes de fechar o protocolo e o que derrubaria
  a novidade: He et al. 2025 (dois, J. Hydrology), Liu et al. (Water Research 308:126917),
  Zheng et al. (PubMed 41997102), Kirschstein & Sun (ICML 2024) e arXiv 2511.04556.
Passe pelo agente research-integrity-reviewer. PARE e me mostre o protocolo e suas discordâncias.

ETAPA 2 - CÓDIGO
Implemente em módulo novo, reutilizando sparse.py e sem quebrar checkpoints antigos. Testes
obrigatórios: histórico oculto e futuro não mudam nenhuma previsão; chuva perturbada nunca chega
aos alvos; todos os métodos veem a mesma informação; grafo religado preserva grau e tipo; correção
inicial igual a zero; resíduos fora da amostra. Rode pytest e Ruff.

ETAPA 3 - PILOTO BARATO (dobra 0, sem rede neural)
Verifique se data/processed/ufb_all existe e confere com o catálogo. Se não existir, não baixe:
me entregue os comandos. Rode só os modelos simples no mapa k x erro da chuva, com os dois
desfechos separados.
PARE com uma tabela, o melhor modelo simples e quanto espaço sobra para o grafo.

ETAPA 4 - REDES
Meça uma época de cada variante e projete o total. Pela medição anterior (314 s e 57 s por
época), 27 treinos dariam cerca de 26 h; confirme. Teto de 40 h. Entregue comandos PowerShell
retomáveis para eu rodar numa única máquina. PARE antes de treinar.

ETAPA 5 - ARTIGO (só depois dos resultados)
- Título provisório: "When Does Message Passing Add Information? Matched-Information Tests for
  Sparse-Sensor Urban Flood Nowcasting".
- Contribuições: (1) avaliação com informação pareada; (2) ST-GNN residual com controle de
  topologia; (3) mapa de onde o grafo ajuda ou não.
- Figura central: mapa k x erro da chuva com o método vencedor.
- Corrija em qualquer versão: usar \blindtrue; declarar que o híbrido rodou duas vezes (CPU e
  GPU); não apontar para o GitHub do grupo; declarar o uso de IA nos agradecimentos; dizer no
  resumo que os dados são simulações com chuva uniforme.
- docs/literature.md diz que os dois Garzón não foram lidos, mas o artigo os cita e afirma que
  todas as obras foram lidas. Pergunte-me antes de manter.
- Marque o que só foi lido em resumo e não alegue ineditismo.
- Atualize docs/claude_science_briefing.md e as partes desatualizadas do AGENTS.md.

PRAZOS: protocolo até 24/12, piloto até 29/12, redes até 10/01, escrita de 11 a 28/01, envio até
30/01. Se em 10/01 as redes não estiverem prontas, me avise e proponha a versão reduzida.

Comece pela Etapa 1.
