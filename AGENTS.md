# Repository Guidelines

## Estado do projeto e prioridade atual (02/12/2026)

A rodada limitada de ajustes terminou e a solução foi congelada. Model_04 e
Model_03 já foram avaliados uma vez, somente na superfície 2D, com a mesma
solução (Model_03 em 02/12/2026, sem reajuste após Model_04). Nenhum novo escore
externo está autorizado sem protocolo separado.
Esta atualização é documental: não inicia treino, transferência de arquivos,
publicação de dados ou merge. Consultar evidências antes de informar progresso.
Datas nos nomes das execuções identificam sua criação, não o estado atual.

### Estudos atuais (28/12/2026, ramo `feature/matched-information`)

Alvo escolhido pelo usuário: 42º IAHR World Congress, Bari, 28/06 a 02/07/2027, com resumo até 15/01/2027.
O ramo foi enviado ao GitHub em 28/12/2026, a pedido do usuário, e está no PR #49 para `develop`. Novos envios e o merge
dependem de autorização do usuário.

- **Informação pareada, em simulações: avaliada.** Regras em `docs/matched_information_protocol.md` e resultados em
  `docs/matched_information_status.md`. Usa só o treino de `ufb_all`; validação, teste, Model_03 e Model_04
  continuam fechados para esse estudo. O controle da Emenda 4 (`matched_near.py`) foi
  avaliado em 27/12: o traçado real dos canos acrescenta além da proximidade, com aviso de convergência.
- **Dados medidos em quatro cidades: avaliados em 26/12/2026.** Regras em `docs/real_data_protocol.md`, resultados em
  `docs/real_data_status.md`, conversor em `scripts/convert_measured_levels.py` e estudo em
  `src/urban_flood_stgnn/measured.py` e `measured_extra.py`. O teste das quatro já foi aberto (`docs/real_data_test_*.txt`):
  não repetir, e tratar qualquer ajuste posterior como exploratório. Nunca misturar esses dados às simulações.
  PR-AUC e parte recuperada do medidor entraram em 28/12, a pedido do usuário, só como descrição.
- **Aviso de nível alto com limite ajustado: avaliado em 28/12/2026.** Regras em `docs/alert_protocol.md`, código em
  `measured_alert.py`. Exploratório nas quatro cidades; confirmado no esgoto de Odense em 2013 a 2015, e sem conclusão em Milão.
  Os anos antigos já foram abertos (`docs/alert_confirmation_opened.txt`): não repetir.
- Tabelas e figuras do artigo do IAHR: `scripts/paper_results.py`, a partir de `paper/results`, no ambiente `urban-flood-cuda`
  (o travado não tem matplotlib). Roteiros: `docs/matched_information_run.md` e `docs/real_data_run.md`.
- Dados e execuções ficam em `C:\Users\matur\urban-flood-work` (`datasets`, `runs`), só nesta máquina. As fontes medidas
  têm cópia conferida no Google Drive (`docs/datasets.md`).
- Os programas dos dois estudos recusam rodar com regras ou código fora de commit. Não editar `src`, `scripts`,
  `configs` nem os protocolos enquanto uma execução estiver ativa.

### Localização dos dados e preservação dos resultados

- Em 30/11/2026, a base canônica está em `data/processed/ufb_all`. Ela contém
  137 eventos de duas redes: treino 84, validação 28 e teste 25. O catálogo em
  `configs/storage/ufb_all.json` fixa 140 arquivos
  e 2.827.503.482 bytes: manifesto, dois grafos e 137 eventos NPZ.
- Na retomada de 26/11 os 140 arquivos passaram por comparação de tamanho e
  SHA-256 quando estavam em `data/ufb_all`. Esse caminho é histórico. A mudança
  de pasta foi suportada sem editar checkpoints; verificar existência e hashes
  novamente se os arquivos forem movidos ou recuperados.
- `data/raw` existe, mas estava vazio na conferência de 30/11. As duas partes
  descompactadas do Model_04 estavam ali na avaliação de 26/11. Não presumir
  que os brutos continuam acessíveis, que foram apagados remotamente ou que
  existe backup completo. Model_03 não foi encontrado nessa pasta nesta revisão.
- Em 02/12/2026 a pasta `urban-flood-stgnn/data` do OneDrive institucional
  (6.378 arquivos, 82,3 GiB, `raw` e `processed`) foi copiada pelo Colab para o
  Google Drive em `urban-flood-stgnn/dataset` (pasta 1Pn1_KIw6HyW3LnlTvo2t7ZD0pITnibfy).
  A cópia conferiu tamanhos, não SHA-256. `raw/train.npz` também conferiu MD5.
  O `ufb_all` no Drive ainda não foi comparado com o catálogo SHA-256.
- No Drive, `raw/Model_03_Part_1..10` guarda os ZIPs do Model_03. O ZIP 41–50
  faltava no OneDrive e foi recuperado de objetos soltos do `.git` (hash Git e CRC
  conferidos) para `raw/Model_03_Part_5`. O nome não indica os IDs: ele contém os
  eventos 1, 22, 31, 35, 51, 62, 63, 78, 82 e 95. Dois ZIPs `train/` sem
  identificação, também recuperados do `.git`, estão em `raw/train_recuperados_git`.
  Cópias locais desses três ZIPs ficam em `Downloads/model03_recuperado`.
- Teste `zipfile.testzip` no Colab em 02/12/2026 nos 12 ZIPs Model_03 do Drive:
  `StaticFiles.zip`, `ShapeFiles.zip` e nove ZIPs dinâmicos passaram no CRC,
  somando 87 eventos distintos. `DynamicFiles61-70.zip` (2.600.730.624 bytes)
  não abre (sem diretório central, provavelmente truncado); a cópia do OneDrive
  tem o mesmo tamanho. Faltam os IDs 8, 11, 12, 47, 52, 55, 58, 60, 64 e 90,
  provavelmente os desse ZIP; o total oficial de eventos ainda não foi conferido.
  Sem nova cópia íntegra, a auditoria Model_03 trata esses eventos como
  indisponíveis, decisão registrada antes de qualquer escore.
- Resultados, relatórios e caches Model_04 continuam salvos localmente em
  `results/runs/model04_surface_transfer_20261126` e
  `results/runs/model04_audit_20261126`. Os cinco hashes de artefatos listados em
  `verification.json` foram reconferidos em 30/11 e coincidiram. Isso não equivale
  a uma nova comparação com brutos ausentes nem comprova cópia no OneDrive.
- Em 03/12/2026 os resultados Model_03 do Drive foram copiados para
  `results/runs/model03_audit_20261202` e `model03_surface_transfer_20261202`
  (98 arquivos, 4,5 GB). Os 87 NPZ conferem com `cache_binding.json` e
  `plan.json`, e o resumo reproduz a tabela Model_03.
- Backup local concluído e verificado em 04/12/2026 em
  `ufb_drive_rw2:urban-flood-stgnn_backup_local_20261204`: 1.224 arquivos de
  `results/runs` (`runs.sha256` + `runs_model03.sha256`), 58 das sete pastas de job
  em `.cache` (`jobs.sha256`) e os manifestos. O SHA-256 remoto (`rclone hashsum`)
  coincidiu com os manifestos de `results/backup_20261203/` em 1.282/1.282 arquivos.
  Cobre o estado de 03/12; arquivos criados depois (por exemplo
  `hybrid_protocol_20261204`) não estão nele. A pasta antiga
  `urban-flood-stgnn_backup_local_20261203` (client_id compartilhado, ~36 %) ficou
  incompleta e não deve ser usada. `ufb_drive_rw2` usa um client_id próprio
  (projeto Google Cloud `ufb-rclone`, app em modo de teste): o token expira em
  7 dias; renovar com `rclone config reconnect ufb_drive_rw2:`.
- Não há envio verificado desses resultados ao OneDrive. `.cache/` e
  `results/runs/` são ignorados pelo Git e podem não existir em outro checkout.
  Um commit de código não preserva automaticamente os experimentos. Conservar
  planos, seleções congeladas, checkpoints, melhores pesos, históricos, métricas,
  catálogos, vinculação do cache e proveniência antes de qualquer limpeza.

### Contrato dos dados e integridade científica

- UrbanFloodBench fornece simulações hidráulicas públicas, não observações de
  campo. `synthetic: false` diferencia a fonte da fixture de software; não
  transforma as simulações em dados observacionais.
- Profundidade é o alvo principal. `aux_weights={}` não remove as perdas padrão
  de vazão e classificação. `without_flow` remove a perda de vazão;
  `depth_only` também remove a classificação. Velocidade e volume são auxiliares
  distintos. Registrar pesos e ablações efetivos, não apenas seus nomes.
- Na base antiga, manter a profundidade operacional 2D como
  `water_level - min_elevation`, de pés para metros: profundidade máxima na célula,
  não `water_volume / area`. Datum comum é uma hipótese auditada, sem confirmação
  documental integral. Volume inicial positivo e muitos nós molhados no Model_2
  limitam a interpretação dos alertas. Ler B1 em `docs/backlog.md` antes de mudar
  alvos, unidades, referências ou limiares.
- Model_04 possui configuração oficial SI e passo de 300 segundos. Não repetir
  a conversão de pés. Seu cache compacto não é dataset canônico de grafos;
  `rain_native` conserva a unidade nativa para auditoria da forma da chuva e
  não é declarado em m/s nem usado como entrada dos previsores.
- O teste antigo já foi consultado; resultados adicionais nele são exploratórios.
  Model_04 também já foi consultado. Nenhum deles confirma de forma independente
  uma solução ajustada posteriormente a partir desses resultados.
- Não inferir a base vertical pelos mínimos de alvos externos, ajustar limiares,
  escolher sementes ou fazer fine-tuning no destino. Regras geométricas e de
  elegibilidade devem anteceder os erros. Famílias desconhecidas não podem ser
  substituídas por IDs de eventos para alegar bootstrap por tempestades.

### Experimentos concluídos e decisão congelada

- Experimento local com persistência, GRU, ST-GNN e XGBoost: cinco sementes
  `7, 19, 43, 71, 101`. ST-GNN não superou persistência em RMSE nos horizontes
  avaliados. XGBoost melhorou RMSE em 60 minutos no teste exploratório, sem ganho
  consistente de CSI. Isso não demonstra benefício de um híbrido residual.
- Diagnóstico de gradientes na validação motivou ablações. Escalas maiores das
  perdas de vazão/classificação na amostra não estabelecem prejuízo causal.
- Triagem CUDA: 18 treinos, seis variantes e sementes `7, 19, 43`, nos 28 eventos
  de validação. RMSE macro entre eventos, horizontes e sementes: persistência
  2,979 cm, ST-GNN referência 3,303 cm e melhor neural `without_flow` 3,195 cm.
  Nenhuma candidata elegível (`selected=null`); as sementes condicionais 71/101
  não foram executadas nessa triagem. Não misturar os resultados CPU e CUDA.
- A continuação limitada terminou em `results/runs/continuation_resume_20261126`:
  seis continuações de até três épocas nas sementes 7/19/43, duas reaproveitadas
  após reprodução das métricas e quatro novos treinos. A retomada levou cerca de
  51 minutos. A variante somente profundidade melhorou o RMSE geral para 2,779 cm,
  mas não cumpriu o critério de superfície.
- `frozen_selection.json` nessa pasta fixa `selected_method=linear_trend`,
  `selected_neural=null`, com persistência como comparador. Não há ST-GNN ou
  híbrido selecionado para essa avaliação externa. Não repetir a busca nem
  acrescentar sementes automaticamente. `continuation_validation_20261124`
  conserva a interrupção antiga, não o resultado final.
- Tendência linear usa apenas o histórico observado. Fases como subida, pico e
  recessão foram diagnósticos retrospectivos; rótulos que dependem do futuro
  nunca entram como preditores ou seletores operacionais.
- Camber foi usado para smoke test e experimento público segundo os relatos
  remotos. Recuperar os artefatos originais antes de chamar o resumo do chat de
  auditoria local. Não relatar job remoto ativo sem consultar seu estado.

### Model_04 avaliação concluída em 26/11/2026

Foram auditados 459 arquivos brutos, 19.660.076.391 bytes e 85 eventos completos.
São 37 séries de 493 instantes, 25 de 253 e 23 de 145, em passos de cinco minutos.
A avaliação utilizou 1.128 janelas em 8.801 células 2D. A máscara geométrica fixa
excluiu 104 elementos de área zero sem elevação mínima, IDs 8801–8904.
Não houve conflito 2D abaixo da referência por mais de 0,0001 m.

| Horizonte | Persistência RMSE cm | Tendência linear RMSE cm |
| --- | ---: | ---: |
| 15 minutos | 3,299 | 3,174 |
| 30 minutos | 5,223 | 5,263 |
| 60 minutos | 7,401 | 8,683 |

As médias dão o mesmo peso a cada evento. Tendência teve RMSE médio menor somente
em 15 minutos, sem superioridade uniforme. Não trocar a solução antes de Model_03.
Não são resultados externos do ST-GNN ou da correção residual por XGBoost.

Profundidade 1D bloqueada: 6.614.157 de 8.174.993 níveis ficaram abaixo do invert
estático. Esclarecer datum, definição ou mapeamento antes de avaliar esse grupo.
Não mascarar essas diferenças como ausência comum, truncá-las para melhorar
métricas ou produzir um agregado 1D–2D. Ver B6 em `docs/backlog.md`.
A investigação de 03/12 (`docs/drain_1d_audit.md`) descartou permutação de
colunas e erro geral dos estáticos. Ela atribui o problema a uma condição inicial
fixa abaixo do `InvertElev` do shapefile, mas a causa ainda não está confirmada.
O bloqueio continua até haver resposta dos autores ou acesso à geometria HEC-RAS.

O cache de auditoria/baselines ocupa aproximadamente 587 MB e preserva IDs,
referências estáticas e áreas. A segunda passagem verificou hashes brutos e
reproduziu todas as conversões 2D antes de escrever `cache_binding.json`.
O avaliador exigiu essa vinculação e os hashes congelados antes dos escores.
Oito testes afetados, Ruff e revisões ETL/integridade passaram nessa implementação;
isso não equivale a aprovação de CI ou da suíte inteira em todas as branches.

Nenhuma forma de chuva normalizada pelo pico e arredondada a cinco casas
coincidiu com os 137 eventos antigos. Isso não comprova famílias geradoras
independentes. Reportar **transferência espacial somente 2D em simulações**,
diferenças pontuais pareadas, sem intervalos de confiança, significância ou
validação operacional. Chuva do teste antigo foi lida para auditoria de forçantes,
não seus alvos.

### Model_03 avaliação concluída em 02/12/2026

Executada uma vez no Colab (Python 3.13.18, NumPy 2.4.6; fora do lock 3.12) com
`codex/model03-evaluation` (commit 0dbe60b). O código lê os CSVs dentro dos ZIPs
do Drive e converte pés em metros uma vez (`source_units: US`). A coorte foi fixada
antes do escore: 87 eventos legíveis; `DynamicFiles61-70.zip` ilegível (IDs 8, 11,
12, 47, 52, 55, 58, 60, 64 e 90 ausentes). Inventário de 80 arquivos com SHA-256.
Superfície: zero conflitos 2D, 13 células excluídas pela máscara, chuva uniforme,
sem eventos secos, formas repetidas ou coincidências com as chuvas antigas.
1D bloqueado: 511.754 de 4.680.975 níveis abaixo do invert (mínimo −0,0766 m).
O vínculo recalculou hashes e reproduziu as 87 conversões antes do escore.

| Horizonte | Persistência RMSE cm | Tendência linear RMSE cm | Tendência melhor |
| --- | ---: | ---: | ---: |
| 15 minutos | 1,583 | 1,298 | 79/87 eventos |
| 30 minutos | 2,695 | 2,220 | 76/87 eventos |
| 60 minutos | 4,453 | 3,856 | 71/87 eventos |

2.983 janelas, pesos iguais por evento. Ao contrário do Model_04, a tendência
teve RMSE médio menor nos três horizontes. Mesmo rótulo: transferência espacial
somente 2D em simulações, famílias desconhecidas, sem intervalos de confiança,
significância ou validação operacional; não confirma ajustes posteriores.
Protocolo e números em `docs/model03_audit.md` da branch. Caches (~87 NPZ) e
resultados ficam no Google Drive em `urban-flood-stgnn/results/model03_audit_20261202`
e `model03_surface_transfer_20261202` (96 arquivos, 4,44 GiB, SHA-256 conferido
após remontar o Drive); não há cópia local.

### Código, armazenamento e problemas operacionais

- Em 03/12/2026 todo o código está em `develop` e `main`, cada PR com CI verde:
  #13 (estudo de validação), #14 (CUDA e continuações), #21 (Model_04, inclui #23
  Model_03), #22 (armazenamento), #24 (dependências), #25 (sincronização de `main`)
  e #26 (diretrizes); #12 promoveu `develop` para `main`. As worktrees em
  `.cache/*-2026*` e as branches mergeadas, locais e remotas, foram removidas:
  continham só venvs e caches de pytest. Os protocolos ficam em
  `docs/model04_audit.md` e `docs/model03_audit.md`. #24 consolidou os bumps do dependabot no `uv.lock` (os PRs só mudavam
  `requirements.txt`), regenerou `requirements.txt`, ampliou `ipykernel` para `<8`
  e deixou mpmath 1.4.1 de fora (sympy exige `<1.4`). As regras de `develop`
  bloqueiam "Update branch" direto: sincronizar por PR. O CI roda Ruff também em
  `.claude/hooks`, `.codex/hooks` e dois scripts. Preservar mudanças existentes;
  revisar o diff antes de stage.
  Nunca incluir datasets, caches e grandes artefatos com `git add .`.
- OneDrive institucional: raiz relativa de projeto `urban-flood-stgnn`, dataset
  `data/processed/ufb_all` sob `Documents`. A conferência antiga no navegador
  encontrou os 140 nomes canônicos e tamanhos arredondados compatíveis; não
  verificou hashes remotos nem os 6.301 arquivos do inventário antigo.
  Em 02/12/2026 o link anônimo da pasta `data` ("qualquer pessoa pode editar"),
  usado na cópia pelo Colab, foi excluído; a pasta ficou só com o proprietário.
  Uma nova cópia pelo Colab exige criar outro link temporário.
- Integração rclone preparada, mas ainda sem conexão/transporte completos
  verificados. O usuário relatou autorização institucional pendente. Login no
  navegador não autentica a CLI. O usuário prefere Chrome e recusou instalar o
  conector SharePoint; não insistir nisso nem expor tokens nos logs ou no Git.
- O módulo `drive_storage` (#22) aponta para a pasta `dataset` do Google Drive
  (remote `ufb_drive`) e tem testes com um rclone falso local. Em 03/12/2026 a
  transferência real foi verificada. `pull` de `processed/ufb_all` trouxe 140/140
  arquivos (2.827.503.482 bytes) com o SHA-256 do catálogo; isso também confirma o
  `ufb_all` do Drive. O snapshot de teste foi apagado depois. `publish` de
  `model04_surface_transfer_20261126` por `ufb_drive_rw` gravou marcador com hashes
  conferidos. Os arquivos `.env` do teste ficam em `.cache/storage_test_20261203`.
- rclone 1.76.0 portátil fica em `.cache/tools/rclone-1.76.0`. `ufb_drive` é só
  leitura (`drive.readonly`). `ufb_drive_rw` (escopo `drive.file`, criado em
  03/12/2026) só enxerga o que o próprio rclone criou. Os dois usam o client_id
  compartilhado do rclone, que o aviso diz que será desativado em 2026; criar um
  client_id próprio se parar de funcionar. Tokens ficam em `%APPDATA%\rclone`.
- OneDrive armazena arquivos; o processamento precisa de uma cópia de trabalho
  local ou no Camber. Fazer por rede/evento quando possível. Não usar operações
  destrutivas de sincronização nem remover fontes sem cópia persistente verificada.
  Não baixar ou descompactar toda a edição para executar uma única etapa.
- Em 02/12 havia cerca de 101 GB livres em C:. É uma fotografia, não reserva
  garantida. Medir RAM, VRAM e disco antes de rodar. A carga de treino ainda mantém
  todos os eventos em memória; preservar as proteções de recursos.
- Em 26/11, manutenção automática do Git após commit consumiu quase 20 GB de RAM
  e interrompeu a primeira retomada. A compactação foi interrompida preservando o
  commit. Durante treinos, usar `git -c maintenance.auto=false -c gc.auto=0 commit`
  para evitar essa manutenção apenas naquele comando, sem mudar configuração global.
  Um `git fetch` simples também a disparou (cerca de 21 GB). Usar as mesmas opções
  em qualquer comando Git. Em 02/12, depois de recuperar os ZIPs únicos, `git prune`
  removeu cerca de 56 GiB de objetos soltos e temporários, e o `.git` ficou com 1,9 MB.
- Hashes congelados são dos bytes exatos. CRLF/LF em uma worktree nova pode causar
  rejeição. Conferir se a diferença é somente de fim de linha e recuperar os bytes
  originais registrados; nunca contornar a checagem ou reescrever os hashes aceitos.
- CI/CD e Codecov estão documentados em `docs/ci_cd.md` e `docs/platforms.md`.
  CARTO tem mapas dos modelos 1/2 concluídos pelo usuário; é independente do
  Camber e não condiciona o treino. Revalidar acesso/CI quando necessário.
- Hugging Face privado foi apenas recomendado, sem upload ou integração concluídos.
  Verificar licença da edição exata antes de redistribuir dados. Não presumir
  armazenamento ilimitado ou benefício gratuito sem confirmar os termos.

### Próximos passos

1. Backup local de 03/12 enviado e conferido (04/12). Resultados novos, como os do
   protocolo híbrido, precisam de manifesto e envio próprios quando terminarem.
2. Model_03 avaliado (ver seção acima). Uma cópia íntegra de
   `DynamicFiles61-70.zip` só viria da fonte oficial; reavaliar os 10 eventos
   ausentes exigiria protocolo separado, sem mudar a solução. Código já em `main`.
3. Resultados Model_03 já têm cópia local verificada (03/12).
4. Problema 1D e famílias: investigação documental feita em `docs/drain_1d_audit.md`.
   Falta enviar as perguntas aos autores ou obter a geometria HEC-RAS. Uma
   eventual avaliação 1D precisa de protocolo próprio antes dos escores.
5. Integração de armazenamento testada com remote real (03/12). Não repetir
   treino finalizado como forma de testar armazenamento.
6. Tabelas, figuras e rascunho do manuscrito consolidados em 04/12/2026
   (`scripts/consolidate_external_results.py`, `paper/`). Título revisto e
   introdução com 5 referências lidas (estado em `docs/literature.md`). Garzón 2024/2026
   lidos pelo usuário e citados (04/12); manuscrito no Overleaf, escrito para o IJCNN 2027 antes da
   mudança de alvo para o IAHR (22/12). O plano de trabalho em PDF foi produzido sem vínculo institucional; seu cronograma de
   seis meses é uma proposta, não um prazo de edital ou garantia de publicação.
7. Estudo híbrido concluído em 07/12/2026: ST-GNN + correção residual XGBoost **não
   elegível**. Na validação, RMSE geral de 2,428 cm contra 2,410 cm do XGBoost isolado
   (2,961 cm da tendência linear). O ganho do XGBoost isolado é um achado sobre o
   XGBoost, numa validação já usada; não abrir nova busca. A solução congelada continua
   `linear_trend`. Detalhes e hashes em `docs/hybrid_protocol.md`; artefatos em
   `results/runs/hybrid_cuda_20261205`, sem backup verificado.
8. Revisar e integrar alterações de código por PR para `develop` e depois `main`,
   com as verificações exigidas. Não promover artefatos ignorados como se fossem
   parte do pacote ou de uma reprodução disponível num checkout limpo.

### Evidências para a próxima sessão

| Assunto | Registro local |
| --- | --- |
| Cinco sementes | `results/runs/local_extended_cpu_20261118_5seeds/analysis_20261123/summary.md` |
| Gradientes | `results/runs/validation_diagnostics_20261123/report.md` |
| Triagem CUDA | `results/runs/validation_study_cuda_20261123/final_report_20261124.md` |
| Tendência e fases na validação | `results/runs/trend_phase_validation_20261124/relatorio_final.md` |
| Continuação concluída | `.cache/continuation_resume_job_20261126_retry/status.json` |
| Seleção congelada | `results/runs/continuation_resume_20261126/frozen_selection.json` |
| Auditoria Model_04 | `results/runs/model04_audit_20261126/audit.json`, `source_checksums.json` e `cache_binding.json` na mesma pasta |
| Resultados Model_04 | `results/runs/model04_surface_transfer_20261126/report.md` e `summary.json` |
| Model_03 protocolo e resultados | `docs/model03_audit.md`; `results/runs/model03_*_20261202` (cópia do Drive `urban-flood-stgnn/results`) |
| Problema 1D e famílias | `docs/drain_1d_audit.md`, `scripts/audit_drain_1d.py`, B6 em `docs/backlog.md` |
| Backup local | `results/backup_20261203/` (manifestos e logs) |
| Métricas e verificação | `event_metrics.json`, `paired.json`, `plan.json`, `status.json`, `verification.json` na pasta de resultados Model_04 |
| Código e protocolo Model_04 | `docs/model04_audit.md` |
| Inventários históricos | `results/runs/storage_audit_20261125/` |
| Acesso externo histórico | `results/runs/independent_data_audit_20261124/source_status.json` (anterior à aquisição Model_04) |
| Literatura verificada | `results/runs/research_literature_20261124/verificacao_e_recomendacao.md` |
| Plano de trabalho | `output/pdf/Plano_de_trabalho_previsao_de_alagamentos.pdf` |


## Project Structure & Module Organization

This repository implements urban flood nowcasting with heterogeneous drainage–surface graphs. Keep reusable code in `src/urban_flood_stgnn/`: `data.py` defines graph/event contracts and causal windows; `adapters.py` converts mapped CSVs; `models.py` contains neural models; `experiment.py` handles training, calibration, transfer, and reporting; `metrics.py` defines evaluation.

Use `tests/` for synthetic fixtures and regression tests, `configs/` for JSON experiments, `docs/` for research and dataset protocols, and `paper/` for the IEEE manuscript outline. `notebooks/` holds the dataset and results notebooks plus `figures.py` (figures from synthetic data never go to `paper/`); `scripts/` holds dataset extractors and documents entry points. `docs/backlog.md` lists deferred decisions: read it before changing a dataset definition. Keep bulk data under ignored `data/raw/` or `data/processed/`, and run outputs under `results/runs/`.

## Build, Test, and Development Commands

- `uv sync --locked --extra dev --extra trees --extra notebooks --extra geo`: install the locked CPU environment, tests, coverage, linting, XGBoost, notebooks and geographic export. Drop optional extras you do not need.
- `pip install -r requirements.txt` (or `uv pip install --index-strategy unsafe-best-match -r requirements.txt`): the same pinned libraries without `uv sync`. It includes the CPU PyTorch index. `uv.lock` is the source of truth; regenerate the file after changing dependencies with `{ printf '%s\n' "# Pinned from uv.lock (the source of truth). Python 3.12; CPU PyTorch." "# Regenerate: see 'Build, Test, and Development Commands' in AGENTS.md." "--extra-index-url https://download.pytorch.org/whl/cpu"; uv export --frozen --no-hashes --no-emit-project --no-header --extra dev --extra trees --extra notebooks --extra geo; } > requirements.txt`.
- `uv run pytest -q`: run the suite, including synthetic end-to-end experiments.
- `uv run ruff check src tests`: check imports and style.
- `uv run ruff format --check src tests`: verify formatting; omit `--check` to format.
- `uv run python -m urban_flood_stgnn synthetic`: generate software-verification data.
- `uv run python -m urban_flood_stgnn run --config configs/smoke.json`: train and evaluate a small experiment.
- `uv run python -m urban_flood_stgnn compare --baseline RUN/MODEL --candidate RUN/MODEL`: paired event differences with a storm-family bootstrap; refuses runs with different data or test events.

Python is pinned to 3.12 in `.python-version`. Keep the virtual environment outside synced folders (set `UV_PROJECT_ENVIRONMENT`). Use a new output directory for each run. Commands refuse to overwrite existing experiments. See `README.md` for import, validation, merge, and checkpoint inference commands.

## Claude Code Tooling

Recorded for this project (restart the client after installation when required).
Verify availability and authentication in the active client; installation does
not mean a plugin was used, and site login does not authenticate every MCP/CLI.
Use the tools relevant to the task instead of invoking every installed plugin:

- **Plugins** (user scope, from `claude-plugins-official`): `claude-code-setup` (automation recommender), `commit-commands` (`/commit`, `/commit-push-pr`, `/clean_gone`), and `context7` (up-to-date library docs, for example PyTorch Geometric; it needs a one-time authentication through `/mcp`).
- **MCP server**: `kaggle` (`https://www.kaggle.com/mcp`, local scope) for competition data. Accept each competition's rules on kaggle.com first; the account holder does that.
- **Hooks** (`.claude/settings.json`, scripts in `.claude/hooks/`): `guard_paths.py` blocks Write/Edit on `data/raw/`, `uv.lock` and `.env` (not `.env.example`) and on files that already exist in `results/runs/`; `ruff_edit.py` formats and lints Python files in `src/` and `tests/` after each edit. Shell commands are not intercepted, so never write into `data/raw/` from Bash either.
- **Skills** (user-invoked): `/dataset-audit <path>` audits a raw dataset before an extractor is written; `/run-experiment <config>` runs and compares an experiment with `compare`; `/orquestrar <tarefa>` coordinates the subagents below.
- **Subagents**: `research-integrity-reviewer` (leakage, splits, frozen thresholds, honest labeling) and `etl-schema-auditor` (units, datum, signs, missing values). Run the first after changes to `data.py`, `experiment.py`, `models.py` or `metrics.py`, and the second after any new extractor. `research-innovation-scout` proposes directions for the whole research project; `pipeline-implementer` writes one scoped change in an isolated worktree; `manuscript-evidence-checker` traces the manuscript to its evidence; `project-state-auditor` compares documents with branches and results. Roles, limits and Codex copies: `docs/agents.md`.
- **Codex plugins requested by the user**: Ponytail, understand-anything,
  claude-code-setup, Plugin Management and watermarks-remover. Apply them when
  relevant and report what was actually used. Consensus was used for literature
  discovery; verify claims against read primary papers. Authentication or
  subscription failures are integration issues, not evidence of a failed model.

## Coding Style & Naming Conventions

Use four spaces, 100-character lines, `snake_case` functions/modules, and `PascalCase` classes. Add type hints to public interfaces. Document tensor shapes, SI units, vertical references, and edge direction. Keep configuration explicit; never guess upstream dataset schemas.

## Testing & Research Integrity

Use pytest files named `test_*.py`. Test causal filling, event-family separation, train-only normalization, horizon alignment, missing targets, rollout, and metrics. Run affected tests and Ruff before submitting. No coverage percentage is mandated.

Seeds must change initialization, batch order, and teacher forcing; `sensor_dropout` removes a fixed sensor set per event, never per window. Compare models with `compare`, not by overlapping per-seed intervals. Literature claims need a verified DOI and a read paper; `docs/literature.md` lists candidates only. Use only information available at forecast emission. Preserve event families across networks. Calibrate and choose thresholds on validation, then freeze for testing. Synthetic fixtures verify software. Exploratory public-simulation experiments and Model_04 and Model_03 surface-only spatial transfer are complete. Confirmatory evaluation with verified independent families and field validation remain pending. Consulted domains cannot independently confirm later tuning. Label local baseline variants accurately and never invent research results.

The locked environment remains CPU-only. CUDA studies use a separately recorded
environment and feature branch (`codex/cuda-experiments`); verify the executable,
PyTorch build and actual device before launching. Do not silently replace the CPU
lock or mix CPU/CUDA runs as equivalent replications. Do not promise a hybrid
gain, independent confirmation or conference acceptance before evidence exists.

## Branching

Work on a feature branch, open a PR into `develop`, then promote `develop` into `main`
through a second PR. Never commit directly to `main`. Require the `ci` status check and
resolved review threads before merging. Run pytest and Ruff locally before each merge.
See `docs/ci_cd.md` for the workflow and repository rules.

## Commit & Pull Request Guidelines

No historical commit convention is established. Use imperative subjects such as `Add causal rainfall adapter`. PRs should explain behavior, link relevant issues, report checks, and include configurations and baseline comparisons for model changes. Record dataset provenance and licenses; exclude credentials, restricted data, and large artifacts.
