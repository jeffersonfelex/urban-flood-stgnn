# Repository Guidelines

## Estado do projeto e prioridade atual (26/11/2026)

O usuário decidiu concluir os ajustes da base atual antes de ampliar o dataset.
Retomar a partir deste estado, conferindo os arquivos de evidência abaixo. Pastas
ignoradas em `.cache/` e `results/runs/` são registros locais e podem não existir em
outro checkout. Não interpretar um plano, uma autenticação ou um status antigo
como prova de integração concluída ou de treino atualmente em execução.

Retomada local em 26/11/2026: o usuário recuperou a base em `data/ufb_all`.
Os 140 arquivos passaram na comparação de tamanho e SHA-256 com o catálogo
anterior. Esse é o caminho físico atual; `data/processed/ufb_all` nos planos
antigos permanece como proveniência. O novo executor aceita o caminho alternativo
sem mudar os dados ou editar checkpoints históricos. A retomada usa uma pasta
nova, `results/runs/continuation_resume_20261126`, com reaproveitamento verificado
das duas continuações completas e até quatro novos treinos. Consultar o estado
em `.cache/continuation_resume_job_20261126_retry/status.json` antes de informar progresso.
A integração automática OneDrive continua pendente, mas a cópia local verificada
permite essa retomada sem aguardar a autenticação do armazenamento remoto.
A primeira tentativa de retomada foi interrompida pelo limite de RAM: a
compactação automática disparada pelo commit Git consumiu quase 20 GB. Somente
essa manutenção foi interrompida, preservando o commit; a RAM disponível voltou
a cerca de 22 GiB. Ao fazer novos commits durante treinos, desativar a manutenção
automática apenas no comando (`git -c maintenance.auto=false -c gc.auto=0 commit`),
sem alterar a configuração global do usuário nem reduzir as reservas do treino.

### Base utilizada e contrato científico

- A base canônica atual é `data/processed/ufb_all`: 137 eventos de duas redes,
  divididos em 84 de treino, 28 de validação e 25 de teste. São simulações públicas
  UrbanFloodBench, não observações de campo. O campo `synthetic: false` distingue
  esses dados da fixture de software; não significa dados observacionais.
- O catálogo preparado em
  `.cache/drive-storage-20261124/configs/storage/ufb_all.json` fixa 140 arquivos e
  2.827.503.482 bytes: `manifest.json`, dois grafos e 137 eventos em `.npz`.
  Para os ajustes atuais, recuperar essa versão processada e os artefatos dos
  experimentos. Consultar os brutos se houver necessidade de revisar a conversão.
- Profundidade é o alvo principal. Vazão, classificação de inundação, velocidade
  e volume têm papéis e pesos distintos; não afirmar que todos foram removidos
  apenas porque `aux_weights` está vazio. Vazão e classificação continuam ativas
  por padrão. A variante `without_flow` remove a perda de vazão, não todas as
  tarefas auxiliares, e não equivale à variante `depth_only`.
- Manter a definição operacional 2D `water_level - min_elevation`, convertida de
  pés para metros na edição atual. Ela representa profundidade máxima na célula,
  não `water_volume / area`. O datum comum é uma hipótese auditada, ainda sem
  confirmação documental completa. O volume inicial positivo e a alta proporção
  de células molhadas no Model_2 afetam a interpretação dos alertas. Ver B1 em
  `docs/backlog.md` antes de alterar alvos, unidades ou limiares.
- O teste atual já foi consultado. Novos resultados nessa partição são
  exploratórios. Uma confirmação independente exige dados ainda intocados,
  independência de famílias e seleção congelada antes de avaliar seus alvos.

### Avanços confirmados e limites dos resultados

- O experimento local com persistência, GRU, ST-GNN e XGBoost terminou com cinco
  sementes: `7, 19, 43, 71, 101`. O ST-GNN não superou a persistência em RMSE nos
  horizontes avaliados. XGBoost melhorou RMSE em 60 minutos nessa avaliação
  exploratória, sem ganho consistente de CSI. Isso não demonstra ganho de uma
  combinação residual ST-GNN + XGBoost.
- O diagnóstico de gradientes na validação motivou as ablações. Escalas maiores
  das perdas de vazão e classificação na amostra não provam prejuízo causal.
- A triagem CUDA terminou e foi auditada: 18 treinos, seis variantes e sementes
  `7, 19, 43`, nos 28 eventos de validação. O RMSE macro médio entre eventos,
  horizontes e sementes foi 2,979 cm para persistência, 3,303 cm para o ST-GNN de
  referência e 3,195 cm para `without_flow`, a melhor variante neural da triagem.
  Nenhuma candidata passou o critério de elegibilidade (`selected=null`). As
  sementes condicionais `71/101` não foram executadas nessa triagem.
- A tendência linear foi avaliada na validação: benefício exploratório em
  15 minutos, sem superioridade estabelecida em 30/60 minutos. Fases como subida,
  pico e recessão usam o futuro apenas no diagnóstico retrospectivo; nunca como
  entrada ou regra de seleção operacional.
- A continuação curta segue incompleta. O plano previa seis continuações de até
  três épocas (`without_flow` e `depth_only`, sementes `7/19/43`). Apenas
  `continued_no_flow_seed7` e `continued_no_flow_seed19` têm saídas completas.
  O último status é `stopped_resource_reserve`, por espaço livre abaixo de 3 GiB.
  O executor usa `.cache/cuda-experiments-20261123` (`codex/cuda-experiments`),
  não a implementação mais antiga do checkout principal. Ainda não existe
  `frozen_selection.json` na pasta dessa continuação.
  Não iniciar outra busca ou mais sementes automaticamente para compensar isso.
- O Camber foi utilizado para smoke test e experimento público segundo os relatos
  da execução remota. Recuperar os relatórios originais antes de tratar o resumo
  colado no chat como auditoria local dos resultados remotos.
- A pergunta de pesquisa candidata é: a correção residual melhora a previsão de
  inundação de um ST-GNN sem chuva futura disponível, e o ganho se mantém numa rede
  nova? Continua sendo hipótese, sem ganho híbrido demonstrado. GNN + XGBoost já
  aparece na literatura do UrbanFloodBench; a combinação por si só não comprova
  originalidade nem garante aceitação em congresso.

### Armazenamento, integrações e problemas encontrados

- A cópia remota de trabalho está no OneDrive institucional, dentro de
  `Documents/urban-flood-stgnn/data`. No projeto, o caminho da base é
  `data/processed/ufb_all`. Na configuração OneDrive preparada, a raiz relativa
  do projeto é `urban-flood-stgnn`; não omitir `data/` nos caminhos do dataset.
  A ausência das antigas pastas `raw/processed` no último inventário local não
  comprova apagamento remoto; conferir a existência de cada cópia antes de usar.
- A conferência pelo navegador encontrou os 140 nomes da base canônica e tamanhos
  compatíveis com os valores arredondados da interface. Não verificou SHA-256
  remoto nem certificou os 6.301 arquivos do inventário antigo. Não declarar o
  backup integral validado ou apagar originais com base nessa conferência.
- A integração de armazenamento existe somente na branch `codex/drive-storage`,
  worktree `.cache/drive-storage-20261124`; não está integrada ao código principal.
  Há código preparado para rclone, seleção Google Drive/OneDrive, cache com
  hashes e publicação verificada em destino novo. As últimas mudanças OneDrive
  ainda não passaram pela validação necessária.
- O disco cheio interrompeu uma gravação nessa branch e deixou
  `tests/test_drive_storage.py` com zero bytes. Restaurar esse arquivo antes de
  executar os testes ou integrar a funcionalidade. Atualizar também
  `docs/drive_storage.md`, que ainda descreve somente Google Drive, e os exemplos
  de caminhos OneDrive. Não confundir os testes antigos aprovados com aprovação
  das mudanças recentes.
- O login no navegador não autentica rclone. A autorização própria ainda precisa
  ser concluída e verificada. O usuário escolheu conferir OneDrive pelo navegador
  e prefere Chrome; não insistir na instalação do conector SharePoint.
- Na conferência de 26/11/2026, C: voltou a ter cerca de 51 GB livres. O bloqueio
  anterior foi real, mas não descrever o disco como ainda cheio sem medir de novo.
  Planejar espaço para dataset, cache parcial, ambiente e resultados antes de
  retomar. A carga atual mantém todos os eventos em memória; medir RAM e VRAM.
- OneDrive serve como armazenamento; treino precisa de cópia de trabalho local ou
  no Camber. Não tratar a pasta do navegador como um caminho de disco utilizável
  pelo Python. Não usar sincronização destrutiva nem remover fontes após cópia
  sem verificar integridade e destino persistente.
- Hugging Face privado foi uma recomendação futura, sem repositório, upload ou
  integração concluídos. Não publicar dados brutos sem verificar a licença da
  edição exata. Não presumir capacidade ou benefício gratuito sem confirmação.
- CI/CD, envio de cobertura ao Codecov e exportação GeoJSON para CARTO estão
  documentados em `docs/ci_cd.md` e `docs/platforms.md`. O usuário concluiu os mapas
  dos modelos 1 e 2 no CARTO. Camber e CARTO são independentes; mapas não são
  requisito para treinar. Revalidar permissões e serviços se houver falha de acesso.

### Próximos passos, nesta ordem

1. Restaurar os testes de armazenamento, corrigir a documentação OneDrive e
   validar a integração na branch existente. Concluir a autorização do rclone
   sem colocar tokens no código, nos logs ou no Git.
2. Recuperar somente `ufb_all` para uma área de trabalho com espaço suficiente;
   comparar tamanho e SHA-256 com o catálogo fixado e validar o manifesto.
   Preservar checkpoints, `best_weights.pt`, históricos, configurações,
   proveniência e relatórios. Não baixar toda a base bruta para essa retomada.
3. Conferir os dois treinos de continuação já completos e retomar somente o
   restante do plano limitado. Não sobrescrever execuções; usar retomada
   explicitamente suportada ou novo diretório com proveniência da continuação.
   Comparar na validação, mantendo CPU e CUDA em avaliações separadas.
4. Auditar a rodada e congelar a decisão, incluindo persistência ou outro
   baseline como escolha válida se nenhuma variante neural for elegível.
   Não chamar continuação de replicação independente nem reutilizar o teste
   consultado como confirmação.
5. Se prosseguir com a hipótese residual, registrar um protocolo separado antes
   do treino. Gerar resíduos fora da amostra por famílias dentro do treino para
   ajustar o XGBoost. Comparar persistência, tendência, XGBoost isolado, ST-GNN
   isolado e híbrido com as mesmas entradas causais e orçamento declarado.
   Ajustes, normalização e calibração não usam teste ou alvos do domínio externo.
6. Só depois ampliar a base: auditar a nova edição, mapear redes e eventos,
   verificar licença, unidades, datum, duplicatas e famílias entre domínios.
   Os candidatos New Orleans/Coogee ainda não têm avaliação externa concluída;
   não atribuir esses nomes aos arquivos locais sem confirmar seu mapeamento.
   `ufb_all_v1` repete os mesmos 137 IDs e não é confirmação independente.
7. Avaliar uma vez nos dados independentes após congelar a solução e preparar
   tabelas/figuras do artigo com limitações, custos e comparações pareadas.
   Promover mudanças por PR para `develop` e depois `main`, com os checks exigidos.

Os novos dados ficam adiados por decisão do usuário. O inventário anterior
registrou 22 ZIPs (~49,1 GB); 21 índices foram legíveis e
`data/Model_03_Part_7/DynamicFiles61-70.zip` falhou na leitura. Reinspecionar antes
de concluir corrupção ou baixar novamente. A extração dos ZIPs legíveis foi
estimada em ~144,8 GB, sem o arquivo ilegível. Não estão todos descompactados nem
auditados; não houve verificação integral de CRC ou de hashes de origem dos ZIPs.
Os diretórios `data/Model_*` estão fora das regras atuais que ignoram
`data/raw/*` e `data/processed/*`; nunca usar `git add .` para incluir esses volumes.

### Evidências para a próxima sessão

| Assunto | Registro local |
| --- | --- |
| Cinco sementes e comparações | `results/runs/local_extended_cpu_20261118_5seeds/analysis_20261123/summary.md` |
| Diagnóstico de perdas | `results/runs/validation_diagnostics_20261123/report.md` |
| Triagem CUDA auditada | `results/runs/validation_study_cuda_20261123/final_report_20261124.md` e `audit_20261124.json` na mesma pasta |
| Tendência e fases | `results/runs/trend_phase_validation_20261124/relatorio_final.md` |
| Continuação incompleta | `.cache/continuation_job_20261124/status.json` e `results/runs/continuation_validation_20261124/plan.json` |
| OneDrive e novos ZIPs | `results/runs/storage_audit_20261125/` |
| Domínio independente | `results/runs/independent_data_audit_20261124/source_status.json` (anterior à chegada dos novos ZIPs) |
| Literatura e hipótese residual | `results/runs/research_literature_20261124/verificacao_e_recomendacao.md` |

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
- **Hooks** (`.claude/settings.json`, scripts in `.claude/hooks/`): `guard_paths.py` blocks Write/Edit on `data/raw/`, `uv.lock` and `.env` (not `.env.example`); `ruff_edit.py` formats and lints Python files in `src/` and `tests/` after each edit. Shell commands are not intercepted, so never write into `data/raw/` from Bash either.
- **Skills** (user-invoked): `/dataset-audit <path>` audits a raw dataset before an extractor is written; `/run-experiment <config>` runs and compares an experiment with `compare`.
- **Subagents**: `research-integrity-reviewer` (leakage, splits, frozen thresholds, honest labeling) and `etl-schema-auditor` (units, datum, signs, missing values). Run the first after changes to `data.py`, `experiment.py`, `models.py` or `metrics.py`, and the second after any new extractor.
- **Codex plugins requested by the user**: Ponytail, understand-anything,
  claude-code-setup, Plugin Management and watermarks-remover. Apply them when
  relevant and report what was actually used. Consensus was used for literature
  discovery; verify claims against read primary papers. Authentication or
  subscription failures are integration issues, not evidence of a failed model.

## Coding Style & Naming Conventions

Use four spaces, 100-character lines, `snake_case` functions/modules, and `PascalCase` classes. Add type hints to public interfaces. Document tensor shapes, SI units, vertical references, and edge direction. Keep configuration explicit; never guess upstream dataset schemas.

## Testing & Research Integrity

Use pytest files named `test_*.py`. Test causal filling, event-family separation, train-only normalization, horizon alignment, missing targets, rollout, and metrics. Run affected tests and Ruff before submitting. No coverage percentage is mandated.

Seeds must change initialization, batch order, and teacher forcing; `sensor_dropout` removes a fixed sensor set per event, never per window. Compare models with `compare`, not by overlapping per-seed intervals. Literature claims need a verified DOI and a read paper; `docs/literature.md` lists candidates only. Use only information available at forecast emission. Preserve event families across networks. Calibrate and choose thresholds on validation, then freeze for testing. Synthetic fixtures verify software. Exploratory experiments on public simulations have been completed; independent-domain and field validation remain pending. Label local baseline variants accurately and never invent research results.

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
