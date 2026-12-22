# Estrutura multiagente

Agentes do Claude Code para conduzir a pesquisa como um todo: direção científica, dados, código,
resultados e publicação. Eles apoiam o trabalho; as decisões científicas são dos autores.

## Papéis

| Papel | Função | Edita? |
| --- | --- | --- |
| Coordenador (sessão principal) | Divide a tarefa, confere os relatórios e integra | sim |
| `research-innovation-scout` | Lacunas, inovações e próximos rumos de todo o projeto | não |
| `pipeline-implementer` | Uma mudança de código com testes, em worktree isolada | sim |
| `manuscript-evidence-checker` | Liga cada número, afirmação e citação à evidência | não |
| `project-state-auditor` | Compara documentos com branches, resultados e prazos | não |
| `research-integrity-reviewer` | Vazamento, partições, limiares e rótulos honestos | não |
| `etl-schema-auditor` | Unidades, datum, sinais e dados ausentes | não |

## Uso

`/orquestrar <tarefa>` escolhe o menor conjunto de papéis. Exemplos:

- `/orquestrar encontrar rumos inovadores para a pesquisa`
- `/orquestrar atualizar o AGENTS.md com o estado real`
- `/orquestrar conferir o manuscrito antes da submissão`

Também é possível chamar um agente só, pedindo por ele pelo nome.

O agente de inovação analisa sete frentes: pergunta e contribuição, dados, modelos, avaliação,
reprodutibilidade, uso real e publicação. Cada proposta diz se exige só texto, reanálise de
resultados salvos ou experimento novo, e qual resultado a refutaria. Experimento novo exige
protocolo próprio, aprovado antes de qualquer escore.

## Limites

- Treino, avaliação, protocolo, transferência de dados, commit, merge, contato externo e submissão
  dependem de aprovação do usuário. A seleção congelada não é reaberta.
- Só um agente escreve em cada arquivo.
- O hook `guard_paths.py` barra Write/Edit em dados brutos, `uv.lock`, `.env` e arquivos já
  existentes em `results/runs/`. Ele não intercepta comandos de terminal: nos agentes com Bash, a
  restrição de leitura é uma instrução, não um bloqueio técnico.
- A worktree do implementador parte do HEAD local (`worktree.baseRef: head`), sem mudanças não
  commitadas, sem `.venv` e sem dados.

## Manutenção

Os originais ficam em `.claude/agents/` e `.claude/skills/`. As cópias do Codex, em
`.codex/agents/` e `.agents/skills/`, precisam ter o mesmo texto; `tests/test_agent_configs.py`
falha se divergirem. O isolamento em worktree é configurado só no Claude Code.
