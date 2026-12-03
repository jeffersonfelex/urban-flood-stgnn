# Desenvolvimento guiado pela validação

A execução local de cinco sementes e seus arquivos permanecem preservados. A
partição de teste foi examinada e qualquer continuação nessa partição é
exploratória. Esta etapa não abre os NPZ de eventos de teste. Não transforma a
validação em uma avaliação independente.

## Diagnóstico que motivou o estudo

Foram inspecionadas 140 janelas: a primeira de cada um dos 28 eventos de
validação, para cada um dos cinco checkpoints ST-GNN congelados. O batch do
diagnóstico tem tamanho 1; não representa todos os batches usados no treino.

A fração média de alvos observados de drenagem nessas janelas foi 2,29%. A norma
média do gradiente nos parâmetros compartilhados foi 0,192 para profundidade,
2,575 para vazão e 5,712 para classificação. As razões entre essas normas médias
são aproximadamente 13,4 e 29,8 frente à profundidade. Isso motiva ablações; não
comprova interferência negativa ou causalidade. A escala numérica das perdas
tampouco determina sozinha sua influência no treino.

`aux_weights={}` deixa velocidade, volume e pico desativados. A classificação e
a vazão fazem parte da perda original. `regression_only` desativa a classificação,
mas mantém a vazão. A nova opção `flow_weight=0` permite isolá-la e marca a cabeça
de vazão como sem suporte no executor normal.

## Plano fixado antes das novas execuções

Usar os mesmos dados, splits, arquitetura, normalização, janelas e horizontes da
referência. Reutilizar o normalizador ajustado originalmente apenas no treino,
verificando hashes dos arquivos de treino/validação, grafos e manifesto contra
a proveniência de origem. As sementes da triagem são 7, 19 e 43; todas entram na
análise. A revisão de código e o plano devem acompanhar os resultados.

| Variante | Única alteração frente à referência |
|---|---|
| reference | Reavaliar os checkpoints existentes, sem treinar novamente |
| balanced_depth | Média das perdas de profundidade dos tipos de nó observados, com pesos iguais |
| without_flow | Peso da perda de vazão igual a zero |
| without_classification | Ablação existente regression_only |
| without_coupling | Ablação existente no_coupling |
| static_gates | Ablação existente static_gates |

São 15 novos treinos, com limite de 20 épocas e paciência 5. Não selecionar a
melhor semente. O critério por época continua sendo o RMSE normalizado de
validação do executor original; isso mantém a regra de checkpoint comum entre
variantes. Não alterar teacher forcing, learning rate ou épocas nessa triagem.
Aumentar épocas também muda o calendário de teacher forcing na implementação
atual, portanto exigiria um experimento separado para interpretar o efeito.

Exceção para mudança de backend ou versão do PyTorch: o
[ambiente CUDA](cuda_environment.md) exige `--retrain-reference`. A referência
também é treinada no mesmo ambiente das variantes: são 18 treinos na triagem e
até quatro na etapa de estabilidade. Não misturar resultados das duas execuções.

## Seleção e interpretação

O score de seleção é a média dos RMSEs macro por evento, horizonte e tipo de nó
(drenagem/superfície), com as mesmas três sementes. Uma variante só é elegível
se seus RMSEs macro em todos os nós e em superfície não excederem os da
persistência na validação. Escolher o menor score entre as elegíveis; se nenhuma
passar, registrar `selected=null`. Empates seguem a ordem fixa do plano.

`paired_validation.json` calcula diferenças de RMSE em metros, primeiro fazendo
a média das sementes em cada evento, depois bootstrap por família com 1.000
reamostragens e semente 7. Os intervalos são exploratórios, sem ajuste de
multiplicidade, calculados nos mesmos dados usados para seleção. Não constituem
confirmação independente do candidato selecionado.

## Executar e preservar

```powershell
uv run --no-sync python -m urban_flood_stgnn.development --data data/processed/ufb_all --reference results/runs/local_extended_cpu_20261118_5seeds --output results/runs/validation_study_NOVA_EXECUCAO --seeds 7 19 43
```

Usar o checkout da branch com esse módulo. A saída precisa ser nova. O plano
registra hashes da entrada e dos checkpoints de referência. Checkpoints antigos
não gravavam a semente explicitamente: nesses arquivos, conferir identidade do
diretório e do report, configuração completa, normalizador e hash. Novos
checkpoints do executor normal passam a gravar a semente.

Cada variante/semente produz histórico, pesos e métricas apenas de validação.
`validation_checkpoint.pt` não é um checkpoint operacional calibrado para o CLI
de previsão. Não são produzidas previsões nem métricas de teste nesta etapa.
O resumo final e a escolha só são gravados após todas as execuções terminarem.

Se houver candidata elegível, executar apenas essa variante e a referência nas
sementes restantes 71 e 101. O mesmo módulo permite `--variants NOME`, em uma
pasta nova. Se a própria referência for escolhida, `--variants` sem nomes apenas
reavalia seus checkpoints. Combinar os resultados das cinco sementes sem descartar
nenhuma e verificar novamente os critérios; não retunar se falharem. Essa é uma
verificação de estabilidade de treinamento na mesma validação, não uma confirmação
independente. Se não houver elegível, encerrar a triagem sem treinos adicionais.

Planejar um conjunto externo ou holdout ainda não examinado para confirmação.
Não rebatizar o teste atual como independente após usá-lo para orientar decisões.
