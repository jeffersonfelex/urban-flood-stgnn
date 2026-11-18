# Análise dos resultados do Camber

Esta etapa lê os artefatos de uma execução concluída. Não treina modelos nem altera
calibração, limiares, previsões ou configuração. O CARTO permanece independente.

## Receber a execução

Preservar a pasta completa de resultados no Stash privado. Para a análise numérica,
baixar `provenance.json`, `summary.json` e todos os diretórios `MODELO_seedN`, mantendo
os nomes. Os arquivos `report.json` de cada semente bastam para gerar as tabelas.
Guardar também `history.json`, checkpoints e previsões para inspeções posteriores.
Não versionar esses arquivos ou os resultados no Git.

No experimento `configs/camber_cpu.json`, conferir persistência e ST-GNN com sementes
7, 19 e 43; horizontes de 15, 30 e 60 minutos; até 20 épocas. Os arquivos do dataset
devem corresponder aos hashes da proveniência. O conjunto validado antes do envio
tinha 137 eventos, divididos em 84 de treino, 28 de validação e 25 de teste.
Conferir os IDs e as famílias, além das contagens.

Esse conjunto contém simulações públicas do UrbanFloodBench. `synthetic=false`
distingue-o da fixture de verificação do software; não significa observação real.
Os estados simulados disponíveis na entrada e as limitações do protocolo de
profundidade precisam acompanhar qualquer interpretação. A hipótese de famílias
compartilhadas entre as duas redes continua sendo uma limitação documentada.
Consultar `docs/datasets.md`, `docs/backlog.md` e a referência vertical salva.

## Gerar o relatório

Usar o checkout com o módulo de análise e uma pasta nova de saída:

```powershell
uv run --no-sync python -m urban_flood_stgnn.analysis --run results/runs/EXECUCAO_CAMBER --output results/runs/ANALISE_CAMBER
```

O comando exige o resumo completo da execução, as sementes configuradas dos dois
modelos, os mesmos eventos/famílias de teste e horizontes consistentes. Recusa
sobrescrever a saída. Não precisa carregar os NPZ ou checkpoints na memória.

| Arquivo gerado | Conteúdo |
|---|---|
| `report.md` | Tabela principal com médias pareadas, IC95% das diferenças, limiar de probabilidade e custo por semente |
| `comparison.json` | Saída da função oficial `compare`: bootstrap por família de tempestades |
| `metrics.csv` | Médias pareadas globais e por rede, com quantidade de eventos avaliáveis |
| `provenance.json` | Cópia da proveniência original: configuração, splits, versões, hashes e normalização |

As métricas principais são RMSE de profundidade em todos os nós e na superfície,
CSI e PR-AUC. Primeiro se calcula a média das sementes em cada evento; depois, a
média dos eventos com métrica definida em ambos os modelos. Cada evento tem o
mesmo peso. Ausências permanecem ausências. Não se juntam todos os nós e janelas
em uma única amostra independente. O relatório exige as sementes completas, mas
uma métrica pode ser indefinida em algumas sementes; a média usa as disponíveis,
seguindo a implementação de `compare`.

Delta é ST-GNN menos persistência: negativo favorece ST-GNN no RMSE; positivo no
CSI e PR-AUC. O IC95% reamostra famílias inteiras, mantendo juntos os eventos
associados às duas redes. São 1.000 reamostragens, com semente 7. Não há correção
de multiplicidade. Se o intervalo contém zero, a direção é inconclusiva por esse
procedimento. Isso não demonstra equivalência. Poucas famílias limitam a evidência.
As tabelas por rede são descritivas; os intervalos do relatório abrangem o conjunto
pareado completo. Não inferir ganho pela sobreposição de intervalos por modelo.

## Interpretar e apresentar

Conferir a profundidade de superfície separadamente: a quantidade de células 2D
pode esconder erros nos poucos nós 1D. O notebook `02_experiment_results.ipynb`
permite examinar curvas de treino, erros por relação e previsões. As métricas de
vazão, velocidade e volume exigem conferir quais cabeças foram efetivamente
treinadas; a configuração Camber atual deixa `aux_weights` vazio.

O tempo registrado é de treino por modelo/semente, sem representar toda a duração
do job. A memória registrada é uma medida do processo e pode refletir execuções
anteriores, dependendo da plataforma; não representa memória exclusiva de um modelo.
O limiar de probabilidade de alerta foi escolhido na validação; o limiar físico
de profundidade é um atributo distinto dos nós.

Registrar também revisão do código, versão do uv realmente usada e erros ocorridos
no Camber. Eles não são comprovados por um resumo narrativo do Nova: conferir os
arquivos. Manter configurações congeladas para esta avaliação. Se o teste mostrar
falhas, documentá-las; qualquer ajuste posterior exige uma nova rodada e não deve
ser apresentado como teste independente na mesma amostra.
