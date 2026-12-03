# Rodada curta: objetivo apenas de profundidade

Protocolo de 24/11/2026, definido antes da execucao. Usa as simulacoes publicas
UrbanFloodBench e apenas treino/validacao. Nao abre arrays do teste ja consultado.

Entrada: triagem CUDA completa e diagnostico de tendencia/fases auditado.
Checkpoints de origem: `without_flow`, sementes 7, 19 e 43. Maximo seis
continuacoes, tres epocas cada, sem ampliar sementes ou pesquisar outros pesos.

- Controle: continuar com as mesmas perdas de profundidade e classificacao.
- Candidato: retirar a perda de classificacao (`regression_only`), mantendo
  `flow_weight=0`, portanto treinando somente a profundidade.

Ambos reiniciam AdamW na taxa original e usam o mesmo calendario de teacher
forcing de tres epocas. Sao continuacoes exploratorias, nao novos treinos
completos nem retomadas do estado antigo do otimizador. O controle isola o
efeito da perda do efeito de continuar o treino. Dados, arquitetura, normalizador,
historico, horizontes e stride sao preservados. Os mesmos pesos e o mesmo RNG
iniciam cada par. Fases futuras sao apenas diagnosticas e nao entram na selecao.

O checkpoint de cada continuacao minimiza o RMSE normalizado da validacao.
A selecao entre configuracoes usa medias por evento e semente nos horizontes
15/30/60: candidato neural precisa igualar ou superar AMBOS os baselines
(persistencia e tendencia linear) no RMSE geral e de superficie. Entre elegiveis,
vence o menor RMSE medio entre drenagem e superficie, com desempate pelo nome.
A configuracao original sem vazao tambem permanece elegivel. Se nenhuma neural
passar, congela-se o baseline de menor RMSE geral agregado, com desempate pelo nome.
Ambos os baselines continuam como comparadores na avaliacao externa.

Comparacoes usam o bootstrap pareado por familia existente; tres sementes sao
promediadas por evento, nao tratadas como observacoes independentes. Selecao e
intervalos usam a mesma validacao, sem correcao de multiplicidade.

`frozen_selection.json` registra a solucao escolhida, hashes de pesos, protocolo,
resumo e a declaracao de que os ajustes terminaram. A avaliacao independente
somente comeca depois desse arquivo e da auditoria de novos dados. Nenhuma
normalizacao, calibracao ou adaptacao usa o novo dominio. Nao redividir eventos
ja vistos para chama-los de teste independente.

No ambiente CUDA separado e com o checkout no PYTHONPATH:

```powershell
python -m urban_flood_stgnn.continuation --study TRIAGEM --diagnostic DIAGNOSTICO --output NOVA_PASTA
```

As previsoes congeladas de profundidade serao avaliadas em RMSE/MAE/vies nos
mesmos horizontes, por evento/rede/tipo de no. Nao presumir que a cabeca de
classificacao ou de vazao da variante depth-only esteja treinada/calibrada.

## Retomada com dados recuperados

`--data NOVO_CAMINHO` aceita a mesma base em outra pasta somente se todos os
hashes de treino/validacao forem identicos aos do plano original. Os metadados
historicos dos checkpoints nao sao editados. `--reuse RODADA_INTERROMPIDA`
reaproveita somente continuacoes com cinco artefatos completos, protocolo e
configuracao compativeis, pesos iguais aos melhores pesos salvos e metricas
reproduzidas por inferencia na validacao. Uma continuacao incompleta recomeca
dos pesos originais da triagem; nao retoma o estado do otimizador interrompido.

Usar sempre uma pasta de saida nova. O plano registra a raiz fisica atual,
as pastas reutilizadas e os hashes dos artefatos anteriores; estes nao sao
sobrescritos. As sementes e o limite de tres epocas permanecem inalterados.
