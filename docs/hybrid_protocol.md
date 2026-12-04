# Protocolo proposto: ST-GNN com correção residual por XGBoost

Rascunho de 04/12/2026 (item 7 dos próximos passos). **Nenhum treino foi iniciado.**
Este documento só define as regras antes de qualquer execução. Ele não muda a
solução congelada (`linear_trend`) nem os resultados já registrados. Precisa ser
aprovado e commitado antes do primeiro treino; qualquer mudança posterior
precisa ser registrada como emenda, com data e motivo, antes de ver os novos erros.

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
| Validação antiga (28 eventos) | elegibilidade e seleção, uma única vez | não, só seleciona |
| Teste antigo (25 eventos) | exploratório, já consultado | não |
| Model_04 e Model_03 | já consultados com a solução congelada | não confirmam ajuste posterior |
| Domínio novo com famílias verificadas | avaliação confirmatória | sim, se auditado antes do escore |

Sem um domínio novo, o estudo é **exploratório de desenvolvimento**, e o artigo
deve dizer isso.

## Estágio 1: ST-GNN

- Configuração fixa: a variante `depth_only` da continuação limitada
  (`results/runs/continuation_resume_20261126`), sem nova busca de arquitetura.
- Sementes 7, 19 e 43; 71 e 101 só se o híbrido for elegível (mesma regra da
  triagem CUDA).
- Resíduos para treinar o estágio 2 vêm de **validação cruzada por família dentro
  do treino**: K = 4 dobras com famílias inteiras de tempestade; cada dobra é
  prevista por um ST-GNN treinado nas outras três. Nunca usar resíduos dentro da
  amostra do próprio treino.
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

Orçamento máximo: 12 treinos do ST-GNN (4 dobras × 3 sementes) mais 3 treinos
finais no treino completo. Registrar o tempo de parede, o hardware e o ambiente
(CPU com lock ou CUDA separado; não misturar). Não acrescentar sementes, dobras
ou variantes depois de ver a validação.

## Métricas e regra de decisão

- RMSE, MAE e viés de profundidade por horizonte, rede e tipo de nó; CSI nos
  limiares congelados; macro por evento.
- Diferenças pareadas candidato menos comparador com `compare` (bootstrap por
  família de tempestade); média de sementes distinta de ensemble.
- **Elegível** só se, na validação, o híbrido tiver RMSE geral e de superfície
  menores que persistência e tendência linear, e o intervalo de 95 % da diferença
  pareada contra a tendência linear ficar abaixo de zero em pelo menos dois dos
  três horizontes.
- Se não for elegível: registrar o resultado negativo e parar. Sem nova busca.
- Se for elegível: congelar pesos, hashes e escolha antes de qualquer avaliação
  confirmatória num domínio novo.

## Riscos conhecidos

- Os 137 eventos antigos têm 16 famílias; 4 dobras deixam poucas famílias por
  dobra e intervalos largos.
- O 1D segue bloqueado nos domínios externos; o híbrido só poderia ser avaliado
  fora deles na superfície.
- A GPU T400 de 4 GB limita lotes e tempo; medir antes de iniciar.
