# Protocolo: teste com dados medidos (Blue Heart, Eastbourne)

**Rascunho de 25/12/2026, à espera de aprovação.** Nenhum modelo foi ajustado e nenhum erro de
previsão foi calculado com estes dados. Depois de aprovado, qualquer mudança vira emenda com data e
motivo, escrita antes de ver novos erros. É um estudo separado: não altera a
[informação pareada](matched_information_protocol.md) nem a solução congelada (`linear_trend`), e os dados
medidos nunca são misturados às simulações no mesmo treino.

## Pergunta

No estudo com simulações, os sensores foram a fonte que mais acrescentou onde não há medição, a chuva
ajudou pouco ou não teve conclusão, e a rede deu cerca de 1%, sem conclusão. **Isso se repete numa rede de
esgoto real, com medições reais de nível e chuva?**

O que está sendo previsto é o nível dentro do esgoto, não a água na rua.

## Dados

[Blue Heart](https://doi.org/10.5281/zenodo.20699635) (CC BY 4.0): 398 medidores de nível no esgoto, 15
pluviômetros, poços e canos da rede. Passo de 15 min.

**O que já foi visto antes destas regras:**

- de todo o período: falhas, marcas de qualidade, chuva total dos eventos e a distribuição geral dos níveis,
  sem separar datas;
- só do ano de treino: amplitude dos níveis, variação em 30 min e relação com a chuva;
- só da estrutura: 307 dos 398 medidores têm poço correspondente na rede.

**Preparação:**

- O nível no instante T é a última leitura entre T − 15 min e T. Nunca uma leitura posterior. A chuva é
  somada no mesmo intervalo.
- O zero de cada medidor é desconhecido. Só interessa a diferença para a média do próprio medidor.
- 23,5% das leituras são negativas e vêm marcadas como suspeitas pela fonte. São aceitas, porque o zero é
  arbitrário. Leituras com salto acima de 100 mm/min, constantes por mais de 6 h ou marcadas como ruins não
  servem de alvo.
- A marca "constante por mais de 6 h" depende do futuro. Por isso ela não é usada para filtrar as entradas.

## Partições

| Parte | Período | Eventos ≥ 5 mm | Com metade dos medidores ou mais |
|---|---|---:|---:|
| Treino | 01/07/2024 a 30/06/2025 | 43 | 38 |
| Teste | 01/07/2025 a 30/04/2026 | 41 | 35 |

- **Evento:** chuva mediana dos pluviômetros, unindo trechos separados por menos de 12 h secas, com total de
  5 mm ou mais. A janela vai do primeiro passo com chuva até 6 h depois do último.
- Entram os eventos em que ao menos metade dos medidores escolhidos tem 90% das leituras.
- Uma previsão a cada 30 min, para 15, 30 e 60 min à frente. Nenhuma chuva futura.
- Escolher só eventos de 5 mm ou mais usa o total final da chuva. O resultado vale para esses eventos.

**Medidores, escolhidos só com o ano de treino:** leituras em 90% dos instantes de ao menos 80% dos
eventos; poço na rede; e percentil 99 ao menos 50 mm acima da mediana nos eventos. São 88 na contagem
preliminar. A lista final é gravada antes de qualquer ajuste.

**Sensores:** de 0, 5, 10 ou 20 medidores, em conjuntos encaixados, com 10 sorteios (sementes 1 a 10). Os
outros ficam ocultos. A avaliação usa só os que continuam ocultos com 20 sensores, iguais para todos os
métodos.

O cenário é uma campanha temporária: todos são medidos por um ano e depois só alguns continuam. Um medidor
oculto entra com sua média do treino, nunca com leituras do evento previsto.

## Informação e métodos

| Informação na emissão | Quem recebe |
|---|---|
| Média do medidor no treino, coordenadas, cota do terreno, tipo de rede, largura e declividade do cano, hora do dia | todos |
| Chuva: último passo; médias de 30, 60 e 180 min; total e tempo desde o início; total de 7 dias. Média da rede e dos 3 pluviômetros ativos mais próximos | versões com chuva |
| Nível atual e variação em 30 e 60 min nos sensores | versões com sensores |

| Método | O que muda |
|---|---|
| `climatology` | média do medidor no treino; piso |
| `rain_only` | XGBoost sem sensores |
| `xgb_near_norain` | XGBoost sem chuva, com os 4 sensores mais próximos em linha reta |
| `xgb_near` | XGBoost com chuva e os 4 sensores mais próximos em linha reta |
| `xgb_pipe` | igual, com os 4 sensores mais próximos **pelos canos**, a distância pelo caminho e a posição: a montante, a jusante ou em outro ramo |
| `global_ridge` | todos os sensores e a chuva média; descritivo |

- Um sensor sem leitura há mais de 1 h está fora do ar: o XGBoost usa o próximo mais perto, e a ridge recebe
  a média do treino.
- Hiperparâmetros: a grade de 8 do estudo principal, escolhida no treino em 4 blocos seguidos de eventos,
  por método e semente, na célula primária, e reutilizada nas outras.
- **Sem rede neural de grafo.** São 38 eventos de treino numa só rede. O `xgb_pipe` testa o caminho pelos
  canos, não as mensagens. Incluir uma rede exigiria outra aprovação.

## Desfecho e leitura

**Célula primária:** 10 sensores, 30 min.

**Erro:** RMSE de cada medidor no evento, dividido pelo desvio-padrão dele no treino; média dos medidores,
depois dos sorteios, com peso igual por evento. Sem essa divisão, poucos medidores com variação de mais de
2 m decidiriam tudo. O erro em cm também é relatado.

**Contribuição** é quanto o erro sobe ao retirar uma fonte:

| Fonte | Comparação |
|---|---|
| Sensores | `rain_only` contra `xgb_near` |
| Chuva | `xgb_near_norain` contra `xgb_near` |
| Caminho pelos canos | `xgb_near` contra `xgb_pipe` |

- Três intervalos de 98,33%, reamostrando as semanas dos eventos, semente 7, 10.000 repetições.
- **Acrescenta:** intervalo todo acima de zero. Se a estimativa for menor que 5%, é "ganho pequeno".
- **Atrapalha:** todo abaixo de zero. **Sem conclusão:** inclui zero.
- **Concorda com as simulações** se os sensores acrescentam e a estimativa deles supera a da chuva. Só se
  compara a direção: medidores, passo, métrica e proporção de sensores são outros.
- O resto (número de sensores, horizontes, ridge, cm, estação do ano, semana trocada por mês) é descritivo.

O caminho pelos canos e a linha reta escolhem em média 71% dos mesmos sensores. Uma diferença pequena é o
resultado mais provável.

## Ordem de execução

1. Aprovação e commit deste texto.
2. Código e testes: nenhuma leitura posterior à emissão nem de medidor oculto entra nas entradas.
3. Gravar, com hash: eventos, medidores, sorteios e hiperparâmetros. Medir o tempo só com o treino. Teto de
   4 h de CPU; se não couber, cair para 5 sorteios antes de abrir o teste.
4. Commit do código. Só então abrir o teste, **uma vez**.
5. Registrar o resultado como sair. Nenhum ajuste depois.

## Limites a declarar

- Uma cidade, um período de teste de dez meses, com poucos eventos fortes: 12 passam de 20 mm.
- Bombas e operação do esgoto mudam os níveis sem chuva, e isso não é informado aos modelos.
- As falhas não são aleatórias. No primeiro trimestre de 2025, só 35 medidores têm 90% das leituras.
- O nível da rede pode mudar com a estação, e um medidor oculto não tem como mostrar isso.
- O artigo que descreve os dados ainda está em revisão ([essd-2026-569](https://doi.org/10.5194/essd-2026-569)).
