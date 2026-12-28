# Contexto para uma conversa no Claude Science

Estado em 26/12/2026. Este arquivo resume o projeto para quem não viu as conversas anteriores. Em caso de dúvida,
valem os arquivos citados.

## Primeira mensagem (copie e cole, anexando este arquivo)

> Responda em português. Anexei o contexto do meu projeto de previsão de alagamento urbano. Quero preparar um resumo
> para o 42º IAHR World Congress (Bari, 2027). Comece verificando a literatura sobre a pergunta central: leia os
> trabalhos próximos e diga o que já foi feito, citando o que leu e até onde leu. Não invente resultados, não altere
> as regras já commitadas e me avise antes de propor experimentos novos.

## Projeto

- Repositório: https://github.com/jeffersonfelex/urban-flood-stgnn. Os estudos abaixo estão no ramo
  `feature/matched-information`, só com commits locais.
- Previsão 15, 30 e 60 minutos à frente, sem chuva futura.
- Alvo: 42º IAHR World Congress, 28/06 a 02/07/2027. Resumo de até 300 palavras, em inglês, até 15/01/2027. Artigo
  opcional, até 8 páginas, de 16/01 a 15/03/2027.

## Pergunta central

Com poucos sensores e chuva incerta, o que mais ajuda a prever alagamento onde não há medição: a chuva, os sensores ou
a rede de drenagem? E uma rede neural de grafo extrai algo que um modelo sem grafo não extrai?

## Estudo em simulações: avaliado

Regras em [matched_information_protocol.md](matched_information_protocol.md), resultados em
[matched_information_status.md](matched_information_status.md). São simulações hidráulicas do UrbanFloodBench, com chuva
uniforme no espaço, não observações de campo. Só o treino foi usado: 84 eventos em validação cruzada por família.

| Célula principal: 1% de sensores, 30 min | (a) todos os nós | (b) drenagem do Model_2 |
|---|---|---|
| `graph_real`, RMSE em cm | 2,93 | 12,44 |
| `global_ridge`, melhor sem grafo | 2,99 | 13,22 |
| Redução do erro pelo grafo | 2,1% [1,2; 3,0] | 5,9% [4,0; 7,8] |
| Leitura pela regra | ganho pequeno | regra cumprida, com aviso de convergência |

- **"O grafo ajuda" não é declarado:** 13 das 27 redes não convergiram pela regra, e a vizinhança real dos canos responde
  por cerca de 1,5% dos 5,9%.
- Retirar os sensores do XGBoost quase dobra o erro (+96% em (a), +138% em (b)). A chuva dá +11% em (a), quase tudo de
  um sorteio, e fica sem conclusão em (b). Os atributos de rede dão cerca de 1%, sem conclusão.
- `global_ridge` nem sempre é linear: em 4 dos 18 ajustes foi escolhida a versão com núcleo gaussiano.
- Controle com vizinhos euclidianos (Emenda 4), avaliado em 27/12/2026: trocar os canos reais por ligações entre poços
  próximos aumenta o erro de (b) em 0,19 cm [0,13; 0,25], cerca de um quarto do ganho do grafo. O traçado real acrescenta
  além da proximidade, com o mesmo aviso: 5 das 9 redes novas não convergiram pela regra (18 de 36 no total).

## Estudo com dados medidos: avaliado

Regras em [real_data_protocol.md](real_data_protocol.md), resultados em [real_data_status.md](real_data_status.md). Quatro
cidades com nível e chuva medidos: Eastbourne (Reino Unido), Fehraltorf (Suíça), Odense (Dinamarca) e Milão (Itália, em
rios urbanos). Cada medidor escondido é previsto pelos outros e pela chuva. O modelo foi escolhido só no treino, e o teste
abriu uma vez, em 26/12/2026.

| 30 min à frente, redução do erro | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| modelo escolhido (média de quatro) contra o linear | 3,6% | 5,2% | 5,3% | 6,8% |
| chuva, para quem já tem sensores | 4,1% | 7,9% | 11,3% | 11,2% |
| sensores, para quem já tem a chuva | 1,4%, sem conclusão | 16,0% | 4,8%, sem conclusão | 38,2% |

- Canos contra linha reta, e quatro cidades contra uma: sem conclusão.
- A última leitura do próprio medidor, se ele estivesse lá, erra menos que qualquer modelo sem ele.
- O modelo prevê picos baixos: perde de 70% a 80% dos níveis altos nos esgotos e 27% em Milão. PR-AUC de 0,46 a 0,56 nos
  esgotos e 0,87 em Milão; sem informação seria de 0,05 a 0,10.
- Da distância entre não ter medidor (média por hora) e ter a última leitura dele, o modelo cobre de 57% a 79% no erro principal
  e de 50% a 77% em milímetros, 30 min à frente. Só descrição, pensada depois de ver os erros.
- Aviso com limite ajustado no treino (28/12/2026): o CSI melhora nas três cidades de esgoto, de +0,03 a +0,11 (exploratório), e a
  melhora se confirmou em Odense em anos não usados, +0,082 [0,039; 0,121]. Em Milão, sem conclusão nas duas vezes. O aviso
  segue fraco: perde de 52% a 60% dos níveis altos no esgoto. Não se pode dizer que avisa antes do que o próprio medidor avisaria.

## Estudos anteriores

- Com todos os pontos medidos, o grafo não superou métodos simples.
- Transferência para duas redes novas, só na superfície. RMSE em cm a 15/30/60 min:

| Rede | Persistência | Tendência linear |
|---|---|---|
| Model_04 (85 eventos) | 3,30 / 5,22 / 7,40 | 3,17 / 5,26 / 8,68 |
| Model_03 (87 eventos) | 1,58 / 2,70 / 4,45 | 1,30 / 2,22 / 3,86 |

- Híbrido ST-GNN + XGBoost: **não elegível**. Rodou duas vezes (CPU em 04/12 e GPU em outra máquina), embora o
  manuscrito diga "execução única". Isso ainda precisa ser corrigido.

## Novidade: o que se sabe

| Trabalho | O que faz | Quanto foi lido |
|---|---|---|
| He et al. 2025, J. Hydrology 663:134306 | prevê nível futuro em drenagem com 10% dos nós | só a prévia |
| He et al. 2025, doi 10.1016/j.jhydrol.2025.132681 | reconstrói o nível atual com poucos sensores | só a prévia |
| IGNNK, arXiv 2006.07527 | krigagem indutiva com grafo, sem previsão | inteiro |
| C-STRIDE, arXiv 2609.39005 | campo de profundidade a partir de 6 estações | trechos principais |
| Chu et al. 2026, doi 10.1016/j.wroa.2026.100636 | substituto do SWMM, entradas sem sensores | trechos principais |

Grafo com poucos sensores **não é novo**. A contribuição pretendida é a avaliação: a mesma informação para todos os
métodos, comparadores fortes sem grafo e, agora, dados medidos em mais de uma cidade.

**Lidos só em resumo ou prévia:** os dois He; Liu et al., *Water Research* 308, 126917 (monitoramento esparso). O mais
próximo, Zheng et al. 2026 (*Water Research* 300, 125930), teve o texto completo lido por Claude em 27/12/2026 e ainda
precisa da leitura dos autores: cruza sensores com tipos de chuva, mas sem comparador sem grafo nem controle da rede. A lista
completa está em [matched_information_protocol.md](matched_information_protocol.md) e [literature.md](literature.md).

## Regras de integridade

Não abrir validação, teste, Model_03 ou Model_04, não mudar critérios depois de ver resultados, não alegar significância,
validação de campo nem ineditismo sem leitura completa. O resumo precisa dizer que os dados do estudo principal são
simulações com chuva uniforme, e os agradecimentos, o uso de IA.
