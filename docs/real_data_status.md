# Dados medidos em quatro cidades: resultados de 26/12/2026

Regras em [real_data_protocol.md](real_data_protocol.md), escolha dos modelos em
[real_data_choice.json](real_data_choice.json). O teste de cada cidade foi aberto uma vez, em 26/12/2026, com o commit
`a7a1499`, e terminou sem interrupção. É outro estudo, separado das simulações.

> **Acréscimo de 28/12/2026:** o aviso de nível alto com limite ajustado no treino está na seção
> [Aviso com limite ajustado](#aviso-com-limite-ajustado). No mesmo dia entraram a PR-AUC e a
> [parte recuperada do medidor](#quanto-do-medidor-o-modelo-recupera), só como descrição. Nenhum resultado de 26/12 mudou.

## O que o teste mostrou

Prever o nível onde o medidor foi retirado, 30 min à frente:

1. **O melhor modelo é a média de quatro** (linear, kernel, XGBoost e rede recorrente). Ela foi escolhida no treino e
   errou de 3,6% a 6,8% menos que o linear nas quatro cidades, com todos os intervalos acima de zero.
2. **A chuva acrescenta nas quatro cidades**, mesmo quando já há sensores: de 4% a 11%.
3. **O valor dos sensores depende da cidade.** Acrescentam em Milão (38%) e em Fehraltorf (16%). Em Odense e em
   Eastbourne não há conclusão. Não há, portanto, resposta geral.
4. **Sensores contra chuva:** nas simulações os sensores valiam mais. Aqui isso só se confirma em Milão, onde os
   medidores ficam em rios e não no esgoto.
5. **Canos contra linha reta** (duas cidades) e **quatro cidades contra uma:** sem conclusão em todas.
6. **O modelo não substitui o medidor.** Repetir a última leitura do próprio medidor erra menos que qualquer modelo
   sem ele, nas quatro cidades.
7. **Os picos ficam baixos e o alerta falha nos esgotos:** nas três cidades com esgoto, o modelo perde de 70% a 80%
   dos níveis altos. Em Milão perde 27%.

## Erro 30 min à frente

RMSE de cada medidor escondido dividido pelo desvio-padrão dele no treino; entre parênteses, em mm. Sensores: 10 em
Eastbourne e todos menos um nas outras. "Média por hora" não usa leitura nova. "Última leitura" é o que se teria com o
medidor no lugar.

| Cidade | Eventos (semanas) | Média por hora | Linear | **Escolhido** | Última leitura do próprio medidor |
|---|---:|---:|---:|---:|---:|
| Eastbourne | 42 (25) | 0,83 (114 mm) | 0,67 (85 mm) | 0,65 (81 mm) | 0,51 (49 mm) |
| Fehraltorf | 49 (30) | 0,98 (438 mm) | 0,62 (277 mm) | 0,59 (262 mm) | 0,44 (105 mm) |
| Odense | 83 (49) | 1,08 (444 mm) | 0,73 (328 mm) | 0,69 (300 mm) | 0,58 (157 mm) |
| Milão | 87 (65) | 1,04 (436 mm) | 0,42 (173 mm) | 0,39 (160 mm) | 0,19 (76 mm) |

## As seis comparações

Redução do erro com intervalo de 95% corrigido para seis comparações, leitura pela regra e em quantos sorteios
(Eastbourne) ou medidores escondidos (as outras) o candidato erra menos.

| Comparação | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| sensores, para quem já tem a chuva | 1,4% [−2,4; 5,0], sem conclusão, 8 de 10 | 16,0% [8,3; 24,4], acrescenta, 10 de 11 | 4,8% [−3,4; 10,6], sem conclusão, 4 de 5 | 38,2% [31,6; 44,1], acrescenta, 5 de 5 |
| chuva, para quem já tem os sensores | 4,1% [2,2; 5,8], acrescenta pouco, 10 de 10 | 7,9% [3,5; 12,1], acrescenta, 9 de 11 | 11,3% [8,5; 13,7], acrescenta, 4 de 5 | 11,2% [8,6; 14,2], acrescenta, 5 de 5 |
| só sensores contra só chuva | −2,8% [−8,1; 2,2], sem conclusão, 2 de 10 | 8,7% [−1,6; 19,8], sem conclusão, 9 de 11 | −7,3% [−18,0; 1,1], sem conclusão, 1 de 5 | 30,5% [22,4; 37,5], acrescenta, 5 de 5 |
| escolhido contra o linear | 3,6% [2,3; 4,8], acrescenta pouco, 10 de 10 | 5,2% [0,4; 8,8], acrescenta, 10 de 11 | 5,3% [1,4; 8,3], acrescenta, 5 de 5 | 6,8% [4,3; 10,5], acrescenta, 5 de 5 |
| XGBoost com quatro cidades contra uma | −0,2% [−1,2; 0,7], sem conclusão, 5 de 10 | 1,7% [−0,4; 3,9], sem conclusão, 7 de 11 | 0,5% [−1,5; 2,1], sem conclusão, 3 de 5 | −2,2% [−5,0; 0,3], sem conclusão, 1 de 5 |
| vizinhos pelos canos contra linha reta | 0,3% [−0,1; 0,6], sem conclusão, 7 de 10 | −1,4% [−2,9; 0,2], sem conclusão, 3 de 11 | – | – |

Pela regra, só há conclusão geral se todas as cidades tiverem a mesma leitura. Isso acontece com a **chuva** e com o
**modelo escolhido contra o linear**. Nas comparações sem conclusão, não está provado que o efeito seja nulo.

## Todos os candidatos

Mesmo erro, em 30 min. Em negrito, o escolhido no treino para cada versão. Em cinco dos doze casos ele não foi o
melhor no teste: só chuva em Eastbourne, Odense e Milão, e só sensores em Fehraltorf e Odense. A escolha não muda por
isso. Na versão com os dois, que responde à pergunta 1, ele foi o melhor nas quatro.

| Versão e modelo | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| só chuva, `linear` | 0,681 | 0,748 | 0,750 | 0,659 |
| só chuva, `kernel` | 0,661 | 0,712 | **0,723** | 0,635 |
| só chuva, `trees` | 0,654 | 0,717 | 0,725 | 0,703 |
| só chuva, `trees_all` | 0,660 | 0,727 | 0,733 | 0,702 |
| só chuva, `network` | 0,690 | 0,727 | 0,720 | 0,604 |
| só chuva, `mean` | **0,655** | **0,705** | 0,715 | **0,627** |
| só sensores, `linear` | 0,703 | 0,639 | 0,800 | 0,469 |
| só sensores, `kernel` | 0,692 | 0,638 | 0,805 | 0,445 |
| só sensores, `trees` | 0,687 | 0,677 | 0,803 | 0,465 |
| só sensores, `trees_all` | 0,689 | 0,663 | 0,808 | 0,478 |
| só sensores, `network` | 0,682 | **0,643** | **0,776** | 0,448 |
| só sensores, `mean` | **0,673** | 0,626 | 0,764 | **0,436** |
| os dois, `linear` | 0,670 | 0,625 | 0,727 | 0,416 |
| os dois, `kernel` | 0,660 | 0,607 | 0,716 | 0,393 |
| os dois, `trees` | 0,655 | 0,622 | 0,705 | 0,445 |
| os dois, `trees_all` | 0,656 | 0,611 | 0,702 | 0,455 |
| os dois, `network` | 0,664 | 0,609 | 0,715 | 0,398 |
| os dois, `mean` | **0,646** | **0,592** | **0,689** | **0,387** |
| os dois, `trees`, vizinhos por linha reta | 0,652 | 0,624 | 0,714 | 0,456 |
| os dois, `trees`, vizinhos por canos | 0,650 | 0,633 | – | – |
| os dois, `trees`, vizinhos por correlação | 0,655 | 0,622 | 0,705 | 0,445 |

## Descrição: horizontes, número de sensores e estação

| Cidade | 15 min | 30 min | 60 min |
|---|---:|---:|---:|
| Eastbourne, escolhido | 0,60 (77 mm) | 0,65 (81 mm) | 0,68 (84 mm) |
| Eastbourne, linear | 0,63 (82 mm) | 0,67 (85 mm) | 0,70 (88 mm) |
| Fehraltorf, escolhido | 0,55 (255 mm) | 0,59 (262 mm) | 0,66 (272 mm) |
| Fehraltorf, linear | 0,59 (272 mm) | 0,62 (277 mm) | 0,69 (287 mm) |
| Odense, escolhido | 0,65 (294 mm) | 0,69 (300 mm) | 0,78 (316 mm) |
| Odense, linear | 0,69 (324 mm) | 0,73 (328 mm) | 0,81 (342 mm) |
| Milão, escolhido | 0,39 (160 mm) | 0,39 (160 mm) | 0,39 (160 mm) |
| Milão, linear | 0,41 (173 mm) | 0,42 (173 mm) | 0,43 (175 mm) |

Em Eastbourne, com mais sensores (modelo escolhido, 30 min):

| Sensores | Só sensores | Os dois | Só chuva |
|---|---:|---:|---:|
| 5 | 0,697 | 0,646 | 0,655 |
| 10 | 0,673 | 0,646 | 0,655 |
| 20 | 0,650 | 0,633 | 0,655 |

Por estação do ano, linear → escolhido, com o número de eventos entre parênteses:

| Estação | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| inverno (dez a fev) | 0,59 → 0,56 (20) | 0,60 → 0,55 (10) | 0,80 → 0,77 (22) | 0,23 → 0,20 (17) |
| primavera (mar a mai) | 0,40 → 0,38 (2) | 0,49 → 0,45 (14) | 0,63 → 0,59 (15) | 0,41 → 0,36 (26) |
| verão (jun a ago) | 0,77 → 0,74 (6) | 0,79 → 0,77 (20) | 0,82 → 0,79 (26) | 0,57 → 0,56 (18) |
| outono (set a nov) | 0,78 → 0,76 (14) | 0,40 → 0,37 (5) | 0,59 → 0,55 (20) | 0,44 → 0,41 (26) |

## Medidas complementares

Descritivas; quem decide é o RMSE. Um nível é "alto" quando passa do P95 do próprio medidor no treino. Isso não quer
dizer água na rua. O viés negativo indica pico previsto baixo.

| Medida | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| NSE, escolhido: mediana (quartis) | 0,29 (0,05 a 0,48) | 0,66 (0,57 a 0,78) | 0,50 (0,43 a 0,73) | 0,89 (0,84 a 0,89) |
| NSE, linear: mediana (quartis) | 0,27 (0,04 a 0,48) | 0,67 (0,54 a 0,75) | 0,43 (0,41 a 0,69) | 0,85 (0,82 a 0,90) |
| NSE, última leitura do próprio medidor: mediana (quartis) | 0,49 (0,14 a 0,81) | 0,85 (0,73 a 0,93) | 0,79 (0,62 a 0,82) | 0,97 (0,96 a 0,98) |
| erro no pico, escolhido (viés) | 153 mm (−123) | 354 mm (−314) | 341 mm (−243) | 209 mm (−128) |
| erro no pico, linear (viés) | 154 mm (−118) | 394 mm (−329) | 373 mm (−264) | 225 mm (−120) |
| erro no pico, última leitura do próprio medidor (viés) | 104 mm (−104) | 203 mm (−203) | 180 mm (−178) | 87 mm (−82) |
| erro no pico em desvios do treino, escolhido | 1,66 | 1,19 | 1,04 | 0,54 |
| níveis altos no teste | 5,1% | 6,9% | 9,6% | 8,5% |
| recall, escolhido | 0,30 | 0,20 | 0,25 | 0,73 |
| recall, linear | 0,31 | 0,22 | 0,24 | 0,73 |
| recall, última leitura do próprio medidor | 0,69 | 0,80 | 0,71 | 0,91 |
| precisão, escolhido | 0,47 | 0,60 | 0,60 | 0,84 |
| precisão, linear | 0,42 | 0,43 | 0,56 | 0,83 |
| precisão, última leitura do próprio medidor | 0,69 | 0,79 | 0,70 | 0,92 |
| F1, escolhido | 0,36 | 0,30 | 0,35 | 0,78 |
| F1, linear | 0,36 | 0,30 | 0,33 | 0,77 |
| F1, última leitura do próprio medidor | 0,69 | 0,80 | 0,70 | 0,92 |
| CSI, escolhido | 0,22 | 0,17 | 0,21 | 0,64 |
| CSI, linear | 0,22 | 0,17 | 0,20 | 0,63 |
| CSI, última leitura do próprio medidor | 0,52 | 0,66 | 0,54 | 0,85 |
| ROC-AUC, escolhido | 0,86 | 0,92 | 0,85 | 0,98 |
| ROC-AUC, linear | 0,85 | 0,90 | 0,84 | 0,98 |
| ROC-AUC, última leitura do próprio medidor | 0,88 | 0,92 | 0,89 | 0,99 |
| PR-AUC, escolhido | 0,46 | 0,49 | 0,56 | 0,87 |
| PR-AUC, linear | 0,45 | 0,46 | 0,53 | 0,85 |
| PR-AUC, última leitura do próprio medidor | 0,59 | 0,59 | 0,73 | 0,96 |
| PR-AUC de uma previsão sem informação | 0,05 | 0,06 | 0,10 | 0,08 |
| acertos / falsos / perdidos / sem aviso, escolhido | 15.188 / 17.176 / 35.678 / 937.332 | 388 / 257 / 1.584 / 26.457 | 540 / 360 / 1.633 / 20.062 | 1.289 / 251 / 488 / 19.000 |
| redução do erro no pico contra o linear | 0,7% [−0,9; 2,3] | 10,3% [4,9; 15,4] | 8,3% [3,6; 13,5] | 7,2% [1,7; 12,2] |
| ganho de CSI contra o linear | 0,003 [−0,004; 0,009] | 0,001 [−0,020; 0,018] | 0,013 [0,002; 0,028] | 0,003 [−0,015; 0,023] |

- O modelo escolhido erra menos o pico que o linear em Fehraltorf, Odense e Milão, de 7% a 10%. Em Eastbourne, não há
  conclusão.
- No CSI o ganho é de no máximo 0,013. **O modelo melhor quase não melhora o alerta.**
- O ROC-AUC alto, de 0,85 a 0,98, com recall baixo mostra que o modelo ordena bem os momentos, mas prevê valores baixos
  demais para passar do limite. Um limite de aviso ajustado no treino talvez ajude. Isso não foi testado aqui, e o
  teste já está aberto.
- **A PR-AUC**, definida e calculada em 28/12/2026 com o teste já aberto, mostra o que o ROC-AUC esconde. Nos esgotos ela fica
  em 0,46 a 0,56: de cinco a nove vezes o valor de uma previsão sem informação, mas longe de 1. Fehraltorf tem ROC-AUC de 0,92 e
  PR-AUC de 0,49. Nos rios de Milão as duas são altas.

### Quanto do medidor o modelo recupera

Parte da distância entre a média por hora (sem medidor) e a última leitura do próprio medidor (com ele) que o modelo escolhido
cobre. Pensada depois de ver os erros, sem intervalo, só como descrição.

| Erro usado | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| desvios do treino (erro principal), 15 min | 54% | 70% | 66% | 70% |
| **desvios do treino (erro principal), 30 min** | **57%** | **73%** | **79%** | **76%** |
| desvios do treino (erro principal), 60 min | 67% | 77% | 98% | 87% |
| milímetros, 30 min | 51% | 53% | 50% | 77% |

- **O número depende da unidade.** Em milímetros, os medidores de maior variação pesam mais, e nos esgotos o modelo recupera
  cerca de metade. Os dois números devem aparecer juntos.
- Aos 60 min a parte cresce porque a última leitura envelhece, e não porque o modelo melhora.
- Repetir a última leitura não é o melhor uso de um medidor. Contra um modelo que também a usasse, a parte recuperada seria
  provavelmente menor.

**De onde o XGBoost tira a previsão** (parte do ganho total; mostra o que ele usou, não a causa):

| Parte do ganho do XGBoost | Eastbourne | Fehraltorf | Odense | Milão |
|---|---:|---:|---:|---:|
| só chuva: chuva | 58% | 84% | 76% | 95% |
| só chuva: hora e passado do medidor | 42% | 16% | 24% | 5% |
| só chuva, dentro da chuva: até 1 h | 34% | 18% | 38% | 2% |
| só chuva, dentro da chuva: 2 a 6 h | 22% | 55% | 32% | 24% |
| só chuva, dentro da chuva: 12 a 24 h | 20% | 13% | 20% | 50% |
| só chuva, dentro da chuva: 3 a 7 dias | 24% | 14% | 10% | 23% |
| os dois: chuva | 18% | 15% | 26% | 10% |
| os dois: sensores | 68% | 79% | 63% | 86% |
| os dois: hora e passado do medidor | 14% | 6% | 11% | 4% |
| os dois, dentro da chuva: até 1 h | 35% | 58% | 41% | 18% |
| os dois, dentro da chuva: 2 a 6 h | 17% | 17% | 15% | 38% |
| os dois, dentro da chuva: 12 a 24 h | 21% | 14% | 29% | 18% |
| os dois, dentro da chuva: 3 a 7 dias | 27% | 11% | 15% | 25% |

Com sensores disponíveis, eles respondem pela maior parte do ganho, também em Eastbourne e em Odense, onde o teste não
prova que melhoram a previsão. O ganho mede uso, não utilidade. Só com chuva, Milão usa mais os totais de 12 h ou mais, e
Fehraltorf, os de 2 a 6 h.

## Aviso com limite ajustado

Regras em [alert_protocol.md](alert_protocol.md). O modelo prevê picos baixos, então o aviso passou a sair quando a previsão passa
de um percentil das previsões do próprio modelo no treino. Nenhum modelo ou previsão mudou. 30 min à frente, média dos quatro
modelos:

| Lugar | CSI atual | CSI ajustado | Ganho [95%] | Leitura | Níveis altos acertados | Avisos certos |
|---|---:|---:|---|---|---:|---:|
| Eastbourne | 0,22 | 0,25 | +0,031 [0,006; 0,054] | melhora | 30% → 41% | 47% → 40% |
| Fehraltorf | 0,17 | 0,29 | +0,113 [0,070; 0,141] | melhora | 20% → 40% | 60% → 51% |
| Odense | 0,21 | 0,29 | +0,079 [0,047; 0,109] | melhora | 25% → 45% | 60% → 46% |
| Milão (rios) | 0,64 | 0,62 | −0,015 [−0,030; 0,009] | sem conclusão | 73% → 78% | 84% → 75% |
| **Odense, 2013 a 2015** | 0,18 | 0,27 | **+0,082 [0,039; 0,121]** | **confirma** | 24% → 48% | 44% → 37% |
| Milão (rios), 2017 e 2018 | 0,42 | 0,40 | −0,012 [−0,063; 0,063] | sem conclusão | 54% → 66% | 65% → 51% |

- **As quatro primeiras linhas são exploratórias:** o teste já estava aberto. As duas últimas usam anos que nenhuma escolha tinha
  usado, com regras commitadas antes (`8115f62`), e foram abertas uma vez, em 28/12/2026, com o commit `70fabe4`.
- **A confirmação vale para o esgoto de Odense.** São outros anos do mesmo lugar, com cinco medidores, e não outra cidade.
- **Em Milão o ajuste não ajuda**, nem nas quatro cidades nem nos anos antigos. Não há conclusão geral.
- **O aviso continua fraco no esgoto.** Mesmo ajustado, perde de 52% a 60% dos níveis altos, e de 49% a 63% dos avisos são falsos.
  Não serve como alerta operacional.

### Avisar antes: modelo contra a última leitura do próprio medidor

Por par de evento e medidor. "Avisado a tempo" quer dizer aviso emitido ao menos 30 min antes do primeiro momento alto. Os dois
têm limite ajustado no treino.

| Lugar | Avisados a tempo: modelo | medidor | Diferença [95%] | Sem nível alto, com aviso falso: modelo | medidor |
|---|---:|---:|---|---:|---:|
| Eastbourne | 30% | 2% | +0,275 [0,211; 0,332] | 22% | 0% |
| Fehraltorf | 30% | 13% | +0,176 [0,137; 0,220] | 20% | 4% |
| Odense | 44% | 18% | +0,253 [0,134; 0,361] | 38% | 4% |
| Milão (rios) | 44% | 10% | +0,348 [0,220; 0,442] | 5% | 0% |
| Odense, 2013 a 2015 | 37% | 2% | +0,343 [0,277; 0,404] | 30% | 1% |
| Milão (rios), 2017 e 2018 | 43% | 9% | +0,343 [0,056; 0,588] | 5% | 0% |

Só as duas últimas linhas seguem uma regra escrita antes. **Esta tabela sozinha engana:** o modelo avisa antes, mas também dá muito
mais avisos falsos. Por isso foi feita outra conta, decidida depois de ver esses números: o limite do medidor foi baixado até ele
dar, no treino, a mesma parte de avisos falsos que o modelo.

| Lugar | Avisados a tempo: modelo | medidor | Diferença [95%] | Avisos falsos no teste: modelo | medidor |
|---|---:|---:|---|---:|---:|
| Eastbourne | 30% | 31% | −0,012 [−0,071; 0,052] | 22% | 20% |
| Fehraltorf | 30% | 26% | +0,048 [−0,030; 0,120] | 20% | 12% |
| Odense | 44% | 38% | +0,052 [−0,048; 0,144] | 38% | 16% |
| Milão (rios) | 44% | 49% | −0,043 [−0,186; 0,070] | 5% | 4% |
| Odense, 2013 a 2015 | 37% | 17% | +0,197 [0,109; 0,279] | 30% | 10% |
| Milão (rios), 2017 e 2018 | 43% | 29% | +0,143 [−0,185; 0,400] | 5% | 2% |

Nas quatro cidades a vantagem do modelo some. Em Odense, 2013 a 2015, ela fica, mas com o triplo de avisos falsos no teste, então a
comparação ali não é igual. **Não se pode dizer que o modelo avisa antes do que o medidor avisaria.** O uso dele é onde o medidor
foi retirado, porque ali não há leitura própria.

### Erro nos anos antigos (descritivo)

RMSE em desvios-padrão do treino, 30 min à frente: em Odense, média 0,519, linear 0,550 e última leitura do próprio medidor 0,519;
em Milão, 0,263, 0,294 e 0,129. A média dos quatro também errou menos que o linear nesses anos (5,7% e 10,4%), sem intervalo
calculado.

## Limites

Valem os do [protocolo](real_data_protocol.md#limites-a-declarar). Os que mais pesam na leitura:

- São quatro cidades, e em Odense e Milão há só cinco medidores. Os intervalos não cobrem a variação entre cidades,
  entre treinos nem entre sorteios.
- O ponto escondido teve uma campanha de medição antes. Nada vale para um ponto nunca medido.
- O nível é o de dentro do esgoto ou do rio, só em chuvas de 5 mm ou mais.
- O teste já foi aberto. Qualquer ajuste feito a partir destes números é exploratório e precisa de outros dados.

## Conferência e reprodução

- Erro principal, NSE, erro no pico, F1, CSI e ROC-AUC do modelo escolhido foram recalculados com scikit-learn a partir
  das previsões salvas, por outro programa: deram os mesmos valores nas quatro cidades.
- A PR-AUC e o F1 de todos os modelos foram recalculados por um segundo programa, com outra conta e sem scikit-learn: diferença
  máxima de 2 × 10⁻¹⁶ nas quatro cidades. O `extra.json` foi refeito com o commit `73a4b71`, e os 1.506 valores que já existiam
  saíram idênticos.
- Os avisos com limite ajustado, nas quatro cidades e nos anos antigos, também foram recontados por outro programa, com o mesmo
  percentil e as mesmas contagens. Para isso o código das medidas complementares foi dividido em partes, e `extra.json` saiu
  igual nas quatro cidades. A conta com a mesma parte de avisos falsos só foi feita uma vez, por um programa que não está no
  repositório.
- Para refazer: [real_data_run.md](real_data_run.md).
- Arquivos na pasta de execução `measured_20261226`, só nesta máquina e sem backup. SHA-256:

| Arquivo | SHA-256 |
|---|---|
| `report.json` | `d043f52d82913ff5c4e52c1b780de0af4eb34e13bed13ed67d91eabcd88bdc41` |
| `extra.json`, com a PR-AUC | `c7358c330807af64323c39bafeec18b7f8a5cc7fe648b2f72a8a19b9a887f973` |
| `extra_first.json`, o de 26/12 | `fbb1f5244576aa292eb9c9d477ee0bcc27263f02baced0401e8a337df74e797a` |
| `alert.json` | `f42637ac4b4ab0e92d85a22519b493fd6bf26fa21f00bde455dfcdec8eb1d6a4` |
| `alert_20261228\alert_confirmation.json` | `343d52baab73465766c2d411eb3d888f9b930bf6ec002132bdf99dca646bb102` |
| `alert_20261228\alert_bellinge_old.npz` | `06e7bccb68de2ddc0c42e0954d21348344080c00150e5333d9ecae30ab994899` |
| `alert_20261228\alert_lombardia_old.npz` | `9efd148cc46dab48907303e150f17b933816ffc49f4f8726359750da86c32724` |
| `test_blue_heart.npz` | `a0efb094c90071ce8114597b95ba0c385352e52b5eeb09e5fdf0b156853c2c2c` |
| `test_uwo.npz` | `a81370006ca10a92cd158a4be36e6b9087ab654fb30de21045f342bb315e421a` |
| `test_bellinge.npz` | `bf4092177fb790a54b8797fdebd8a0b2b3f94324821e764ceb031f08b44ea564` |
| `test_lombardia.npz` | `53516379341321064499705c576aec6173c0fa6e05c25dcfb8b6d1221ca05f8e` |
| `forecast_blue_heart.npz` | `180ae3297f5d8747788cb2121c35b0b48a00a1f5c96fd8455726cfe9693ae08c` |
| `forecast_uwo.npz` | `5231a52ab3d16fba2b35862563cd46bcf31956eecac9e1a6590132b84c65f31d` |
| `forecast_bellinge.npz` | `4cd54f219dd5f3ac3cc34603eff80fc36e26f207d62e6d05c019b123ccc29d08` |
| `forecast_lombardia.npz` | `f9286806532e68732951339227daf335c6f73e4d00c3ee737086e73f48ad13fe` |
