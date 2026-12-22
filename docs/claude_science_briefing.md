# Contexto para uma conversa no Claude Science

Estado em 22/12/2026. Este arquivo resume o projeto para quem não viu as conversas
anteriores. Em caso de dúvida, valem os arquivos citados.

## Primeira mensagem (copie e cole, anexando este arquivo)

> Responda em português. Anexei o contexto do meu projeto de previsão de alagamento
> urbano com grafos. Quero preparar um artigo para o IJCNN 2027. Comece verificando
> a literatura sobre a pergunta central (seção "Novidade"): leia os trabalhos
> próximos e diga o que já foi feito, citando o que leu e até onde leu. Não invente
> resultados, não altere o protocolo aprovado e me avise antes de propor
> experimentos novos.

## Projeto

- Repositório: https://github.com/jeffersonfelex/urban-flood-stgnn, ramo
  `codex/sparse-sensing`.
- Previsão de profundidade de alagamento 15, 30 e 60 minutos à frente, em grafos
  de drenagem e superfície acoplados (UrbanFloodBench, **simulações**, não
  observações de campo). Sem chuva futura.

## Pergunta central atual

Quando só parte da rede tem sensor, o grafo reduz o erro nos pontos sem sensor, em
comparação com métodos sem grafo que recebem as mesmas medições?

## O que já foi feito

- Com todos os pontos medidos, o grafo não se mostrou superior a métodos simples.
- Transferência para duas redes novas (só superfície), RMSE em cm a 15/30/60 min:

| Rede | Persistência | Tendência linear |
|---|---|---|
| Model_04 (85 eventos) | 3,30 / 5,22 / 7,40 | 3,17 / 5,26 / 8,68 |
| Model_03 (87 eventos) | 1,58 / 2,70 / 4,45 | 1,30 / 2,22 / 3,86 |

- Híbrido ST-GNN + XGBoost: **não elegível**. Rodou duas vezes (CPU em 04/12 e GPU
  em outra máquina), embora o manuscrito diga "execução única". Isso ainda precisa
  ser corrigido.

> Desenho em revisão: ver [matched_information_status.md](matched_information_status.md).
> O experimento abaixo não deve ser iniciado.

## Experimento em andamento

- [sparse_sensing_protocol.md](sparse_sensing_protocol.md): aprovado, com emenda 1.
- [sparse_sensing_run.md](sparse_sensing_run.md): roteiro. O treino roda na máquina
  de casa e **ainda não começou**. Nenhum escore existe.
- Sensores em 100%, 10% e 1% dos nós. Comparadores: climatologia, duas
  interpolações, XGBoost com sensores próximos e o modelo sem mensagens (`gru`).
- O grafo "ajuda" só se, com 10%, o erro for ao menos 5% menor que o de cada
  comparador nos mesmos 2 de 3 horizontes, com intervalo de 95% abaixo de zero e
  superfície também melhor.
- Só o treino é usado. Validação e teste ficam fechados. Resultado exploratório.

## Novidade: o que se sabe

| Trabalho | O que faz | Quanto foi lido |
|---|---|---|
| He et al. 2025, J. Hydrology 663:134306 | prevê nível futuro em drenagem com 10% dos nós | só a prévia |
| He et al. 2025, doi 10.1016/j.jhydrol.2025.132681 | reconstrói o nível atual com poucos sensores | só a prévia |
| IGNNK, arXiv 2006.07527 | krigagem indutiva com grafo, sem previsão | inteiro |
| C-STRIDE, arXiv 2609.39005 | campo de profundidade a partir de 6 estações | trechos principais |
| Chu et al. 2026, doi 10.1016/j.wroa.2026.100636 | substituto do SWMM, entradas sem sensores | trechos principais |

Grafo com poucos sensores **não é novo**. A contribuição pretendida é a avaliação:
drenagem e superfície acopladas e comparadores fortes sem grafo.

**Ainda não lidos:** texto completo dos dois He; Liu et al., *Water Research* 308,
126917 (inferência com monitoramento esparso); PubMed 41997102.

**Ideia proposta, não aprovada:** o grafo aprender o erro da interpolação dos
vizinhos, em vez de prever a profundidade do zero. Só pode entrar no protocolo antes
de qualquer resultado.

## Prazos

- IJCNN 2027: 31/01/2027, 4 a 6 páginas, revisão duplo-cega, declarar texto gerado
  por IA.
- Desenvolver até 23/01 e escrever de 24 a 31/01.
- 10/01: se o experimento principal não estiver completo, submeter a versão atual
  corrigida.

## Regras de integridade

Não abrir teste ou validação, não mudar critérios depois de ver resultados, não
alegar significância, validação de campo nem ineditismo sem leitura completa.
