# Plano de pesquisa e roadmap de 12 semanas

## Objetivo e contribuições

Investigar nowcasting de estados hidráulicos e risco de alagamento com ST-GNN em
redes de drenagem e superfície. Foco: generalização entre eventos e redes, sem
dependência de Goiânia e sem propor um sistema completo de gestão urbana.

Pergunta: relações hidráulicas tipadas e mensagens dependentes do estado melhoram
previsão multihorizonte e identificação de pontos críticos sob chuva apenas observada?

- H1: acoplamento 1D–2D melhora previsões nas interfaces; testar sem relações de troca.
- H2: gates dinâmicos melhoram resposta a transientes; comparar com gates estáticos.
- H3: atributos físicos e normalização favorecem transferência; avaliar A→B e B→A.
- H4: aprendizagem conjunta melhora risco; remover a perda de classificação.

Contribuições pretendidas: representação heterogênea com dinâmica nas mensagens;
protocolo causal multihorizonte; avaliação comparativa, transferência e limitações.
A novidade será delimitada pela revisão, pois GNN-GRU, emulação hidráulica e
transferência entre redes já possuem literatura. Não prometer superioridade.

## Fases e dependências

| Fase | Semanas | Entrega e condição de avanço |
|---|---|---|
| Viabilidade | 1–2 | Licenças, dados e protocolo auditados; piloto define custo |
| Dados e referências | 3–4 | Conversão validada, splits e baselines reproduzíveis |
| Framework | 5–6 | Treino estável e rollout sem estados futuros observados |
| Comparação | 7–9 | Baselines, transferência, extremos e ablações com orçamento comum |
| Manuscrito | 10–12 | Resultados rastreáveis, figuras e reprodução em ambiente limpo |

O orçamento computacional permanece em aberto, por escolha do pesquisador. O preset
CPU serve à execução local, sem estabelecer viabilidade do benchmark integral. Medir
custo antes de confirmar o prazo. Escrita e revisão bibliográfica começam na semana 1.

## Arquitetura e avaliação

O [protocolo](protocol.md) fixa entradas, normalização, arquitetura, perdas, calibração,
baselines e métricas. O [contrato](data_contract.md) define as interfaces de dados.
Usar fontes públicas, priorizando acoplamento 1D–2D e validação externa 1D.
Sensoriamento remoto fica fora desta versão.

## Artigo IEEE CCECE

Alvo: CCECE 2027. Oito páginas é uma meta editorial, não um limite oficial confirmado.
O anúncio da IEEE Toronto informa o evento em 23–26 de maio de 2027; prazo, trilha,
anonimização e regras de páginas precisam ser verificados na chamada vigente.
[Anúncio oficial](https://www.ieeetoronto.ca/event/40th-ieee-canadian-conference-on-electrical-and-computer-engineering-ccece-2027/).

Distribuição: introdução/relacionados 1,5 página; método 2; dados/protocolo 1;
resultados/ablações 2; limitações/conclusão 0,5; referências 1. Ajustar à chamada.

Títulos candidatos:

1. A Spatio-Temporal Graph Neural Network Framework for Urban Flood Risk Nowcasting in Stormwater Drainage Networks.
2. Coupled Drainage–Surface Graph Learning for Urban Flood Risk Nowcasting.
3. Evaluating Cross-Network Generalization of Spatio-Temporal Graph Models for Urban Flood Forecasting.
4. Causal Multi-Horizon Urban Flood Nowcasting with Heterogeneous Hydraulic Graphs.

## Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Dados incompletos ou licença incompatível | Auditoria e alternativa 1D com alegação reduzida |
| Custo maior que o disponível | Piloto; retirar extensões secundárias antes das comparações centrais |
| Vazamento temporal | Famílias separadas antes das janelas e testes de causalidade |
| Poucos eventos inundados | PR-AUC, CSI, contagens e intervalos por evento |
| Instabilidade autorregressiva | Métricas por horizonte, picos e trajetórias completas |
| Transferência fraca | Separar ausência de ajuste e adaptação; publicar limites |
| Novidade insuficiente | Matriz de literatura e ablações que isolem contribuições |
| Estados simulados tratados como sensores | Explicitar observabilidade e avaliar sensores ausentes |

## Roadmap

| Semana | Meta verificável |
|---|---|
| 1 | Conferir chamada, fontes, licenças e matriz de literatura |
| 2 | Inspecionar dados, medir piloto e congelar protocolo |
| 3 | Adaptadores, conversões, máscaras e splits auditados |
| 4 | Persistência, GRU e XGBoost com primeira tabela |
| 5 | Grafo heterogêneo, treino de um passo e estabilidade |
| 6 | Rollout e classificação; congelar arquitetura inicial |
| 7 | CNN, GNN, Graph-WaveNet e DCRNN comparáveis |
| 8 | Comparação multihorizonte, três seeds e custo |
| 9 | Transferência, extremos, sensores ausentes e ablações |
| 10 | Figuras, incerteza, interpretação e manuscrito completo |
| 11 | Revisão de alegações e reprodução em ambiente limpo |
| 12 | Correções, adequação à chamada e pacote de submissão |

## Estado da implementação

Software para dados canônicos, conversão CSV, modelos locais, treino, avaliação,
transferência, inferência, sensibilidades e testes implementado. O smoke sintético
verifica integração. Aquisição/auditoria de datasets reais, extração de formatos
brutos, revisão bibliográfica completa, experimentos científicos e submissão permanecem
pendentes. A existência do código não significa conclusão das semanas de pesquisa.
