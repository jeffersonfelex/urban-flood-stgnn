# Inventário e auditoria dos datasets

A verificacao de candidatos externos de 24/11/2026 esta em
[avaliacao independente](independent_evaluation.md). A edicao com quatro dominios
foi identificada por metadados publicos, mas seus arquivos novos ainda nao foram
adquiridos (HTTP 403 no repositorio). Nao ha resultado externo confirmado.

Nenhum dataset público foi baixado ou validado nesta entrega. As fontes abaixo são
candidatas de pesquisa; disponibilidade pública não equivale a permissão de redistribuição.
Registrar release, DOI, licença, data, hashes, unidade, datum e eventos na aquisição.

| Fonte | Papel | Evidência e verificação restante |
|---|---|---|
| UrbanFloodBench | Candidato principal 1D–2D | Conectividade acoplada descrita; amostra Kaggle incompleta; confirmar release integral |
| TU Delft Loenen/Tuindorp | Validação 1D e transferência | Simulações SWMM e artefatos disponíveis; conferir licença, famílias e extração |
| SWMM GNN Nodal Depths | Referência autorregressiva | Auditar sobreposição com Tuindorp antes de assumir independência |
| UrbanFloodCast | Complemento de superfície | Benchmark distinto com áreas de Berlim; não assumir drenagem equivalente |
| FloodGNN-GRU | Referência metodológica 2D | Simulação LISFLOOD-FP em Houston; não valida acoplamento 1D–2D por si só |
| UrbanSARFloods | Trabalho futuro | Fora do escopo atual |

Fontes primárias:

- [UrbanFloodBench](https://www.kaggle.com/competitions/urban-flood-modelling/data).
  A página consultada indica CC BY-NC-ND 4.0; conferir as condições da distribuição
  adquirida antes de disponibilizar dados ou derivados.
- [Dados TU Delft](https://doi.org/10.4121/7408b922-3916-4cf2-9fad-afcbabb08bb4).
- [Registro institucional TU Delft](https://research.tudelft.nl/en/datasets/data-for-paper-evaluation-of-graph-neural-networks-for-urban-drai/).
- [UrbanFloodCast](https://github.com/HydroPML/UrbanFloodCast).
- [Artigo FloodGNN-GRU](https://doi.org/10.1017/eds.2024.19).
- [Registro de dados FloodGNN-GRU](https://zenodo.org/records/10787632).
  Conferir também o pacote apontado pela versão publicada do artigo; registros
  diferentes no Zenodo não devem ser presumidos equivalentes.

## Aquisição e aceitação

1. Adquirir a versão completa pela origem, sem copiar dados restritos para o Git.
2. Confirmar geometria, conectividade e orientação das vazões.
3. Distinguir elevação de profundidade; registrar datum e fatores SI.
4. Catalogar famílias de chuva compartilhadas entre eventos, recortes e redes.
5. Extrair tabelas longas, preservando código e configuração de extração.
6. Preencher mapeamento CSV e executar `import-csv` e `validate`.
7. Comparar séries e arestas convertidas com os originais.
8. Medir memória, tempo de treino e cobertura de inundação no piloto.

Sem licença verificável, acesso integral ou conectividade 1D–2D utilizável, registrar
a limitação. Se nenhum candidato sustentar o acoplamento, reduzir a alegação do
artigo para drenagem 1D; não fabricar conexões e apresentá-las como observações.
