# Artigo e seus arquivos

O alvo atual é o **42º IAHR World Congress** (Bari, 28/06 a 02/07/2027): resumo até 15/01/2027 e artigo completo opcional,
de até oito páginas, entre 16/01 e 15/03/2027. O texto completo desse artigo ainda não foi escrito.

## Tabelas e figuras do artigo do IAHR

`python scripts/paper_results.py` refaz todas a partir dos arquivos pequenos de `results/`, sem dados nem treino. Não edite as
tabelas à mão. O matplotlib está no ambiente `urban-flood-cuda` ([roteiro](../docs/real_data_run.md)).

| Arquivo | Conteúdo |
|---|---|
| `tables/matched_errors`, `matched_comparisons` | simulações: erros por método e comparações pareadas |
| `figures/matched_map` | simulações: melhor método por condição de sensores e chuva (descritivo) |
| `tables/measured_sites` | as quatro cidades: o que foi medido, anos, medidores e chuvas |
| `tables/measured_errors`, `measured_comparisons`, `measured_measures` | quatro cidades: erros e parte recuperada do medidor, comparações, F1, CSI, ROC-AUC e PR-AUC |
| `tables/measured_alert` | aviso de nível alto, com o limite escolhido no treino |
| `figures/method` | desenho do método: o que o modelo recebe, o medidor escondido e a previsão; as formas não são dados |
| `figures/measured_value` | redução do erro por fonte de informação e por modelo, com intervalos |
| `figures/measured_events` | um evento por cidade |

O evento de cada cidade em `measured_events` não foi escolhido à mão: entre os pares de evento e medidor com nível alto, é o de erro
mediano. Em Odense a regra caiu num poço de bombas, onde o nível sobe e desce com a bomba e o modelo não acompanha.

## Rascunho anterior (IJCNN 2027)

`main.tex` é o rascunho para o IJCNN 2027 (Cape Town, 14–18/06/2027). A chamada pede
artigos completos de no máximo seis páginas no formato IEEE de duas colunas para
conferências; o prazo de artigos regulares é 31/01/2027 e a notificação, 15/03/2027.
Conferir no site do IJCNN 2027 o modelo oficial, se a revisão é cega e as regras de
referências e de PDF eXpress quando forem publicadas.

O texto usa a classe `IEEEtran` (modo `conference`), disponível no TeX Live e no
Overleaf. Compilação:

```text
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

No Overleaf, enviar o ZIP com `main.tex`, `references.bib`, `figures/` e `tables/` na
raiz (Novo projeto → Enviar projeto) e compilar com pdfLaTeX.

`tables/external_transfer.tex` e `figures/external_*.pdf` são gerados por
`python scripts/consolidate_external_results.py --out results/runs/NOVA_PASTA`, que
só lê os resultados congelados e falha se não reproduzir `summary.json` e
`paired.json`. Não edite esses arquivos à mão; gere de novo.

Antes da submissão:

- preencher autores e afiliações conforme a regra de revisão do IJCNN;
- revisar o texto marcado como PENDING e manter o limite de seis páginas;
- se o protocolo híbrido terminar antes do prazo, acrescentar o resultado tal como
  registrado em `decision.json`, inclusive se for negativo.

Não copiar métricas sintéticas para as tabelas. Não alegar ganho do modelo de
grafos, intervalos por famílias ou validação operacional sem nova evidência.
