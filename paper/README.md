# Manuscrito de trabalho (IJCNN 2027)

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
- ler Garzón et al. (2024, 2026) e só então citá-los (marcação PENDING);
- revisar o texto marcado como PENDING e manter o limite de seis páginas;
- se o protocolo híbrido terminar antes do prazo, acrescentar o resultado tal como
  registrado em `decision.json`, inclusive se for negativo.

Não copiar métricas sintéticas para as tabelas. Não alegar ganho do modelo de
grafos, intervalos por famílias ou validação operacional sem nova evidência.
