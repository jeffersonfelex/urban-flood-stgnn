# Manuscrito de trabalho

`main.tex` é um rascunho IEEEtran com os resultados já registrados: seleção na
validação, teste exploratório e transferência espacial somente 2D nos Models 04 e 03.
Requer LaTeX com IEEEtran e BibTeX. A compilação ainda não foi validada (não havia
LaTeX instalado em 04/12/2026).

```text
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`tables/external_transfer.tex` e `figures/external_*.pdf` são gerados por
`python scripts/consolidate_external_results.py --out results/runs/NOVA_PASTA`, que
só lê os resultados congelados e falha se não reproduzir `summary.json` e
`paired.json`. Não edite esses arquivos à mão; gere de novo.

Antes da submissão:

- verificar o template e as regras da conferência;
- completar a matriz de literatura com DOI verificado e artigo lido;
- revisar o texto marcado como PENDING.

Não copiar métricas sintéticas para as tabelas. Não alegar ganho do modelo de
grafos, intervalos por famílias ou validação operacional sem nova evidência.
