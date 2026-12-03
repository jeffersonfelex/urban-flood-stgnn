# Avaliacao independente: protocolo e acesso

Estado em 24/11/2026: **nao iniciada**. A rodada curta usa apenas treino/validacao
ja existentes. `frozen_selection.json` sera produzido ao final, antes de qualquer
escore externo. Nao ajustar a solucao depois de consultar resultados externos.

## Dados candidatos e evidencia

O registro DataCite do DOI [10.25910/96sa-yk38](https://doi.org/10.25910/96sa-yk38),
consultado em 24/11/2026, identifica quatro dominios: Beaver Lake, Davis CA,
New Orleans e Coogee NSW. Os dois primeiros foram usados na competicao. O
registro e a [pagina dos autores](https://rail.comp.nus.edu.sg/) declaram
CC BY-NC 4.0. Isso nao transfere automaticamente a mesma licenca para nossa
copia antiga da competicao.

Os candidatos preferidos sao os dominios novos New Orleans e Coogee, sem
treino/adaptacao no destino. Sao simulacoes hidraulicas, nao observacoes de campo.
O acesso automatizado a pagina indicada pelo DOI,
`https://ses.library.usyd.edu.au/handle/2123/35562`, retornou HTTP 403. Os arquivos
e o README dessa edicao nao foram adquiridos. Um link publico de download ou
acesso normal pelo titular da conta e necessario para continuar a aquisicao.

O MCP Kaggle consultou `jiayulim/urbanfloodbench`, versao 1 de 09/03/2026:
19.250.199.244 bytes, descricao com somente dois dominios da competicao e licenca
CC BY-NC-ND 4.0. A descricao informa que os alvos do teste oficial nao sao
fornecidos depois dos dez passos iniciais. Nao baixamos esses arquivos, pois
isso nao fornece os novos dominios rotulados de que precisamos.

Inventario local: `ufb_all` e `ufb_all_v1` tem os mesmos 137 pares rede/evento.
Os IDs repetidos bastam para rejeitar a copia como nova evidencia; nao foi
necessario abrir os arrays de teste. As outras pastas `ufb`/`ufb_v1` sao
conversoes por rede da mesma fonte. A fixture sintetica nao confirma pesquisa.
TU Delft continua com a inconsistencia de chuva registrada em B4; nao e uma
substituicao pronta para validacao conjunta 1D-2D.

## Porta de entrada antes do escore

1. Confirmar o congelamento da selecao e os hashes de codigo, pesos e normalizador.
2. Obter README, versao, licenca, checksums publicados e lista completa de arquivos.
3. Definir todos os eventos elegiveis dos dominios novos por regras de duracao,
   observacao e compatibilidade, sem filtrar por desempenho.
4. Auditar unidades SI, passo temporal, datum, definicao de profundidade, atributos
   do grafo, sinais e conectividade 1D-2D. Nunca inferir profundidade a partir dos
   minimos de alvos do novo dominio. Sem base vertical conhecida, o 1D fica bloqueado.
5. Auditar familias/cenarios e hietogramas contra os eventos anteriores. Dominio
   novo nao prova tempestades independentes. Sobreposicoes conhecidas ficam fora
   da coorte primaria ou sao reportadas separadamente como transferencia espacial
   sob forcas conhecidas; origem desconhecida limita a alegacao de independencia.
6. Converter em uma pasta nova, preservando origem e hashes; revisar ETL e integridade.
7. Aplicar pesos e normalizador congelados. Nao fazer fine-tuning, recalibracao,
   troca de hiperparametros ou escolha de sementes no destino.
8. Avaliar profundidade em 15/30/60 min com RMSE, MAE e vies, por evento, rede e
   tipo de no, junto a persistencia e tendencia linear fixa. Comparacoes pareadas
   reamostram familias inteiras; sementes sao promediadas por evento.
9. Preservar tambem resultado desfavoravel e declarar eventual dominio/coorte
   sem dados suficientes. Nenhuma garantia de generalizacao operacional.

A leitura da documentacao e auditoria estrutural nao constitui uma avaliacao
externa concluida. Nao redividir eventos ja examinados e chamar de teste intocado.
