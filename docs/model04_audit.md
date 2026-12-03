# Model 04 auditoria anterior ao escore

Recebido em 26/11/2026 em `data/raw/Model_04_Part_1` e `Model_04_Part_2`.
459 arquivos, 19.660.076.391 bytes; 85 eventos, com cinco CSVs por evento.
293 nos 1D, 8.905 celulas 2D, 286 ligacoes 1D, 17.565 ligacoes 2D e
293 conexoes 1D-2D. Nao modificar os brutos nem ajustar modelos nesse dominio.

A configuracao oficial `data_preprocessing/configs/config_1d2d_model4.yaml`
do repositorio https://github.com/Pyrexiaa/urbanfloodbench-2026 declara
`source_units: SI` e intervalo de 300 segundos. Sua copia esta em
`docs/model04_source_config.yaml`. Os PRJs locais declaram GDA94/MGA56 em metros.
Isso nao permite copiar a conversao de pes do extrator antigo.

O registro DOI 10.25910/96sa-yk38 e a pagina https://rail.comp.nus.edu.sg/
informam CC BY-NC 4.0 para a edicao ampliada. Nao ha README, licenca ou hashes
publicados na copia local: nao alegar comparacao com checksums oficiais.
Hashes locais servem para fixar exatamente os arquivos avaliados.

Antes de avaliar, conferir todos os CSVs de nos e timesteps, completude das grades,
passo temporal, valores ausentes e profundidades em relacao a referencias estaticas.
Para 2D, nivel menos min_elevation; para 1D, nivel menos invert_elevation,
sem inferir base a partir dos minimos dos alvos externos. Diferencas negativas
abaixo de -0,0001 m bloqueiam o respectivo grupo; ruido menor e truncado em zero.
Nao remover eventos com base no desempenho. Ausencia de datum verificavel limita
a afirmacao de profundidade 1D; nao apresentar RMSE de nivel como profundidade.

Checar chuva uniforme e repeticoes exatas/proporcionais frente a base antiga.
Mesmo sem repeticoes, a origem das familias de geracao pode continuar desconhecida.
Nesse caso, resultados representam transferencia espacial, nao confirmacao de
independencia das tempestades. Sem vazao lateral/volume na copia atual, um balanco
de massa completo nao pode ser reconstruido.

A selecao congelada e linear_trend, comparada com persistencia. Ambas usam
60 minutos de historico, emissoes a cada 120 minutos e horizontes 15/30/60.
Nao treinar ST-GNN, XGBoost ou escolher outra solucao apos escores externos.
Model 03 permanece separado e sera avaliado posteriormente com as mesmas regras.

## Decisao de escopo antes do primeiro escore

Inspecao estrutural do evento 1 encontrou 119.289 de 144.449 niveis 1D abaixo
do invert estatico por mais de 0,0001 m (minimo -8,86054 m). A profundidade 1D
fica bloqueada integralmente: nao converter essa diferenca em observacoes
faltantes normais, nem mudar a base usando alvos externos. Somente a superficie
pode receber metricas de profundidade nesta etapa; nao reportar grupo `all`.

Ha 104 celulas de area zero sem min_elevation. A mascara geometrica fixa aceita
area positiva e referencia finita, antes de consultar erros, restando 8.801
celulas 2D. As exclusoes devem constar no relatorio. Usar essa mesma mascara para
conferir chuva espacialmente uniforme. No instante inicial do evento 1, a menor
diferenca 2D foi -4,995e-9 m, compativel com ruido numerico. A analise completa
de todos os eventos ainda esta pendente. Nenhuma metrica de previsao foi calculada.

## Auditoria completa e avaliacao em 26/11/2026

A auditoria completa confirmou 85 eventos, zero conflitos materiais 2D e
6.614.157 de 8.174.993 niveis 1D abaixo do invert. A segunda passagem verificou
todos os hashes brutos e reproduziu as 85 conversoes 2D antes de criar um
suplemento exclusivo `cache_binding.json`. O avaliador exige esse suplemento
e valida hashes de auditoria, inventario e caches antes dos escores.

Foram avaliadas 1.128 janelas de superficie, sem ajuste ou treino no destino.
RMSE macro por evento (cm): persistencia 3,299/5,223/7,401 e tendencia linear
3,174/5,263/8,683 em 15/30/60 minutos. A vantagem nao e uniforme nos horizontes.
Nao houve correspondencias com chuvas antigas normalizadas pelo pico e
arredondadas a cinco casas. Isso nao comprova independencia das familias.
Foram removidos intervalos de confianca da analise principal, pois IDs de evento
nao confirmam familias geradoras. `paired.json` tem apenas diferencas pontuais.

Os resultados, metricas por evento, protocolo e verificacao estao em
`results/runs/model04_surface_transfer_20261126` no checkout principal.
Os caches (~587 MB) ficam em `results/runs/model04_audit_20261126`.
Nao sao datasets canonicos de grafos nem dados para retreino.
