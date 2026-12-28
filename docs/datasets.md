# Inventário e auditoria dos datasets

A verificacao de candidatos externos de 24/11/2026 esta em
[avaliacao independente](independent_evaluation.md). Os dois dominios novos da
edicao ampliada foram adquiridos depois: Model 04 (abaixo e em
[model04_audit](model04_audit.md)) e Model 03 ([model03_audit](model03_audit.md)).

O UrbanFloodBench da competição foi convertido para o formato canônico. A auditoria abaixo
trata da profundidade 2D nessa versão. Disponibilidade pública não equivale a permissão de
redistribuição.
Registrar release, DOI, licença, data, hashes, unidade, datum e eventos na aquisição.

| Fonte | Papel | Evidência e verificação restante |
|---|---|---|
| UrbanFloodBench | Dataset principal 1D–2D | Edição da competição convertida, com 137 eventos rotulados; datum e licença da cópia local seguem parcialmente documentados |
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

## Auditoria da profundidade 2D do UrbanFloodBench

Auditoria de 17 de novembro de 2026 sobre os CSVs de `Dataset_Rerelease`, obtido em
12 de novembro de 2026, com os 84 eventos marcados como `train` no manifesto de
`ufb_all`. O cruzamento usa `node_idx` entre `2d_nodes_static.csv` e
`2d_nodes_dynamic_all.csv`. Foram exigidos área positiva e valores finitos para
nível, elevação mínima e volume. As duas medidas em metros são
`(water_level - min_elevation) × 0,3048` e `(water_volume / area) × 0,3048`,
usando as unidades em pés, pés quadrados e pés cúbicos.

| Checagem no treino | Model_1 | Model_2 |
|---|---:|---:|
| Eventos | 43 | 41 |
| Registros célula × instante válidos | 38.929.040 | 43.045.887 |
| Registros excluídos pelo filtro estático | 126.120 | 0 |
| Registros válidos com volume positivo | 37.961.461 | 42.319.356 |
| Volume positivo e média acima da profundidade local em mais de 0,1 mm | 0 | 0 |
| Volume zero e profundidade local acima de 0,1 mm | 37 | 0 |
| Registros válidos acima de 10 cm pela profundidade local | 15,64% | 65,17% |
| Registros válidos acima de 10 cm pela profundidade média | 3,08% | 17,38% |
| Eventos com maioria das células acima de 10 cm no instante 0, pela profundidade local | 7 | 24 |
| Eventos com maioria das células acima de 10 cm no instante 0, pela profundidade média | 0 | 0 |

No `Model_2/event_1`, as 4.299 células têm volume positivo no instante 0, com
chuva registrada igual a zero. Nesse instante, 2.372 células excedem 10 cm pela
profundidade local e 60 pela média. O pacote local contém CSVs e shapefiles. Os
arquivos de projeção identificam o sistema horizontal, e a checagem local não
encontrou os planos ou resultados HDF do HEC-RAS para confirmar a referência
vertical e a inicialização diretamente.

O Kaggle usa `water_level` como alvo oficial e descreve o campo 2D como
profundidade ou elevação da água. O manual do HEC-RAS descreve uma elevação da
água por célula e uma relação elevação–volume baseada no relevo interno. Sob a
hipótese de datum comum, os dados de treino são consistentes com a interpretação
`water_level - min_elevation` como profundidade acima do ponto mais baixo da
célula. `water_volume / area` é a lâmina equivalente sobre a área total da
célula. [Kaggle](https://www.kaggle.com/competitions/urban-flood-modelling/data) ·
[Manual do HEC-RAS](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/latest/entering-and-editing-geometric-data/2d-flow-areas)

Para a comparação com o Kaggle, a definição operacional mantém a transformação
reversível da ETL e o volume como auxiliar opcional. O limiar de 10 cm acima
do ponto mais baixo descreve excedência local. A taxa correspondente não mede a
fração de área alagada. A confirmação externa do datum e da origem do volume
inicial segue em [B1](backlog.md#b1-definição-da-profundidade-2d-no-urbanfloodbench).
O [registro acadêmico](https://doi.org/10.25910/96sa-yk38) descreve uma edição
de quatro domínios, com CC BY-NC 4.0 segundo o [laboratório organizador](https://rail.comp.nus.edu.sg/).
A correspondência dessa licença com os arquivos locais da competição segue pendente.

Os eventos do UrbanFloodBench são saídas de simulações hidráulicas públicas.
O piloto usa esses eventos como referência do simulador. A marca `synthetic: false`
no manifesto distingue essa fonte da fixture sintética do software.

### Famílias de chuva no UrbanFloodBench

Os 137 eventos rotulados têm chuva uniforme e valores finitos nas células 2D de
área positiva. Os 12 elementos de área zero do `Model_1` foram excluídos dessa
checagem. O horário inicial é o mesmo nos 137 eventos e não identifica famílias.

Foi extraído um hietograma por evento, removendo apenas os zeros iniciais e finais.
Foram encontradas 137 séries distintas com arredondamento a 12 casas decimais em
m/s. A divisão pelo pico de cada evento, com arredondamento a cinco casas, também
resultou em 137 séries distintas. Nenhuma repetição exata ou proporcional foi
detectada entre treino, validação e teste.

O manifesto mantém 79 grupos, incluindo 58 pares de mesmo número nas duas redes.
Os pares permanecem na mesma partição por cautela, pois séries distintas ainda
podem ter sido geradas a partir de um mesmo cenário. A auditoria não identifica
famílias de geração que dependam de parâmetros ausentes dos CSVs. O
`validate` aprovou os 137 eventos, com 84 no treino, 28 na validação e 25 no teste.

## Aquisição e aceitação

### Model 04 recebido em 26/11/2026

A edição em `data/raw/Model_04_Part_1` e `Model_04_Part_2` contém 459 arquivos
(19.660.076.391 bytes), com 85 eventos completos de cinco CSVs cada. São
simulações públicas. Há 293 nós 1D e 8.905 células 2D. A
[configuração oficial do Model 04](https://github.com/Pyrexiaa/urbanfloodbench-2026/blob/main/data_preprocessing/configs/config_1d2d_model4.yaml)
declara SI e passo de 300 segundos; os PRJs locais declaram GDA94/MGA56 em metros.
Não aplicar a conversão de pés da edição antiga. A edição ampliada é declarada
CC BY-NC 4.0 no registro DOI 10.25910/96sa-yk38 e na página dos autores;
a cópia local não trouxe README ou checksums oficiais.

A auditoria dos 85 eventos encontrou 37 séries de 493 instantes, 25 de 253 e
23 de 145. Foram calculados hashes locais para todos os arquivos, sem alegar
comparação com checksums do publicador. O produto compacto de aproximadamente
587 MB é um cache de auditoria/avaliação de baselines, não um dataset canônico
de grafos. A chuva é mantida em unidade nativa para comparar formas; não é
usada como entrada dos previsores nem declarada como m/s.

Escopo aceito: superfície com `water_level - min_elevation`, em metros. A máscara
geométrica prévia exclui 104 células de área zero sem elevação mínima, IDs
8801–8904, mantendo 8.801 células. Não houve diferença abaixo de -0,0001 m
nos alvos 2D auditados; ruído menor é truncado em zero e valores ausentes
continuam mascarados. Os caches preservam IDs, referências estáticas e áreas.

Profundidade 1D bloqueada: 6.614.157 de 8.174.993 observações ficam abaixo do
invert estático por mais de 0,0001 m. Não inferir uma base dos mínimos dos alvos
externos nem descartar silenciosamente essas observações para calcular métricas.
É necessário esclarecer referência vertical, definição ou mapeamento 1D.

A avaliação autorizada usa a tendência linear congelada e persistência,
histórico de 12 amostras, stride 24 e horizontes 15/30/60 minutos. Não há treino,
calibração ou seleção no destino. A independência das famílias de geração
permanece desconhecida: reportar transferência espacial 2D, diferenças pontuais
pareadas e nenhuma inferência de significância por bootstrap de eventos.
Os arquivos em `results/runs/model04_audit_20261126` registram a auditoria;
um suplemento exclusivo vincula hashes dos caches após uma segunda comparação
integral com os CSVs brutos. Não alterar os arquivos de origem.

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

## Dados medidos em campo: candidatos, 23/12/2026

Busca pedida pelo usuário para um caso real, de preferência na Itália (IAHR 2027, em Bari). Foram
lidos só registros, catálogos e metadados; **nenhum dado foi baixado nem treinado**. Usar qualquer um
exige protocolo próprio antes do primeiro escore.

| Fonte | O que mede | Período e passo | Licença e tamanho | Serve para |
|---|---|---|---|---|
| [Blue Heart](https://doi.org/10.5281/zenodo.20699634), Eastbourne, Reino Unido | 398 níveis no esgoto, 58 em cursos d'água, 15 bocas de lobo com limiar de alagamento, 15 pluviômetros; nós e ligações da rede | 09/11/2021 a 30/04/2026; esgoto e chuva a cada 15 min; ao menos 400 medidores por 26 meses | CC BY 4.0; 0,68 GB | repetir o estudo inteiro: esconder sensores, tirar a chuva, religar a rede |
| [UWO](https://doi.org/10.25678/000C5K), Fehraltorf, Suíça | 124 sensores de chuva, nível, vazão e temperatura; modelo SWMM | 2019 a 2021; 1 a 5 min | CC0; 119 GB em SQLite | segunda rede, com extração por partes |
| [Bellinge](https://doi.org/10.11583/DTU.c.5029124), Dinamarca | 13 níveis, 1 vazão, 3 pluviômetros, 2 radares; modelos SWMM e MIKE | 2010 a 2021 | CC BY 4.0; chuva só para uso não comercial; sensores 0,4 GB | série longa, poucos pontos |
| [FloodNet](https://data.cityofnewyork.us/d/aq7i-eu5q), Nova York | lâmina d'água na rua: 3.829 eventos em 325 sensores | 11/2020 a 11/2026; 1 min | licença não informada nos metadados | superfície; só publica os eventos acima de 10 mm, sem rede nem chuva |
| [ARPA Lombardia](https://www.dati.lombardia.it/d/3e8b-w7ay), Milão, **Itália** | nível de rios urbanos; 7 sensores nas províncias de Milão e Monza, entre eles o de Milano Niguarda (3118) | 3118: 10/2013 a 12/2024, sem falhas marcadas; 10 min | CC0; por API | caso italiano de previsão no tempo; poucos pontos para testar o grafo |
| [Passagens inferiores alagadas](https://doi.org/10.5281/zenodo.14330681), **Itália** | 1.439 ocorrências, sem série de nível | 1942 a 2023 | CC BY 4.0 | contexto e introdução, não treino |
| [Protezione Civile Puglia](https://protezionecivile.regione.puglia.it/richiesta-dati-meteo-idrometrici), **Bari** | chuva e níveis da rede regional | sob pedido | grátis para universidades e centros de pesquisa; pago para particulares | caso local, se houver vínculo institucional |

- **Não foi encontrada** rede de esgoto italiana com níveis medidos e abertos. Os estudos de Bolonha
  (Fossolo), Palermo e Catânia usam medições próprias, sem depósito público localizado.
- Blue Heart: o artigo dos dados ainda está em revisão ([essd-2026-569](https://doi.org/10.5194/essd-2026-569)).
  Os pluviômetros começam entre 02 e 07/2024, e as bocas de lobo, em 30/06/2025. Mediana de 6,9% de
  falhas por medidor. Níveis de esgoto em mm, sem referência vertical conferida.
- Diferenças em relação ao UrbanFloodBench: contínuo em vez de eventos, 15 min em vez de 5, um só
  lugar, nível em vez de profundidade na superfície. Eventos e famílias teriam de ser definidos.

### Cópia no Google Drive

O usuário pediu, em 23/12/2026, todos estes dados na pasta da pesquisa. O notebook
[copiar_dados_medidos.ipynb](https://colab.research.google.com/drive/1zWMITr1PyJ2dW4b6wyaXCZ-NyVsIaTNF),
em `urban-flood-stgnn` no Drive, copia direto das fontes para `dataset/medidos`: 181 arquivos, cerca de
144 GB, dos quais 120 GB são do UWO. Inclui ainda, em `graz_austria` e `lulea_suecia`, dois conjuntos
pequenos (CC BY 4.0) de esgoto e de chuva e vazão: [Graz](https://doi.org/10.5281/zenodo.15783832) e
[Luleå](https://doi.org/10.5281/zenodo.3931582). Tamanho e hash são conferidos quando a fonte os publica;
Lombardia e FloodNet não publicam hash. A existência dos dados no Drive só vale com o
`proveniencia_*.csv` gravado pelo notebook. Puglia fica de fora, porque depende de pedido.

Situação em 23/12/2026: `proveniencia_20261223_232832.csv` registra 159 de 163 arquivos (24,6 GB), tudo
menos o UWO. Os 57 MD5 publicados pelas fontes coincidem com os do Drive. Faltam
`Underpasses_Dataset_2024.qmd`, `sensores.csv` do FloodNet, `chuva_8692_ate_2010.csv` e
`chuva_14712_ate_2010.csv` (este último vazio na fonte); rodar a célula de novo busca só esses.

O UWO terminou às 22h36 do mesmo dia: `proveniencia_20261224_013649.csv` registra os 18 arquivos
(120,6 GB). Os 14 SHA-256 publicados coincidem com os do Drive; a fonte não publica o hash dos outros
quatro, todos pequenos. No total há 177 de 181 arquivos, e só faltam os quatro listados acima.

**Cópia completa em 25/12/2026:** `proveniencia_20261225_233129.csv` registra 163 de 163 arquivos, sem falhas, e
trouxe os quatro que faltavam. O Drive tem agora os 181 arquivos (145,17 GB). Os 58 hashes publicados
pelas fontes neste registro coincidem com os do Drive. `chuva_14712_ate_2010.csv` tem só o cabeçalho, porque a
fonte não tem leituras desse sensor até 2010.

Cópia local de parte do Blue Heart (esgoto, chuva, rede e índice), em
`C:\Users\matur\urban-flood-work\datasets\blue_heart`, tirada do Drive com `rclone copy`. Examinada só na
estrutura até então; as regras de uso estão em [real_data_protocol.md](real_data_protocol.md).

**Formato único, 25/12/2026.** `scripts/convert_measured_levels.py` leva Blue Heart, UWO, Bellinge e Lombardia ao
mesmo passo de 15 min, em `C:\Users\matur\urban-flood-work\datasets\medidos_15min`, com o SHA-256 de cada saída
num `.json` ao lado. Do UWO, uma célula do notebook extrai só nível e chuva dos bancos de cada ano para
`uwo_extrato`, no Drive; a tabela `person`, com nomes e e-mails, não é extraída.

**Anos antigos, 28/12/2026.** O mesmo programa converteu Odense de 01/08/2010 a 10/05/2015 e Milão de 01/07/2014 a 31/12/2018
(`bellinge_old.npz` e `lombardia_old.npz`), só para confirmar o [aviso ajustado](alert_protocol.md). Com as datas novas como opção,
os arquivos originais das duas cidades saem idênticos.

Uma auditoria da conversão achou seis defeitos, corrigidos antes de calcular qualquer erro de previsão: canos paralelos
somados na distância pela rede, um sensor parado e ecos falsos na UWO, chuva de Bellinge espalhada antes da basculada, um
degrau falso de 40 mm num medidor de Bellinge e leituras acima de 10 m no Blue Heart. Depois disso, as distâncias pelos
canos foram refeitas por outro programa em 3.684 pares, sem diferença, e nenhuma chuva de Bellinge ficou adiantada.
