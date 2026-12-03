# Profundidade 1D e famílias de chuva: investigação documental

Registrado em 03/12/2026. Item 6 dos próximos passos (B6 em `backlog.md`). Não
calcula escore, não muda a solução congelada e não define referência vertical a
partir dos alvos. O grupo 1D continua bloqueado nos Models 03 e 04.

## Fontes lidas

- Código oficial `Pyrexiaa/urbanfloodbench-2026` (commit 9c0383d) e os notebooks
  de EDA dos modelos 3 e 4.
- Artigo UrbanFloodBench (EMS 2026, 31 páginas): definição das variáveis
  (Tabela 2) e geração dos eventos.
- Brutos do Drive (`urban-flood-stgnn/dataset/raw`): `ShapeFiles.zip` e
  `StaticFiles` dos Models 03 e 04, e o CSV 1D de três eventos (Model_04 eventos
  1 e 10; Model_03 evento 41). Os CSVs dinâmicos foram lidos por acesso parcial
  aos ZIPs, sem baixar nem descompactar a edição.

O verificador é `scripts/audit_drain_1d.py`: ele só lê os arquivos e imprime JSON.

## O que a fonte define

- O alvo do benchmark é o **nível d'água** (`water_level`), isto é, a cota da
  superfície livre no datum do modelo. Vem do HDF do HEC-RAS
  (`Pipe Networks/.../Nodes/Water Surface`). O código oficial nunca calcula
  profundidade 1D; o invert entra apenas como atributo.
- Os atributos estáticos 1D vêm de outra fonte, o shapefile `Nodes_1D`
  (`InvertElev`, `Depth`, `TrrainElev`). Para o artigo, `Depth` é a distância da
  superfície ao invert e `Invert` é a cota interna mais baixa do nó.
- Nenhum documento afirma que o shapefile e a geometria usada pelo HEC-RAS têm
  inverts idênticos.

## Verificações estáticas

| Verificação | Model_03 | Model_04 |
| --- | --- | --- |
| Nós 1D | 65 | 293 |
| CSV estático igual ao shapefile, na ordem FID | sim | sim |
| `surface = invert + depth` (máximo resíduo) | 1e-6 ft | 7e-6 m |
| Invert do nó = menor invert dos condutos ligados | 65/65 | 293/293 |
| Nós com `Depth <= 0` | 10 | 7 |
| Desses, aberturas de bueiro ou exutório | 10/10 | 7/7 |

A profundidade negativa ocorre somente em aberturas de bueiro e no exutório. Ali
`TrrainElev` corresponde ao terreno da saída e pode ficar abaixo do invert do
bueiro. O fenômeno é de definição nesses nós e não indica erro geral de datum.
Os atributos estáticos são coerentes entre si.

## Verificações dinâmicas (diagnóstico, sem escore)

| | Model_04 ev. 1 | Model_04 ev. 10 | Model_03 ev. 41 |
| --- | ---: | ---: | ---: |
| Níveis abaixo do invert (> 1 mm) | 119.204 / 144.449 | 57.898 / 74.129 | 5.241 / 46.865 |
| Nós abaixo do invert em t=0 | 284 / 293 | 284 / 293 | 47 / 65 |
| Mediana de (nível t0 − invert) nesses nós | −0,454 m | −0,454 m | −0,015 ft |
| Pior nó | −8,861 m | −8,861 m | −0,251 ft |
| Mínimo de cada nó = nível em t=0 | sim | sim | não |
| Nós com nível constante | 39 | 28 em ambos | 0 |

1. **Não é permutação de colunas.** O mapeamento oficial `node_1d_mapping`
   (FID → coluna HEC-RAS) já está aplicado nos CSVs. Com a ordem atual, só os 7
   bueiros começam acima do terreno. Aplicar o mapeamento de novo, ou a inversa
   dele, deixa 110 e 107 nós acima do terreno em t=0, sem secar o 1D. Os níveis
   iniciais também não coincidem com o invert de outro nó (10/293, 9 deles o
   próprio nó).
2. **Condição inicial fixa.** No Model_04 o estado em t=0 é idêntico entre os
   eventos 1 e 10, diferença máxima zero, e é o mínimo de cada nó. O nó 257
   (`ECOB16P8090`, invert 67,14 m, terreno 68,22 m) fica constante em 58,28 m. O
   mínimo de −8,86054 m registrado em todos os 85 eventos na auditoria de 26/11
   vem desse estado. Cerca de 70% dos níveis abaixo do invert já variaram desde
   t=0: a água sobe, mas não alcança o invert do shapefile.
3. **Hipótese principal, sem confirmação.** A cota interna usada pelo HEC-RAS
   (geometria do plano ou nível de nó seco) difere do `InvertElev` do shapefile.
   No Model_04 a diferença tem mediana de cerca de 0,45 m e chega a 8,9 m. No
   Model_03 fica em décimos de pé. Isso explica a escala diferente entre os dois
   modelos, mas não prova a causa.

Pelo AGENTS.md e por B6, essas estatísticas não podem virar referência. Usar o
mínimo do alvo ou o nível em t=0 como base 1D seria inferir o datum pelos alvos
externos. A extração antiga (Models 1/2, `build_urbanfloodbench.py`) usa
`min(invert, menor nível simulado)` no treino. Isso não se estende aos domínios
externos.

## Famílias geradoras da chuva

O artigo descreve cerca de 100 eventos sintéticos de projeto por modelo:

- tempos de retorno de 5, 20 e 100 anos;
- durações de 3, 12 e 24 h;
- IDF da NOAA (Models 1–3) ou do BoM australiano (Model 4);
- padrões temporais do ARR Data Hub;
- chuva espacialmente uniforme.

No Model_04 há 37 séries de 493 passos, 25 de 253 e 23 de 145, a cada cinco
minutos. São três comprimentos, compatíveis com as três durações mais um período
de recessão. Isso é inferência, não metadado publicado.

Não há tabela por evento com tempo de retorno, duração, padrão temporal ou local
IDF. Sem ela, os IDs de eventos não definem famílias, e a ausência de formas
normalizadas repetidas não prova independência. Os padrões do ARR variam por
faixa de frequência, então formas distintas são esperadas mesmo com a mesma
origem. A decisão de B6 se mantém: diferenças pontuais, sem intervalos por
famílias e sem alegação de confirmação independente.

## Perguntas aos autores

1. O `InvertElev` do shapefile `Nodes_1D` é a cota usada pelo HEC-RAS? Por que o
   nível inicial fica abaixo dele em 284 de 293 nós no Model_04, até 8,86 m no
   nó `ECOB16P8090`?
2. O que o HDF reporta em `Water Surface` para um nó seco ou na condição inicial?
   Existe datum ou deslocamento próprio da rede 1D?
3. Os CSVs `1d_nodes_dynamic_all.csv` já estão reordenados por `node_1d_mapping`?
   Nossa verificação física indica que sim.
4. Nas aberturas de bueiro e no exutório, `TrrainElev` é o terreno da saída?
   `Depth` negativo é intencional?
5. É possível publicar os metadados por evento (tempo de retorno, duração, ID do
   padrão temporal ARR, ponto IDF) e dizer se o mesmo padrão foi usado em mais de
   um modelo?
6. Existe cópia íntegra ou checksum oficial de `Model_03 DynamicFiles61-70.zip`?

## Consequência

O bloqueio 1D continua. Para desbloqueá-lo é preciso uma das opções:

- resposta dos autores com a cota interna ou o datum;
- acesso à geometria HEC-RAS (`.g##` ou o HDF de geometria) para ler os inverts
  usados pelo modelo.

Qualquer avaliação 1D posterior precisa de protocolo próprio registrado antes
dos escores. Também precisa reportar separadamente os nós de bueiro e exutório.
