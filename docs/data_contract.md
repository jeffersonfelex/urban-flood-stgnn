# Contrato de dados, versão 1

## Manifesto

Um dataset é um diretório com `manifest.json`. Caminhos referenciados devem ficar
dentro desse diretório. NPZ é carregado com `allow_pickle=False`.

```json
{
  "schema_version": 1,
  "units": "SI",
  "source": "DOI ou URL da origem",
  "version": "release e data de obtenção",
  "license": "licença da versão utilizada",
  "vertical_reference": "datum e definição de profundidade",
  "synthetic": false,
  "networks": [{"id": "network_a", "graph": "graph.npz"}],
  "events": [
    {"id": "storm_001", "family": "rainfall_family_001",
     "start": "2020-01-01T00:00:00", "network": "network_a",
     "file": "event_001.npz", "split": "train"}
  ]
}
```

Represente datas em UTC sem offset e com formato ISO consistente. `split` é opcional;
se fornecido, todos os eventos precisam de `train`, `val` ou `test`. Uma família de
chuva não pode aparecer em partições diferentes, mesmo em redes distintas. Preservar
a mesma identidade entre versões, recortes e simulações de uma mesma tempestade.

Sem rótulos oficiais, o código ordena famílias por início e divide aproximadamente
60/20/20, mantendo pelo menos uma família em cada partição. São necessárias três
famílias independentes. Mais eventos são necessários para inferência estatística útil.

## Grafo NPZ

| Campo | Forma | Definição |
|---|---|---|
| `node_ids` | `[N]` | IDs Unicode únicos; sem objetos Python |
| `node_type` | `[N]` | Inteiros: 0 drenagem, 1 superfície |
| `static` | `[N,5]` | Elevação m, declividade, fração impermeável, capacidade m³/s, área m² |
| `edge_index` | `[2,E]` | Índices inteiros origem e destino |
| `edge_type` | `[E]` | 0 drenagem, 1 superfície, 2 drenagem→superfície, 3 superfície→drenagem, 4 reversa de drenagem |
| `edge_attr` | `[E,3]` | Comprimento m, declividade assinada, capacidade m³/s |
| `flood_threshold` | `[N]` | Limiar positivo de profundidade em m |
| `grid_index` | `[N,2]` | Opcional: linha/coluna para CNN; `[-1,-1]` em nós 1D |

Profundidade 1D é medida acima da cota de fundo; o limiar é a diferença entre terreno
e fundo. Profundidade 2D é medida acima do terreno; o limiar inicial é 0,10 m. Não
confundir profundidade com elevação absoluta da água. Não usar o mesmo limiar 1D
arbitrário em todas as redes quando cotas locais estiverem disponíveis.

A topologia é fixa. Mensagens dependem dos estados. Relações reversas são conexões
computacionais: não duplicar vazão física como alvo independente sem registrar a
transformação de sinal. Arestas sem medições de vazão devem receber NaN nos alvos.

Use NaN para atributos desconhecidos. Normalização usa estatísticas do treino,
com desvio 1 para atributos constantes/ausentes. Máscaras acompanham atributos
normalizados; não inventar capacidade, área ou declividade desconhecidas.

## Evento NPZ

| Campo | Forma | Unidade |
|---|---|---|
| `minutes` | `[T]` | Minutos decorridos, uniformes e estritamente crescentes |
| `depth` | `[T,N]` | Profundidade não negativa em m |
| `rain` | `[T,N]` | Intensidade não negativa em m/s |
| `flow` | `[T,E]` | Opcional, vazão assinada em m³/s |
| `velocity` | `[T,E]` | Opcional, velocidade média assinada na direção da aresta, em m/s |
| `volume` | `[T,N]` | Opcional, volume armazenado na célula, em m³ (NaN em nós sem essa grandeza) |

`velocity` e `volume` são rótulos auxiliares: servem só como alvos de treino e avaliação, nunca
como entrada na previsão. Eventos sem eles continuam válidos; as máscaras os excluem da perda.
A vazão, a velocidade e o volume são normalizados por relação (arestas) ou por tipo de nó, com
estatísticas só do treino, porque dutos e células de superfície diferem em ordens de grandeza.
Uma vazão física que atravessa uma conexão 1D–2D deve ser gravada em uma só das duas relações
(`surface_to_drain` ou `drain_to_surface`), com o sinal registrado, para não duplicar o alvo.

Medições ausentes usam NaN. `flow` omitido equivale a ausência de todos os alvos de
vazão. O experimento exige o mesmo intervalo temporal em todos os eventos. Chuva
em mm/h deve ser multiplicada por `1e-3 / 3600`. Chuva acumulada em polegadas por
passo deve ser multiplicada por `0.0254 / (dt_minutes * 60)`.

O carregador verifica formas, IDs, índices e tipos de relações. A auditoria humana
ainda precisa confirmar datum, definição das variáveis, splits, origem e licença.
O importador preserva o mapeamento de conversão e hashes SHA-256 dos CSVs brutos
no manifesto, além dos hashes canônicos registrados por cada experimento.

## Adaptador CSV configurável

Copie `configs/csv_mapping.example.json`. Caminhos brutos são relativos ao campo
`root`, resolvido a partir da localização do mapeamento. O adaptador aceita várias
tabelas de nós, arestas e séries longas por evento.

- `prefix` distingue IDs 1D/2D; prefixos de origem/destino fazem a ligação correta.
- `static` e `attributes` mapeiam nomes canônicos para colunas brutas.
- `factors` converte cada atributo estático para SI.
- `length_factor` converte cotas e limiares; `threshold` aponta para uma coluna de
  profundidade, ou `rim_elevation - base_elevation` define o extravasamento 1D.
- `depth_factor`, `rain_factor` e `flow_factor` convertem medições dinâmicas.
- `depth_mode: "elevation"` subtrai `base_elevation` depois da conversão para metros.
- `minutes_per_time_unit` converte índices/tempos numéricos; `time_format: "datetime"`
  calcula minutos desde o início do evento para timestamps ISO.
- `delimiter` permite CSV separado por ponto e vírgula.
- `velocity`/`velocity_factor` (tabelas de arestas do evento) e `volume`/`volume_factor`
  (tabelas de nós do evento) preenchem os alvos auxiliares; as tabelas de arestas podem ter só
  `velocity`, só `flow`, ou ambos.
- `allow_missing_base: true` deixa NaN a profundidade (e o volume) dos nós sem cota de base,
  em vez de recusar a importação; sem a opção o adaptador continua falhando.
- `depth_tolerance_m` zera profundidades ligeiramente negativas por arredondamento de float32.
- Os arrays dinâmicos são gravados em float32 para conter a memória de centenas de eventos.

Não há junção automática com tabelas externas de timestep. Faça essa transformação
explicitamente se os intervalos não forem uniformes. Valores negativos de profundidade,
IDs desconhecidos e medições duplicadas são rejeitados. O exemplo contém só um evento;
adicione as famílias reais antes de executar um benchmark com três partições.

`merge` combina datasets canônicos de redes distintas, preservando os manifestos de
origem e as famílias de chuva. Ele não resolve diferenças de timestep, atributos ou
licenças. Essas decisões devem ser registradas antes da combinação.
