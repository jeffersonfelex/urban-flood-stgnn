# Mensagem aos autores do UrbanFloodBench (rascunho, não enviada)

Preparada em 07/12/2026 a partir de `drain_1d_audit.md` e `model03_audit.md`. Cobre os
três pontos pendentes: profundidade 1D, famílias de chuva e os 10 eventos do Model_03.

**Para:** autor correspondente do artigo (DOI 10.1016/j.envsoft.2026.107154). Conferir o
e-mail na primeira página do PDF. A alternativa é abrir uma *issue* no repositório
`Pyrexiaa/urbanfloodbench-2026`, que é pública.

**Assunto:** UrbanFloodBench: 1D invert datum, per-event storm metadata and a truncated
Model_03 archive

---

Dear UrbanFloodBench authors,

We are using the Model_01 to Model_04 simulations in a study of causal short-horizon
depth nowcasting, and we would be grateful for help with three points.

**1. 1D water levels below the node invert**

In Model_04, 284 of 293 1D nodes start with `water_level` below `InvertElev` from the
`Nodes_1D` shapefile, by up to 8.86 m (node `ECOB16P8090`). The initial state is identical
across the events we compared. Model_03 shows the same pattern with offsets of a few
tenths of a foot.

- Is `InvertElev` in the shapefile the invert used by HEC-RAS?
- What does `Water Surface` report for a dry node or at the initial condition? Does the
  1D network have its own datum or offset?
- Are the `1d_nodes_dynamic_all.csv` columns already reordered with `node_1d_mapping`?
- At culvert openings and the outfall, is `TrrainElev` the terrain at the outlet, and is a
  negative `Depth` intended?
- If possible, could you share the HEC-RAS geometry file or the inverts it uses?

**2. Per-event storm metadata**

Could you publish, for each event ID, the return period, duration, ARR temporal pattern ID
and IDF location? We would also like to know whether the same pattern was used in more
than one model. Without this we cannot group events into storm families for uncertainty
estimates.

**3. Truncated Model_03 archive**

Our copy of `DynamicFiles61-70.zip` for Model_03 (2,600,730,624 bytes) has no central
directory and cannot be opened. The missing event IDs appear to be 8, 11, 12, 47, 52, 55,
58, 60, 64 and 90. Could you check the file in the official source and publish a checksum?

Thank you very much.

Best regards,
[nome]
[afiliação]

---

## Se houver resposta

- Inverts ou datum: qualquer avaliação 1D precisa de protocolo próprio antes dos escores.
- Metadados de eventos: intervalos por família nos Models 03 e 04 seriam uma análise
  nova, declarada como posterior aos escores.
- Arquivo íntegro: avaliar os 10 eventos exige protocolo separado, sem mudar a solução.
  Baixar o arquivo (cerca de 2,6 GB) precisa de autorização.
