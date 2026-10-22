# Entradas de execução

Use o CLI instalado em vez de duplicar lógica em scripts:

```powershell
uv run python -m urban_flood_stgnn --help
uv run python -m urban_flood_stgnn run --config configs/smoke.json
```

Scripts futuros de extração SWMM/GIS devem preservar unidades, IDs, datum, versão
e famílias de eventos. A lógica reutilizável pertence ao pacote.
