"""Build paired result tables from saved reports without loading checkpoints or raw data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from urban_flood_stgnn.experiment import COMPARISONS, compare


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value) -> str:
    return "NA" if value is None else f"{value:.6g}"


def analyze(
    run: Path, output: Path, baseline: str = "persistence", candidate: str = "stgnn"
) -> Path:
    """Require complete configured seeds; report event means and existing family-bootstrap CIs.

    Depth RMSE is in metres. Differences are candidate minus baseline. No test thresholds,
    model parameters, or upstream results are changed. The output directory must be new.
    """
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    provenance = _read(run / "provenance.json")
    config = provenance["config"]
    summary = _read(run / "summary.json")
    expected_reports = {f"{m}_seed{s}" for m in config["models"] for s in config["seeds"]}
    if set(summary) != expected_reports:
        raise ValueError("summary does not contain every configured model and seed")
    if baseline == candidate or any(m not in config["models"] for m in (baseline, candidate)):
        raise ValueError("select two different models from the saved configuration")
    seeds = sorted(config["seeds"])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("configured seeds must be nonempty and unique")
    horizons = sorted(str(h) for h in config["horizons_minutes"])
    test_events = {(e["network"], e["event"]): e["family"] for e in provenance["splits"]["test"]}
    if not test_events or len(test_events) != len(provenance["splits"]["test"]):
        raise ValueError("test identities must be nonempty and unique")
    reports, values = {}, {}
    for model in (baseline, candidate):
        paths = sorted(run.glob(f"{model}_seed*/report.json"))
        if {p.parent.name for p in paths} != {f"{model}_seed{s}" for s in seeds}:
            raise ValueError(f"missing or unexpected seed reports for {model}")
        reports[model], values[model] = [], {}
        for path in paths:
            report = _read(path)
            if path.parent.name != f"{report['model']}_seed{report['seed']}":
                raise ValueError("report identity differs from its directory")
            if report["synthetic"] != provenance["synthetic"]:
                raise ValueError("inconsistent synthetic fixture labels")
            events = report["events"]
            if any("family" not in e for e in events):
                raise ValueError("report predates family records; rerun the experiment")
            identities = {(e["network"], e["event"]): e["family"] for e in events}
            if identities != test_events or len(events) != len(test_events):
                raise ValueError("report test events or families differ from provenance")
            reports[model].append(report)
            for event in events:
                if sorted(event["horizons"]) != horizons:
                    raise ValueError("report horizons differ from the saved configuration")
                for horizon, metrics in event["horizons"].items():
                    for name, (section, key, _) in COMPARISONS.items():
                        value = metrics[section][key]
                        if value is not None and not math.isfinite(value):
                            raise ValueError("nonfinite metrics must be represented as null")
                        identity = (event["network"], event["event"], horizon, name)
                        values[model].setdefault(identity, []).append(value)
        values[model] = {
            key: fmean(v for v in rows if v is not None)
            if any(v is not None for v in rows)
            else None
            for key, rows in values[model].items()
        }

    paired = compare(run / baseline, run / candidate)
    rows = []
    for network in ["all", *sorted({network for network, _ in test_events})]:
        for horizon in sorted(horizons, key=int):
            for metric in COMPARISONS:
                pairs = [
                    (value, values[candidate][key])
                    for key, value in values[baseline].items()
                    if key[2:] == (horizon, metric)
                    and (network == "all" or key[0] == network)
                    and value is not None
                    and values[candidate][key] is not None
                ]
                rows.append(
                    {
                        "network": network,
                        "horizon_minutes": int(horizon),
                        "metric": metric,
                        "baseline_mean": fmean(a for a, _ in pairs) if pairs else None,
                        "candidate_mean": fmean(b for _, b in pairs) if pairs else None,
                        "difference": fmean(b - a for a, b in pairs) if pairs else None,
                        "paired_events": len(pairs),
                    }
                )

    lines = [
        "# Análise de resultados",
        "",
        "FIXTURE SINTÉTICA: verificação de software; não é evidência científica."
        if provenance["synthetic"]
        else "Dados externos: conferir fonte, simulação, unidades e limitações na proveniência.",
        "",
        f"Execução: `{run}`. Baseline: `{baseline}`. Candidato: `{candidate}`.",
        f"Sementes completas: {seeds}. Eventos de teste: {len(test_events)}.",
        "",
        "Média das sementes em cada evento, seguida de média dos eventos pareados.",
        "As duas médias de cada linha usam os mesmos eventos com métrica definida.",
        "RMSE em metros; CSI e PR-AUC sem unidade. Ausências são NA, nunca zero.",
        "",
        "| Horizonte (min) | Métrica | Baseline | Candidato | Delta | IC95% | Eventos / famílias |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in (r for r in rows if r["network"] == "all"):
        cell = paired["horizons"][str(row["horizon_minutes"])][row["metric"]]
        interval = ", ".join(_number(v) for v in cell["ci95"]) if cell["ci95"] else "NA"
        lines.append(
            f"| {row['horizon_minutes']} | {row['metric']} | {_number(row['baseline_mean'])} | "
            f"{_number(row['candidate_mean'])} | {_number(cell['mean'])} | [{interval}] | "
            f"{cell['events']} / {cell['clusters']} |"
        )
    lines += [
        "",
        "Delta = candidato - baseline: negativo favorece o candidato no RMSE; "
        "positivo no CSI/PR-AUC.",
        "O IC95% vem de 1.000 reamostragens de famílias de tempestades (semente 7).",
        "Intervalo contendo zero: direção inconclusiva neste procedimento. "
        "Não equivale a igualdade.",
        "Sem correção de multiplicidade; interpretar horizontes e métricas em conjunto.",
        "As linhas por rede em metrics.csv são descritivas e não possuem intervalos próprios.",
        "Os intervalos por modelo em summary.json não testam diferenças entre modelos.",
        "",
        "## Calibração e custo por semente",
        "",
        "Limiar de probabilidade escolhido na validação, congelado para teste.",
        "Não confundir com o limiar físico de profundidade por nó.",
        "Memória é a leitura do processo registrada pelo executor; "
        "não é memória isolada do modelo.",
        "",
        "| Modelo | Semente | Limiar | Treino (s) | Memória registrada (GiB) |",
        "|---|---|---|---|---|",
    ]
    for model, model_reports in reports.items():
        for report in sorted(model_reports, key=lambda r: r["seed"]):
            lines.append(
                f"| {model} | {report['seed']} | {_number(report['threshold'])} | "
                f"{_number(report['training_seconds'])} | "
                f"{_number(report['peak_process_memory_bytes'] / 2**30)} |"
            )
    lines += [
        "",
        "## Antes de interpretar",
        "",
        "Conferir configurações e limitações em provenance.json, inclusive referências verticais,",
        "licença, disponibilidade de estados simulados e hipótese de famílias entre redes.",
        "O relatório valida consistência dos artefatos, não comprova a validade dessas hipóteses.",
        "Preservar as métricas de superfície separadas das métricas de todos os nós.",
        "Não selecionar configuração, sementes ou limiares com base nestes resultados de teste.",
        "",
    ]
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("comparison.json", paired), ("provenance.json", provenance)):
        (output / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return output


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", default="persistence")
    parser.add_argument("--candidate", default="stgnn")
    args = parser.parse_args(argv)
    print(analyze(args.run, args.output, args.baseline, args.candidate))


if __name__ == "__main__":
    main()
