---
name: dataset-audit
description: Audit a raw flood dataset before writing an extractor, following docs/datasets.md and the lessons learned in docs/backlog.md. Use when a new dataset appears in data/raw/.
disable-model-invocation: true
argument-hint: <path under data/raw/>
---

# Dataset audit

Audit `$ARGUMENTS` (a folder or file under `data/raw/`). Raw data is read-only: never edit it,
never guess a schema. Write findings to `docs/datasets.md` (and open items to `docs/backlog.md`).

## Checklist

1. **Provenance.** Source URL/DOI, release, date obtained, license (quote it; say if unverified),
   and checksums. Compare md5/sha256 with the repository's published values when they exist.
2. **Safety.** Never load pickles or `.npz` with `allow_pickle=True` blindly. Inspect first with
   `pickletools.genops` or `np.load(..., allow_pickle=False)` and list only field names.
3. **Structure.** Files, shapes, columns, time step, number of events, official splits.
4. **Units and datum.** Unit of every variable (the dataset's own documentation, not assumptions),
   whether levels are elevations or depths, and which datum a depth is measured from.
5. **Forcing consistency.** Check that rain, runoff and flow agree: runoff volume must not exceed
   rain volume; compare the simulator's own report with the input files.
6. **Label sanity.** Positive rate of the flood label per network and split; share of events that
   start already flooded; compare alternative depth definitions before choosing one.
7. **Families.** Whether events share a storm (same start time, same rain series) within and
   across networks. Storm families must never cross partitions.
8. **Missing values.** Share of NaN or blank per variable and which nodes are never observed.
9. **Compatibility.** Time step against the 5-minute contract, node types, edge directions and
   sign conventions of flows.

## Report

Write a short section with: what is usable now, what is blocked and why, every assumption made,
and the numbers behind each claim. Record unresolved decisions in `docs/backlog.md`.
