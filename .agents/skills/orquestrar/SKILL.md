---
name: orquestrar
description: Coordinate the project's specialized agents on one research, code or manuscript task. Use when a task needs more than one role, such as finding innovations, implementing a change and reviewing it.
disable-model-invocation: true
argument-hint: <tarefa>
---

# Orchestrate a task

Task: `$ARGUMENTS`. You are the coordinator. Follow `AGENTS.md`; talk to the user in Brazilian
Portuguese. If the task is empty, ask what it is.

## 1. Choose the route

Use the fewest agents that cover the task; each one costs extra usage. Say which you will call.

| Task | Route |
| --- | --- |
| Where to take the research, innovations | state auditor → `research-innovation-scout` → `research-integrity-reviewer` on the shortlist → user chooses |
| Code change | `pipeline-implementer` → `research-integrity-reviewer`, plus `etl-schema-auditor` for data conversion |
| Manuscript | you edit → `manuscript-evidence-checker` |
| Status, planning, stale documents | `project-state-auditor` → you edit |
| New dataset | `/dataset-audit` steps → `pipeline-implementer` → `etl-schema-auditor` |

Start with `project-state-auditor` whenever the task depends on what is finished, unless it was
already audited in this session.

## 2. Delegate

Agents do not see this conversation. Give each one: the goal, the exact paths (including the
worktree that holds the current manuscript), decisions already made, what is out of scope and the
expected output. Run independent read-only reviews in parallel. Only one agent writes a given file.

## 3. Check and integrate

- A report is not proof. Confirm each blocking finding in the file before acting on it.
- When agents disagree, show the evidence of both; do not average opinions.
- The implementer's worktree starts from the local HEAD, without uncommitted changes. Before
  delegating, tell the user if uncommitted work is needed there. Review its diff before
  bringing it into the current branch.
- Send blocking findings back once. If they remain, stop and tell the user.

## 4. Decisions that belong to the user

Stop and ask before: training or evaluation; opening a consulted partition or a new domain; a
protocol or amendment; choosing among innovation proposals; upload or download; commit, push, PR or
merge; contact with authors or partners; submission. The frozen selection is not reopened.

## 5. Report

Give the result, what was checked and how, what could not be verified, and the one decision that
is pending, if any. Record accepted but deferred ideas in `docs/backlog.md`.
