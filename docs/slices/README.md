# Slices

A slice is a self-contained unit of work with a clear goal and a definition of done. It should be
small enough to finish in one or a few sessions. Each slice is a file `NNN-short-name.md`, numbered in creation order.

Workflow:
1. Create the slice from the template below (status `planned`) and link it in `docs/STATE.md`.
2. While working: set status `in progress` and keep the **Log** section current (decisions, problems, commits).
3. When done: fill in **Outcome**, set status `done`, add results to `docs/RESULTS.md`, and update `docs/STATE.md`.

Statuses: `planned` · `in progress` · `blocked` · `done` · `dropped`

## Index
| # | Slice | Status |
|---|---|---|
| 001 | [Refactor v2](001-refactor-v2.md) | done |
| 002 | [Repulsive ensembles](002-repulsive-ensembles.md) | planned |
| 003 | [Rerun QRNN comparison](003-rerun-qrnn-comparison.md) | planned |
| 004 | [Paper writeup](004-paper-writeup.md) | planned |

## Template
```markdown
# NNN: Title
Status: planned | Created: YYYY-MM-DD | Depends on: –

## Goal
One or two sentences: what and why.

## Scope
- In: ...
- Out: ...

## Plan
- [ ] step

## Definition of done
- ...

## Log
- YYYY-MM-DD: ...

## Outcome
(filled in when done: what was achieved, links to runs/commits/RESULTS entries)
```
