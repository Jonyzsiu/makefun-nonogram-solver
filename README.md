# Nonogram Solver

A nonogram (paint-by-numbers) solver written for make.fun's
["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

One program, `main.ts` (Node 22, no dependencies), answers all 10 instances
of a set in one run. It reads `/input/<id>/puzzle.txt` for each instance and
writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Method

Exact search, budgeted in work (line solves) rather than wall-clock time,
so two runs on the same set write byte-identical output:

1. **Line solving** — a forward/backward dynamic program over each line's
   block placements; every cell all placements agree on is settled, and the
   result is propagated to a fixed point across rows and columns.
2. **Probing** — each unknown cell is tried both ways; a value that
   contradicts is ruled out, and cells both trials agree on are settled.
3. **Lookahead branching** — at a stuck node, the unknown cells of the most
   constrained lines are tried both ways, and the search branches on the cell
   whose worse trial settles the most, recursing on the already-propagated
   trial grids.
4. A puzzle the exact search leaves unsolved is answered with its best
   (propagated) grid in the stated format, so the entry still passes the
   every-instance-answered gate.

## Scores

- Practice set (in the kit): **600,000 / 1,000,000** — instances i001–i006
  solved, i007–i010 (60–70 a side) answered in format. The house baseline
  (line-guess 1.0.0) scores 200,000 on the same set.
- Three further sets drawn from the kit's own generator with fresh seeds
  score 600,000, 600,000 and 500,000.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see `LICENSE`.
