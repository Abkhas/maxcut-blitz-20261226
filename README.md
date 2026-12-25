# Weighted Max-Cut Blitz — exact SWAR meet-in-the-middle solver

[![make.fun competition](https://make.fun/badge/u-quick-finch-20-6571-weighted-max-cut-blitz-fastest-71dc22eb.svg)](https://make.fun/c/u-quick-finch-20-6571-weighted-max-cut-blitz-fastest-71dc22eb)
[![make.fun rank](https://make.fun/badge/u-quick-finch-20-6571-weighted-max-cut-blitz-fastest-71dc22eb/Abkhas/maxcut-blitz-20261226/rank.svg)](https://make.fun/c/u-quick-finch-20-6571-weighted-max-cut-blitz-fastest-71dc22eb)
[![make.fun reward](https://make.fun/badge/u-quick-finch-20-6571-weighted-max-cut-blitz-fastest-71dc22eb/Abkhas/maxcut-blitz-20261226/reward.svg)](https://make.fun/c/u-quick-finch-20-6571-weighted-max-cut-blitz-fastest-71dc22eb)

Exact maximum cut weight for every graph in the input file
(T up to 32 graphs, N up to 16 vertices, integer weights 1..100),
in pure Python 3.13 standard library.

## How it works

Per connected component:

- Leaves are stripped iteratively — a leaf's only edge is always cut.
- A bipartite remaining core is answered by its total weight.
- Otherwise the core is split into a head half and a free half.
  Head assignments are walked in Gray-code order (one vertex flips
  per step, first head vertex fixed to break mirror symmetry), while
  all free-half assignments live simultaneously as 16-bit lanes of
  one big integer. A head flip updates every free assignment with a
  few C-level big-int operations, and a SWAR threshold test against
  the incumbent best decides whether the exact lane maximum needs
  extracting at all.

The search is exhaustive over both halves, so answers are exact —
verified against brute force on exhaustive small graphs, structured
cases (complete, bipartite, odd/even cycles, stars, disconnected,
isolated vertices) and random 16-vertex graphs.

## Layout

- `main.py` — the whole solver; reads the single file in `/input`
  (or `$MAKEFUN_INPUT_DIR`) and writes the matching `.out` file to
  `/output` (or `$MAKEFUN_OUTPUT_DIR`).
- `LICENSE` — MIT.
