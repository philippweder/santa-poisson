# Day 15: Multigrid melts a snowflake-shaped error, level by level

A V-cycle removes the rough part of a snowflake-shaped error on the fine grid and the smooth part on coarser grids, and the video follows every stage of five cycles.

- Method: Geometric multigrid V-cycles with red-black Gauss-Seidel smoothing
- Packages: jax
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/15/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/15/solve.py
```

The script writes its figure and preview into `days/15/output/`.
