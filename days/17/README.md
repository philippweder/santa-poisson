# Day 17: A Nordic sweater, knitted fine and averaged

Periodic homogenisation replaces the knit of a Nordic sweater by one constant conductivity matrix, found on a single snowflake cell, and the two solutions are compared.

- Method: Periodic homogenisation
- Packages: FEniCSx, dolfinx_mpc, scipy
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/17/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/17/solve.py
```

The script writes its figure and preview into `days/17/output/`.
