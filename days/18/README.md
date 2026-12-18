# Day 18: Copper snowflakes in a window, seen by a multiscale method

A multiscale finite element method builds its coarse basis functions from local solves on a fine mesh, so snowflakes of high conductivity shape the coarse solution of a heat problem.

- Method: Multiscale finite element method
- Packages: FEniCSx, scipy
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/18/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/18/solve.py
```

The script writes its figure and preview into `days/18/output/`.
