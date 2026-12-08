# Day 8: A candy cane with stripes of jumping conductivity

A discontinuous Galerkin method solves the Poisson problem on a candy cane whose red and white stripes conduct heat a hundred times differently.

- Method: Discontinuous Galerkin, symmetric interior penalty
- Packages: FEniCSx, gmsh
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/08/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/08/solve.py
```

The script writes its figure and preview into `days/08/output/`.
