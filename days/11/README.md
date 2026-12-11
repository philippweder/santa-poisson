# Day 11: A snow blanket over the presents

Snow weighs on a blanket pinned at the rim, and a variational inequality finds where the blanket rests on four presents and a small tree and where it hangs free.

- Method: Obstacle problem with a semismooth Newton solver
- Packages: FEniCSx, petsc4py, gmsh
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/11/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/11/solve.py
```

The script writes its figure and preview into `days/11/output/`.
