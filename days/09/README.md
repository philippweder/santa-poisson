# Day 9: A Koch snowflake cut out of a plain mesh

Cut finite elements solve the Poisson problem in a Koch snowflake laid over a plain triangle mesh, with Nitsche's method on the edge and a ghost penalty on the cut cells.

- Method: Cut finite elements
- Packages: CutFEMx, FEniCSx, shapely
- Conda env: `advent-cut`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/09/

## Run it

Create the `advent-cut` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent-cut python days/09/solve.py
```

The script writes its figure and preview into `days/09/output/`.
