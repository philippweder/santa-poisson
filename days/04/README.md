# Day 4: A snowman with warm buttons

Linear finite elements solve the Poisson problem on a snowman whose three buttons give off heat, and the solution is drawn as a surface above the snowman.

- Method: Linear Lagrange finite elements
- Packages: FEniCSx, gmsh, pyvista
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/04/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/04/solve.py
```

The script writes its figure and preview into `days/04/output/`.
