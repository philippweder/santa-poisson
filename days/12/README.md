# Day 12: A charged Christmas tree and the glow of its branch tips

The boundary element method finds how charge spreads over a metal Christmas tree held at a fixed potential, and it piles up at the sharp rims of the branches.

- Method: Boundary element method
- Packages: bempp-cl, gmsh, pyvista
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/12/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/12/solve.py
```

The script writes its figure and preview into `days/12/output/`.
