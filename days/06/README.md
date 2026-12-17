# Day 6: Garlands that decorate their own mesh

Three thin garlands heat a Christmas tree, and the mesh finds them by itself, with small triangles stretched along each garland.

- Method: Adaptive linear finite elements with stretched triangles
- Packages: FEniCSx, gmsh
- Conda env: `advent`
- Authors: Théophile Boinnard

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/06/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/06/solve.py
```

The script writes its figure and preview into `days/06/output/`.
