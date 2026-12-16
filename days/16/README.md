# Day 16: One hundred thousand Christmas lights and the glow around the tree

The fast multipole method adds up the potential of 100,000 charged lights on a Christmas tree at nearly a million points, and the glow appears as nested surfaces of equal potential.

- Method: Fast multipole method
- Packages: fmm3dpy, gmsh, pyvista
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/16/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/16/solve.py
```

The script writes its figure and preview into `days/16/output/`.
