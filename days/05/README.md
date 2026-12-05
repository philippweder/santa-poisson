# Day 5: A snow globe of a few curved elements

Degree-5 finite elements on a few curved triangles solve the Laplace equation inside a snow globe, whose glass carries six bright and six dark patches.

- Method: High-order finite elements
- Packages: FEniCSx, gmsh
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/05/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/05/solve.py
```

The script writes its figure and preview into `days/05/output/`.
