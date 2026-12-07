# Day 7: Mixed finite elements - heat flowing away from a candle flame

A candle flame heats a box of cold air, and a mixed finite element method computes the heat flux directly, so that heat is conserved in every triangle.

- Method: Mixed finite elements with Raviart-Thomas flux and piecewise constant temperature
- Packages: FEniCSx, gmsh
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/07/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/07/solve.py
```

The script writes its figure and preview into `days/07/output/`.
