# Day 10: A wreath on an exact annulus

A wavy garland on the outer circle of an annulus sets the heat in a wreath, solved in the same NURBS space that draws the ring exactly.

- Method: Isogeometric analysis
- Packages: FEniCSx, tIGArx, igakit
- Conda env: `advent-iga`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/10/

## Run it

Create the `advent-iga` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent-iga python days/10/solve.py
```

The script writes its figure and preview into `days/10/output/`.
