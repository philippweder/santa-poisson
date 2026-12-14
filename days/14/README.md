# Day 14: Random walkers inside the letters NOEL

Random walkers jump from circle to circle inside each letter of NOEL until they reach the edge, and the mean of what they read there solves the Laplace equation without a mesh.

- Method: Walk-on-spheres Monte Carlo
- Packages: jax
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/14/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/14/solve.py
```

The script writes its figure and preview into `days/14/output/`.
