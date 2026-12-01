# Day 1: Finite differences and the glow around a star

A star-shaped heat source warms a square pane, and the five-point finite-difference stencil, solved by conjugate gradients in JAX and Lineax, draws the glow around it.

- Method: Finite differences
- Packages: jax, Lineax
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/01/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/01/solve.py
```

The script writes its figure and preview into `days/01/output/`.
