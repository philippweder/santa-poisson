# Day 2: Gift wrap from a Fourier solve

A snowflake heat source repeats on a periodic cell, and the FFT solves the Poisson problem by dividing each wave by its eigenvalue.

- Method: Fourier spectral method
- Packages: jax
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/02/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/02/solve.py
```

The script writes its figure and preview into `days/02/output/`.
