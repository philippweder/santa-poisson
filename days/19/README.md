# Day 19: Snow crystals on a pane, seen through a coarse mesh

Localised orthogonal decomposition corrects the coarse hat functions on small patches, so that a coarse mesh sees twenty snow crystals that are as small as its own squares.

- Method: Localised orthogonal decomposition
- Packages: gridlod, NumPy, SciPy
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/19/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/19/solve.py
```

The script writes its figure and preview into `days/19/output/`.
