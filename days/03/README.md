# Day 3: A stained-glass window of finite volumes

Vertex-centred finite volumes on a Delaunay mesh turn an arched window into Voronoi panes, each with its own conductivity, and heat flows between them.

- Method: Vertex-centred finite volumes
- Packages: gmsh, scipy, shapely
- Conda env: `advent`

The text and the picture of this day are on the website:
https://www.philippweder.com/advent/03/

## Run it

Create the `advent` env as the README of this repository describes, then run, from the
root of this repository:

```bash
conda run -n advent python days/03/solve.py
```

The script writes its figure and preview into `days/03/output/`.
