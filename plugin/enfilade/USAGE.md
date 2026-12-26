# Enfilade: usage

Visibility Graph Analysis (VGA) in QGIS, compatible with depthmapX, fast
enough for whole cities. It places a regular grid of points over open space
(inside a boundary, outside obstacles), works out which points can see each
other, and computes the standard space syntax visibility measures for every
point. Global measures (mean depth, integration) use HyperBall, a GPU
estimate that scales to millions of points; for small areas the `exact`
backend calculates them without estimating.

This file is for people and for AI assistants driving the plugin. To find the
plugin folder, open *Settings → User Profiles → Open Active Profile Folder* in
QGIS, then `python/plugins/enfilade/`. With QGIS 3 on macOS that's
`~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/enfilade/`
(Linux: `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/enfilade/`).

## In QGIS

Processing Toolbox → **Enfilade** → Space syntax has two tools:

- **Visibility graph analysis** runs the analysis. The result loads as a point
  layer, already coloured.
- **Estimate size and run time** takes the same settings and predicts memory,
  disk space and time without running it.

Hover over a setting for an explanation. Both tools work in batch mode and the
model designer.

## From the command line

Run the `enfilade` launcher in the plugin folder with `sh` (installing from a ZIP
drops the execute bit). It finds QGIS's own Python
(`/Applications/QGIS.app` on macOS; set `QGIS_APP` if QGIS is elsewhere) and
starts QGIS without a window.

```sh
ENFILADE="$HOME/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/enfilade/enfilade"

# 1. Always estimate first: exact cell count, memory, graph size, run time
sh "$ENFILADE" estimate --boundary area.gpkg --obstacles buildings.gpkg --extra trees.gpkg \
    --spacing 5 --radius 150 --depth 3 --precision 10
sh "$ENFILADE" estimate ... --json          # same, machine-readable; exit code 1 if it won't fit

# 2. Run
sh "$ENFILADE" run --boundary area.gpkg --obstacles buildings.gpkg --extra trees.gpkg \
    --spacing 5 --radius 150 --depth 3 --precision 10 --backend wgpu --out vga_5m.gpkg

sh "$ENFILADE" usage                        # print this file
sh "$ENFILADE" run --help                   # all options
```

Layers are file paths; for a GeoPackage with several layers use QGIS's
syntax, quoted: `"data.gpkg|layername=buildings"`. `run` prints progress, then
one JSON line `{"output": ..., "cells": ..., "edges": ..., "depth": ...}`, where
`depth` is the step the main columns are for (0 = no limit); exit code 0 on
success, 1 on error (message on stderr).

From the QGIS Python console instead:

```python
processing.run("enfilade:vga", {
    "BOUNDARY": "area.gpkg", "OBSTACLES": "buildings.gpkg", "EXTRA_OBSTACLES": "trees.gpkg",
    "SPACING": 5.0, "RADIUS": 150.0, "MAX_DEPTH": 3, "PRECISION": 10,
    "METHOD": 2, "CLUSTERING": False, "OUTPUT": "/path/to/vga_5m.gpkg",
})
```

`enfilade:estimate` takes the same parameters, without `CLUSTERING` and
`OUTPUT`.

## Parameters

| In QGIS | CLI flag | Processing ID | Default | Meaning |
|---|---|---|---|---|
| Study area | `--boundary` | `BOUNDARY` | required | Polygon(s) of the study area, or the walkable floor of a building. Points go inside it |
| Obstacles | `--obstacles` | `OBSTACLES` | required | Polygons that block sight and movement: building footprints, or walls indoors |
| More obstacles | `--extra` | `EXTRA_OBSTACLES` | none | A second blocking layer: dense vegetation, furniture |
| Grid spacing | `--spacing` | `SPACING` | 5 | Distance between points in metres. Cells grow with 1/spacing² |
| Maximum sight distance | `--radius` | `RADIUS` | 150 | How far a point can see, in metres; 0 = no limit |
| Maximum visual steps | `--depth` | `MAX_DEPTH` | 3 | Topological depth limit; 0 = no limit |
| Also save results at these steps | `--depths` | `DEPTHS` | none | Steps to save from the same run, e.g. `2, 3, 5` |
| Method | `--backend` | `METHOD` | GPU | `exact`=0, `cpu`=1, `wgpu`=2 (GPU), `cuda`=3 (needs a CUDA build) |
| Estimate precision (advanced) | `--precision` | `PRECISION` | 10 | HyperLogLog precision p (4–16). Memory 2^p bytes per cell |
| Stop once extra steps add little (advanced) | `--stop-at-edge` | `STOP_AT_EDGE` | off | Ends a deep estimate early, for batch runs |
| Compute clustering coefficient (advanced) | `--clustering` | `CLUSTERING` | off | Slow when cells see many others |
| Visibility graph analysis | `--out` | `OUTPUT` | temporary file | Output GeoPackage |

All layers must be polygons. The study area needs a **projected CRS in metres
with an EPSG code** (e.g. EPSG:27700 British National Grid, EPSG:32718 UTM 18S
for Valdivia, EPSG:3414 Singapore); degrees (EPSG:4326) and feet are refused.
Other layers are reprojected to it.

## Choosing settings

- **Backend.** `exact` for buildings and anything under ~100k cells: a full
  search from every cell, with no estimation. It matches depthmapX, except where
  depthmapX [misplaces sightlines](https://github.com/SpaceGroupUCL/depthmapX/issues/467)
  when it saves a graph.
  `wgpu` for anything bigger: the GPU (Metal on a Mac). `cpu` is the same
  estimate without a GPU and much slower. `cuda` is NVIDIA-only and not
  available on a Mac.
- **Precision.** p=10 is the default. Against depthmapX on 20 test plans, the
  median error in mean depth was 0.1–2.8%. In Integration [HH] it was 1–3% for
  a radius of 750 m or more, and up to 28% in smaller areas: where nearly everything
  is one step away, integration magnifies any error in depth. Rankings hold up
  better (Spearman 0.97 on average, 0.89 at worst). Use `exact` for small areas where the values
  themselves matter. p=12 more than halves most errors, but needs 4× the memory
  and ~3.8× the time.
- **Radius and depth.** With a depth limit of 3, use a radius of at least
  150 m in a city: 100 m left sightline streak artefacts in Singapore, 150 m
  matched 300 m. Keep to about 5 steps for part of a city: beyond that, results
  increasingly describe the outline of the study area
  ([why](https://github.com/stiege/enfilade/blob/main/docs/DEPTH.md)). For a
  whole building use radius 0 and depth 0.
- **Several depths.** `--depths 2,3,5` saves those steps from the same run, for
  almost no extra time.
- **Spacing.** 5 m for a city, 1–2 m for a neighbourhood, 0.25–0.5 m indoors.

## Size and time

`estimate` does this for you; the model behind it:

- **Cells** ≈ open area ÷ spacing² (the estimate counts them exactly).
- **GPU memory** = cells × 2^p bytes (p=10: 1 KB per cell, p=12: 4 KB).
  Hard limit on the wgpu backend: 2^(35−p) cells, i.e. 33.5M at p=10, 8.4M
  at p=12. On a 48 GB Mac the GPU can use about 40 GB.
- **Edges** (pairs of cells that see each other) ≈ cells × f × π(radius /
  spacing)² / 2, where f, the visible share of the radius circle, is
  0.4 (dense centre) to 0.66 (whole island). Radius changes edges, not memory.
- **Graph on disk** ≈ 2 bytes per edge, written to the temp folder. It must
  fit the free disk space.
- **Time** grows with edges × iterations (iterations = the depth limit).
  Measured on an M4 Pro MacBook Pro: ~0.9e8 edge-iterations per second at p=10
  for HyperBall, ~1.5e8 edges per second to build the visibility graph.

| Run (150 m, depth 3, p=10) | Cells | Edges | Graph | M4 Pro time |
|---|---|---|---|---|
| Singapore centre 4×4 km, 5 m | 375k | 215M | 0.4 GB | ~12 s |
| same, 3 m | 1.0M | 1.7B | 3.4 GB | ~1 min |
| same, 2 m | 2.3M | 8.4B | 17 GB | ~6 min |
| Whole Singapore (717 km²), 5 m | 20.2M | 16.6B | 34 GB | 18 min (10 min HyperBall) |

The biggest runs use most of the Mac's memory and it will feel slow while
they run.

## Output

A point layer, one point per grid cell, with depthmapX's column names:

| Column | Meaning |
|---|---|
| Connectivity | Cells directly visible from this cell (exact) |
| Visual Control | How much of its neighbours' views this cell takes up (exact) |
| Visual Controllability | What this cell sees, as a share of what it and its neighbours see |
| Visual Clustering Coefficient | How convex the visible area is; 0 unless clustering was switched on |
| Visual Node Count | Cells reachable within the depth limit |
| Visual Mean Depth | Average number of visual steps to reach them |
| Visual Integration [HH], [Tekl], [P-value] | Integration (the usual "how central" measure); [HH] is the one most papers map |
| Visual Entropy | How evenly the reachable cells spread across depths |
| Visual Relativised Entropy | How far that spread is from the one expected for the mean depth |
| Point First/Second Moment | Distances in metres to the cells it sees, added up, and the same squared (exact) |
| Visual Component Size, Component ID | Cells in this cell's connected open area, and its id |

Each saved step adds the seven measures that depend on depth, from Visual Node
Count to Visual Relativised Entropy, with the step in the name: `Visual Integration [HH]
[d=3]`. An estimate with a high limit or none also saves the step at which extra
steps stopped adding much. In QGIS every saved step has its own layer style:
right-click the layer and choose *Styles*.

In QGIS the layer loads coloured by `Visual Integration [HH]`, in equal steps
between its 2nd and 98th percentiles. Change the measure or the classes under
Properties → Symbology. To compare runs, give them all the same classes: the
defaults are worked out separately for each run.

## Troubleshooting

- *"Enfilade's engine could not be loaded"*: the plugin zip doesn't include an
  engine for this kind of computer. Install one built for it.
- *"... is in degrees" / "isn't in metres" / "has no EPSG code"*: reproject the
  study area (Vector → Data Management Tools → Reproject Layer) to a metric
  EPSG CRS.
- *"No grid cells fit in the study area"*: the obstacles cover it, or the
  spacing is larger than the area.
- *"The GPU run failed"*: there's no usable GPU or driver. Use the exact or CPU
  method.
- *"HLL registers need ... shards"*: too many cells for the GPU at this
  precision. Lower `--precision`, increase spacing, or split the area.
- Pockets of open space enclosed by buildings become their own components
  with extreme integration values; filter on `Visual Component Size`.

## For AI assistants

1. Check inputs: polygon layers, projected metric EPSG CRS, obstacles
   overlapping the boundary.
2. Run `estimate --json` with the intended settings. Report cells, memory,
   graph size and time to the user, and the warnings. If `fits` is false,
   propose changes (spacing, precision, smaller area) rather than running.
3. Ask before runs estimated over ~15 minutes or over ~20 GB of graph: they
   tie up the user's computer.
4. `run`, then load or summarise the output GeoPackage.
