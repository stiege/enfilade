# Changes

## 0.3.0

The first public release. Visibility graph analysis in QGIS, from a single floor
plan to a whole city, following depthmapX's method and column names.

- Exact for buildings; estimated on the GPU for areas of up to millions of cells.
- All 13 measures checked against depthmapX's own results.
- Results at several depths from one run, each with its own map.
- Warns when a deep run has stopped learning anything new, and lets you stop it
  and keep the results.
- One download for Linux, Windows and Macs (Intel and Apple Silicon).

Known limits:

- Estimated integration values can be far off in small areas. Use the exact method
  there.
- The GPU method has been run on NVIDIA and Apple GPUs only.
