# Enfilade

Visibility Graph Analysis (VGA) for QGIS, from a single floor plan to a whole
city. Enfilade places a grid of points over open space, works out which points
can see each other, and computes the standard space syntax measures
(connectivity, mean depth, integration, control, entropy) for every point. It
follows [depthmapX](https://github.com/SpaceGroupUCL/depthmapX)'s sparkSieve
visibility method and column names.

![Visual integration of downtown Singapore and Marina Bay](docs/images/singapore-detail.jpg)

*Visual integration around Marina Bay, Singapore. Bright places are the easiest
to reach by sight from everywhere nearby. This is a small part of a single run
over [the whole island](docs/images/singapore.jpg).*

| A floor plan | A city, in QGIS |
|---|---|
| ![An office floor plan](docs/images/office.png) | ![Central Singapore in QGIS](docs/images/qgis-city.png) |

- **Buildings:** the `exact` backend searches from every cell, with no
  estimation.
- **Cities:** global measures are estimated with HyperBall on the GPU, through
  Vulkan, Metal or DX12. All of Singapore at 5 m (20.2M cells, 16.6B edges,
  150 m radius, depth 3) took 18 minutes on an M4 Pro MacBook Pro.
  [Where the time goes](docs/PERFORMANCE.md) shows how we made it faster.
- **Several scales at once:** one run can save results at 2, 3 and 5 visual
  steps, each with its own map. [How many steps?](docs/DEPTH.md) explains why
  more isn't better.
- **Built in to QGIS:** a Processing algorithm that works in the toolbox, batch
  mode, the graphical modeler and from the command line.

The method and its evaluation are in the paper:
[City-Scale Visibility Graph Analysis via GPU-Accelerated HyperBall](https://arxiv.org/abs/2604.08374).

*Enfilade: a run of rooms with their doorways aligned, so you can see from one
end to the other.*

## Get the plugin

You need QGIS 3.28 or later, including QGIS 4, on Linux, Windows or a Mac.

**[Download the latest release](https://github.com/stiege/enfilade/releases/latest)**
(`enfilade-….zip`; the same file works on all three). Then in QGIS: *Plugins →
Manage and Install Plugins → Install from ZIP*. The
[illustrated guide](docs/GUIDE.md) shows each step.

To have QGIS tell you about new versions, install it from its address instead. In
the same window, open *Settings*, add a plugin repository with this address, and
Enfilade appears under *All*:

```
https://github.com/stiege/enfilade/releases/latest/download/plugins.xml
```

Every release is tested in QGIS 3.44 and 4.4 before it's published. Those tests
don't use a GPU. The GPU method has been run on NVIDIA and Apple GPUs; others
should work, but haven't been tried.

## Use

Open *Processing Toolbox → Enfilade → Space syntax → Visibility graph analysis*
and give it a study area and an obstacle layer. The study area must be in a
projected CRS in metres. The result loads as a map coloured by integration.
*Estimate size and run time* checks a large run before you start it.

![The result for the sample office](docs/images/use-3-result.png)

To try it, open `examples/office/office.qgz` and follow the
[guide](docs/GUIDE.md#run-it-on-the-sample-office).

From a terminal, with the launcher in the plugin folder:

```sh
sh enfilade estimate --boundary area.gpkg --obstacles buildings.gpkg --spacing 5   # size, memory and time
sh enfilade run --boundary area.gpkg --obstacles buildings.gpkg --spacing 5 --out vga.gpkg
```

[USAGE.md](plugin/enfilade/USAGE.md) covers the parameters, how to choose
them, the size and time model, the output columns and troubleshooting.

## Limits

- The large-scale backends estimate the global measures. At the default
  precision (p=10), mean depth is usually within 1%, and Integration [HH]
  within 3% for a radius of 750 m or more. In smaller areas it's typically
  about 6% off, and up to 28% in tests: use the `exact` backend if the values
  themselves matter.
  Connectivity and control are exact in every backend.
- The wgpu backend holds up to 33.5M cells at p=10, if the GPU has the memory.
- Pockets of space enclosed by buildings are kept as separate components, with
  extreme integration values. Filter them on `Visual Component Size`.

## Development

To build the plugin yourself you need [Rust](https://rustup.rs),
[uv](https://docs.astral.sh/uv/) and [just](https://just.systems).

```sh
just build       # compile the engine
just package     # write dist/enfilade-<version>-<platform>.zip, for this kind of computer
just test        # engine tests (Rust and Python)
just demo        # run the packaged plugin on a synthetic office, headless
just test-plugin # plugin tests inside QGIS; run `just demo` first
just build-cuda  # optional NVIDIA backend; needs nvcc, targets RTX 30-series and later
```

To release, set the version in `plugin/enfilade/metadata.txt`, describe it at the
top of `CHANGELOG.md`, and push a tag such as `v0.3.0`. GitHub builds it, tests it
and publishes it.

| Path | Contents |
|---|---|
| `vga_core/` | The engine, in Rust with Python bindings |
| `plugin/enfilade/` | The QGIS plugin |
| `examples/office/` | Sample floor plan and QGIS project |
| `scripts/` | Packaging and the demo |
| `tests/` | Python tests of the engine and the plugin |

## Citing

```bibtex
@misc{hodge2026cityscale,
  title         = {City-Scale Visibility Graph Analysis via GPU-Accelerated HyperBall},
  author        = {Hodge, Alex and Barrientos Tri{\~n}anes, Melissa},
  year          = {2026},
  eprint        = {2604.08374},
  archivePrefix = {arXiv}
}
```

## Licence

GPL-3.0-or-later. The visibility code is derived from depthmapX, by Alasdair
Turner, Tasos Varoudis and others; see [NOTICE.md](NOTICE.md).

Singapore images: buildings from Overture Maps Foundation, vegetation ©
OpenStreetMap contributors, both available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/).
