# Installing and using Enfilade

This walks through installing the plugin in QGIS and running it on the sample
office in `examples/office/`. The screenshots are from QGIS 3.34.

## Install

Download `enfilade-….zip` from the
[latest release](https://github.com/stiege/enfilade/releases/latest). It works on
Linux, Windows and Macs. Don't unzip it.

**1.** In QGIS, open *Plugins → Manage and Install Plugins*.

![The Plugins menu](images/install-1-menu.png)

**2.** Choose *Install from ZIP*, pick the `enfilade-….zip` file and click
*Install Plugin*.

![Install from ZIP](images/install-2-zip.png)

**3.** QGIS warns about any plugin that doesn't come from its own plugin site.
Click *Yes* to continue.

![Security warning](images/install-3-warning.png)

**4.** Enfilade now appears under *Installed*, already switched on.

![Enfilade in the list of installed plugins](images/install-4-installed.png)

## Run it on the sample office

**1.** Open `examples/office/office.qgz` in QGIS. It has three layers:

| Layer | What it is |
|---|---|
| `boundary` | The floor. Points are placed inside it |
| `walls` | Walls, with gaps for the doorways. They block sight |
| `furniture` | Desks, a table and columns. They block sight too |

**2.** Open the Processing Toolbox (*Processing → Toolbox*), search for
`enfilade` and double-click *Visibility graph analysis*.

![Enfilade in the Processing Toolbox](images/use-1-toolbox.png)

**3.** Fill in the settings and click *Run*:

| Setting | Value | Why |
|---|---|---|
| Study area | `boundary` | |
| Obstacles | `walls` | |
| More obstacles | `furniture` | |
| Grid spacing | `0.25` | A point every 25 cm |
| Maximum sight distance | `0` | No limit: you can see right across a building |
| Maximum visual steps | `0` | No limit: count every step to every other point |
| Method | Exact | No estimation. Fine up to about 100,000 points |

Hover over any setting to see what it does.

![The settings for the sample office](images/use-2-dialog.png)

The run has 7,771 points and takes about 10 seconds on a laptop. Results go to
a temporary file unless you choose one at the bottom of the dialog.

**4.** The result loads as a new layer, coloured by visual integration.

![The result](images/use-3-result.png)

Yellow places are the most integrated: you can reach the rest of the building
from them in the fewest visual steps. Here that's the corridor. Dark places are
the most secluded, like the corner behind the desks. The green streaks are
views through doorways.

To map another measure, open the layer's *Properties → Symbology*, change
*Value* and click *Classify*. The columns are listed in
[USAGE.md](../plugin/enfilade/USAGE.md#output).

## Run it on a city

The steps are the same, with different layers and settings:

- **Study area:** a polygon around the area.
- **Obstacles:** building footprints, for example from
  [Overture Maps](https://overturemaps.org) or OpenStreetMap.
- **More obstacles:** dense vegetation, if you want it to block sight.
- **Everything else:** the defaults are a good start (5 m spacing, 150 m sight
  distance, 3 visual steps, estimated on the GPU).

To see local and wider patterns side by side, put `2, 3, 5` in *Also save
results at these steps*. Each step gets its own map from the same run:
right-click the layer and choose *Styles* to switch. Going much deeper than 5
isn't useful for part of a city; [How many visual steps?](DEPTH.md) shows why.

The study area must be in a projected coordinate system in metres, such as your
local UTM zone. Degrees (EPSG:4326) won't work.

![Central Singapore in QGIS](images/qgis-city.png)

This is part of Singapore at 3 m spacing: 1.04 million points and 1.66 billion
sightlines, in 46 seconds on a laptop with an RTX 3080 Ti.

For a large area, run *Estimate size and run time* with the same settings
first. It counts the points and predicts memory, disk space and time without
running the analysis.

[USAGE.md](../plugin/enfilade/USAGE.md) covers how to choose settings, running
from the command line, and troubleshooting.
