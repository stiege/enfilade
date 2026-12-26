# How many visual steps?

**For part of a city, use 3 to 5 steps. For a whole building, use no limit.**

One visual step is everywhere you can see from where you stand. Two steps is
everywhere you could see after moving once, and so on. *Maximum visual steps*
sets how far the analysis looks from each place before it measures how
integrated that place is.

It's tempting to set no limit, so that nothing is left out. For part of a city,
that gives a worse answer.

## What goes wrong

A study area is cut out of a larger place. The line you drew around it isn't a
wall, but the analysis can't see anything past it. The more steps it takes, the
more places run into that line, and the more the result depends on where you
drew it.

![Integration at 3 steps, 12 steps and no limit](images/depth.jpg)

This is the same part of Singapore, from a single run. At 3 steps you can see
streets, squares and the waterfront. With no limit the map mostly shows one
thing: how close each place is to the middle of the circle.

| Steps | A typical cell has reached | Mean depth explained by distance from the centre alone |
|---|---|---|
| 2 | 1% of the area | 9% |
| 3 | 2% | 17% |
| 5 | 7% | 27% |
| 8 | 19% | 31% |
| 12 | 38% | 31% |
| 25 | 97% | 53% |
| No limit | 100% | 69% |

*4 km circle, 10 m spacing, 150 m sight distance, 93,914 cells. The last column
is the R² of a curve fitted to distance from the centre. Some of it is real:
this circle has the sea on one side.*

## Does the answer settle down?

A result you can rely on shouldn't change when you study a bigger area around
the same place. We tested that on a 1 km square in Valdivia, Chile, by adding
more and more of the city around it. The table shows how much mean depth inside
the square changed.

| City added on each side | 2 steps | 3 steps | 5 steps | 8 steps | No limit |
|---|---|---|---|---|---|
| 250 m | 0.8% | 2.9% | 5.3% | 8.3% | 20% |
| 500 m | 0.8% | 3.4% | 7.8% | 14% | 39% |
| 1000 m | 0.7% | 3.3% | 8.4% | 20% | 85% |
| 1500 m | 0.8% | 3.3% | 8.4% | 20% | **130%** |

*Median change, 5 m spacing, 150 m sight distance. About 1% is the noise of the
estimate.*

With a limit, the change levels off once enough surroundings are included. With
no limit it never does: the values are still climbing after more than doubling.
They can't be compared between study areas of different sizes either.

The same happens in any tool that measures integration without a limit,
including depthmapX. Street network analysis has the same problem; see
[Gil (2017)](https://doi.org/10.1177/0265813516650678).

## Getting results you can trust near the edge

Each step can cover at most the maximum sight distance. So a cell further from
the edge than

> steps × sight distance

can't be affected by it at all. With 3 steps and 150 m, that's 450 m.

Draw the study area that much larger than the part you care about, run it, and
ignore the outer band. What's left is what you'd get by analysing the whole
city. Without a limit there's no such distance, so no amount of extra
surroundings helps.

## Saving several steps from one run

You don't have to choose just one. Put `2, 3, 5` in *Also save results at these
steps* and one run gives you all of them, in almost the same time. Each step
gets its own columns, such as `Visual Integration [HH] [d=3]`, and its own layer
style. To switch, right-click the layer and choose *Styles*.

![Switching between saved steps](images/depth-styles.png)

## What the plugin does

- **More than 5 steps, or no limit:** it warns you before it starts. It doesn't
  warn for the whole-building settings (exact method, no limit on steps or
  sight distance).
- **While a deeper estimate runs:** from step 5, a bar in the QGIS window offers
  to stop and keep the results so far.

  ![The bar shown during a deep run](images/deep-run-bar.png)

- **When extra steps stop adding much:** it tells you, and saves that step as
  well as the final result. The test is when the typical cell's reach grows by
  less than half of its fastest rate. By then that cell has usually reached most
  of the study area, so this is a sign that you're well past the useful range,
  not a recommended depth.
- **In batch runs:** turn on *Stop once extra steps add little* under Advanced,
  or use `--stop-at-edge` on the command line.

The exact method works through one cell at a time instead of one step at a time,
so it can't be stopped partway.

## Why buildings are different

A building's outer walls really are the edge of the space, so nothing is missing
beyond them. Counting every step to everywhere else is what you want. If you're
analysing one floor or wing of a larger building, treat it like part of a city.
