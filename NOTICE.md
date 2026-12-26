# Notices

Enfilade is Copyright (C) 2026 Alex Hodge, licensed under the GNU General
Public License, version 3 or (at your option) any later version. See `LICENSE`.

## depthmapX

Parts of the engine are derived from
[depthmapX](https://github.com/SpaceGroupUCL/depthmapX), rewritten in Rust and
modified in 2026. depthmapX is licensed under the GPL, version 3 or later.

| Here | From depthmapX | Copyright |
|---|---|---|
| `vga_core/src/visibility/` | `salalib/sparksieve2.cpp`, `salalib/pointdata.cpp` | University College London, Alasdair Turner, Tasos Varoudis |
| `vga_core/src/geometry.rs`, `vga_core/src/visibility/obstacles.rs` (line and cell tests) | `salalib/spacepix.cpp`, `genlib/p2dpoly.cpp`, `salalib/pointdata.cpp` | University College London, Alasdair Turner, Tasos Varoudis |
| `vga_core/src/metrics.rs` (measure definitions) | `genlib/pafmath.h`, `salalib/vgamodules/` | Alasdair Turner, University College London, Tasos Varoudis, Petros Koutsolampros |

Enfilade is a separate project, not affiliated with or endorsed by the
depthmapX authors or UCL.

## HyperLogLog++ bias tables

The tables in `vga_core/src/hll_bias.rs` come from
[clarkduvall/hyperloglog](https://github.com/clarkduvall/hyperloglog), under
the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
