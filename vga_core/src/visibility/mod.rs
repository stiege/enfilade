//! Which cells can see each other.
//!
//! This is depthmapX's sparkSieve2 method (GPL-3.0-or-later), rewritten in Rust and
//! modified by Alex Hodge, 2026:
//!   salalib/sparksieve2.cpp, salalib/pointdata.cpp, salalib/spacepix.cpp
//! Copyright (C) 2000-2010 University College London, Alasdair Turner
//! Copyright (C) 2011-2026 Tasos Varoudis
//! See NOTICE.md.
//!
//! From each cell, sweep outwards in eight octants, one ring of cells at a time. In
//! each octant, keep the ranges of angle that are still open. Obstacle lines close
//! them, and an octant is done when none are left, so the work depends on how much
//! can be seen rather than on the area searched.

mod obstacles;
mod octant;
mod search;

pub use search::build_graph;
