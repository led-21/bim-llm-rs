//! `bim-ir` — Compact spatial intermediate representation (`BIM-IR v1`) for DotNetBIM.
//!
//! Responsibilities:
//! - Parse and emit `BIM-IR v1` floor plans (`<SPEC>` + `<BIM>`)
//! - Compile `BIM-IR v1` deterministically into valid DotNetBIM `.bim` JSON files
//! - Extract and canonically deduplicate single-floor plans from `.bim` projects
//! - Generate procedural synthetic training floors
//! - Validate geometric consistency (closure, bounds, non-overlap, spec fidelity)

pub mod bim_codec;
pub mod canonical;
pub mod dsl;
pub mod synth;
pub mod validator;

use std::fmt;

use serde::{Deserialize, Serialize};

/// Spatial grid step in meters (`5 cm`).
pub const GRID_STEP_METERS: f64 = 0.05;

/// Maximum coordinate tick (`1000 * 0.05 m = 50.00 m`).
pub const MAX_COORD_TICK: u16 = 1000;

/// Quantized spatial measurement in `5 cm` ticks (`0..=1000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Tick(pub u16);

impl Tick {
    /// Quantizes a value in meters to the nearest `5 cm` tick, clamped to `[0, MAX_COORD_TICK]`.
    pub fn from_meters(meters: f64) -> Self {
        let clamped = meters.clamp(0.0, MAX_COORD_TICK as f64 * GRID_STEP_METERS);
        Self((clamped / GRID_STEP_METERS).round() as u16)
    }

    /// Converts ticks back to meters.
    pub fn to_meters(self) -> f64 {
        self.0 as f64 * GRID_STEP_METERS
    }
}

impl fmt::Display for Tick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.2}", self.to_meters())
    }
}

/// Conditioning specification (`<SPEC>`) for a single floor plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FloorSpec {
    pub width: Tick,
    pub depth: Tick,
    pub height: Tick,
    pub rooms: u16,
    pub doors: u16,
    pub wins: u16,
    pub cols: u16,
}

/// Wall semantic/structural role in `BIM-IR v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WallRole {
    Ext,
    Int,
    Str,
}

/// Opening kind hosted on a wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OpeningKind {
    Door,
    Win,
}

/// Opening attached to its immediately preceding wall.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Opening {
    pub kind: OpeningKind,
    pub dist: Tick,
    pub width: Tick,
    pub height: Tick,
    pub sill: Tick,
}

/// Wall segment in canonical coordinates with its hosted openings.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Wall {
    pub role: WallRole,
    pub x1: Tick,
    pub y1: Tick,
    pub x2: Tick,
    pub y2: Tick,
    pub thickness: Tick,
    pub openings: Vec<Opening>,
}

impl Wall {
    /// Euclidean length of the wall centerline in meters.
    pub fn length_meters(&self) -> f64 {
        let dx = self.x2.to_meters() - self.x1.to_meters();
        let dy = self.y2.to_meters() - self.y1.to_meters();
        (dx * dx + dy * dy).sqrt()
    }
}

/// Floor slab (rectangular or simplified polygon).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Slab {
    Rect {
        x1: Tick,
        y1: Tick,
        x2: Tick,
        y2: Tick,
        thickness: Tick,
    },
    Poly {
        thickness: Tick,
        points: Vec<(Tick, Tick)>,
    },
}

/// Rectilinear structural column.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Column {
    pub x: Tick,
    pub y: Tick,
    pub width: Tick,
    pub depth: Tick,
}

/// Complete `BIM-IR v1` single-floor document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FloorIr {
    pub spec: FloorSpec,
    pub level_height: Tick,
    pub slabs: Vec<Slab>,
    pub walls: Vec<Wall>,
    pub columns: Vec<Column>,
}

impl FloorIr {
    /// Approximate token count under the `BIM-IR v1` single-coordinate vocabulary.
    pub fn estimated_tokens(&self) -> usize {
        let spec_tokens = 16; // <SPEC> + 7 (key, value) + </SPEC>
        let header_tokens = 4; // <BIM> LVL <h> ... </BIM>
        let slab_tokens: usize = self
            .slabs
            .iter()
            .map(|s| match s {
                Slab::Rect { .. } => 6,
                Slab::Poly { points, .. } => 3 + points.len() * 2,
            })
            .sum();
        let wall_tokens: usize = self
            .walls
            .iter()
            .map(|w| 7 + w.openings.len() * 6)
            .sum();
        let col_tokens = self.columns.len() * 5;
        spec_tokens + header_tokens + slab_tokens + wall_tokens + col_tokens
    }
}
