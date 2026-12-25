//! Canonical normalization, dihedral symmetries (8× augmentation), and geometric hashing.

use sha2::{Digest, Sha256};

use crate::{Column, FloorIr, OpeningKind, Slab, Tick, Wall};

/// Normalizes a [`FloorIr`] in place:
/// - Translates origin so `min_x = 0`, `min_y = 0`
/// - Orients every wall so `(x1, y1) <= (x2, y2)`, mirroring opening distances when flipped
/// - Sorts slabs, walls (`Ext` → `Int` → `Str`), openings, and columns canonically
/// - Recomputes `spec` bounding box (`width`, `depth`) and counts (`doors`, `wins`, `cols`)
pub fn canonicalize(floor: &mut FloorIr) {
    let (min_x, min_y, max_x, max_y) = raw_bounds(floor);

    if min_x > 0 || min_y > 0 {
        for slab in &mut floor.slabs {
            match slab {
                Slab::Rect { x1, y1, x2, y2, .. } => {
                    x1.0 -= min_x;
                    y1.0 -= min_y;
                    x2.0 -= min_x;
                    y2.0 -= min_y;
                }
                Slab::Poly { points, .. } => {
                    for (x, y) in points {
                        x.0 -= min_x;
                        y.0 -= min_y;
                    }
                }
            }
        }
        for wall in &mut floor.walls {
            wall.x1.0 -= min_x;
            wall.y1.0 -= min_y;
            wall.x2.0 -= min_x;
            wall.y2.0 -= min_y;
        }
        for col in &mut floor.columns {
            col.x.0 -= min_x;
            col.y.0 -= min_y;
        }
    }

    // Normalize slabs
    for slab in &mut floor.slabs {
        match slab {
            Slab::Rect { x1, y1, x2, y2, .. } => {
                if x1.0 > x2.0 {
                    std::mem::swap(x1, x2);
                }
                if y1.0 > y2.0 {
                    std::mem::swap(y1, y2);
                }
            }
            Slab::Poly { points, .. } => {
                normalize_poly_start(points);
            }
        }
    }
    floor.slabs.sort_by_key(slab_sort_key);

    // Orient walls canonically and preserve opening physical position if endpoints swap
    for wall in &mut floor.walls {
        if (wall.x1, wall.y1) > (wall.x2, wall.y2) {
            let wall_len_m = wall.length_meters();
            std::mem::swap(&mut wall.x1, &mut wall.x2);
            std::mem::swap(&mut wall.y1, &mut wall.y2);
            for op in &mut wall.openings {
                let flipped = (wall_len_m - op.dist.to_meters() - op.width.to_meters()).max(0.0);
                op.dist = Tick::from_meters(flipped);
            }
        }
        wall.openings.sort_by_key(|o| (o.dist, o.kind, o.width));
    }
    floor
        .walls
        .sort_by_key(|w| (w.role, w.y1, w.x1, w.y2, w.x2, w.thickness));

    // Sort & deduplicate identical columns
    floor.columns.sort_by_key(|c| (c.y, c.x, c.width, c.depth));
    floor.columns.dedup();

    // Update spec summary from geometry
    let width = Tick(max_x.saturating_sub(min_x));
    let depth = Tick(max_y.saturating_sub(min_y));
    let mut doors = 0u16;
    let mut wins = 0u16;
    for w in &floor.walls {
        for o in &w.openings {
            match o.kind {
                OpeningKind::Door => doors = doors.saturating_add(1),
                OpeningKind::Win => wins = wins.saturating_add(1),
            }
        }
    }

    floor.spec.width = width;
    floor.spec.depth = depth;
    floor.spec.height = floor.level_height;
    floor.spec.doors = doors;
    floor.spec.wins = wins;
    floor.spec.cols = floor.columns.len().min(u16::MAX as usize) as u16;
}

/// Computes a SHA-256 hex digest of a canonicalized floor's geometry (translation-invariant).
pub fn canonical_hash(floor: &FloorIr) -> String {
    let mut clone = floor.clone();
    canonicalize(&mut clone);
    hash_canonical_already(&clone)
}

/// Computes a SHA-256 hex digest invariant under translation AND all 8 dihedral symmetries
/// (0°/90°/180°/270° rotations × mirror).
pub fn dihedral_hash(floor: &FloorIr) -> String {
    dihedral_variants(floor)
        .into_iter()
        .map(|v| hash_canonical_already(&v))
        .min()
        .expect("dihedral_variants always yields 8 items")
}

/// Generates all 8 dihedral symmetry variants of a floor plan (canonicalized).
///
/// Useful for both duplicate detection and 8× geometric data augmentation during training.
pub fn dihedral_variants(floor: &FloorIr) -> [FloorIr; 8] {
    let mut base = floor.clone();
    canonicalize(&mut base);
    let w = base.spec.width.0;
    let d = base.spec.depth.0;

    let transforms: [fn(u16, u16, u16, u16) -> (u16, u16); 8] = [
        |x, y, _, _| (x, y),                         // identity
        |x, y, _, d| (d.saturating_sub(y), x),       // rot 90 CCW
        |x, y, w, d| (w.saturating_sub(x), d.saturating_sub(y)), // rot 180
        |x, y, w, _| (y, w.saturating_sub(x)),       // rot 270 CCW
        |x, y, w, _| (w.saturating_sub(x), y),       // flip X
        |x, y, _, d| (x, d.saturating_sub(y)),       // flip Y
        |x, y, _, _| (y, x),                         // swap XY
        |x, y, w, d| (d.saturating_sub(y), w.saturating_sub(x)), // anti-diag flip
    ];
    let swaps_axes = [false, true, false, true, false, false, true, true];

    std::array::from_fn(|i| apply_transform(&base, w, d, transforms[i], swaps_axes[i]))
}

fn apply_transform(
    base: &FloorIr,
    w: u16,
    d: u16,
    tf: fn(u16, u16, u16, u16) -> (u16, u16),
    swap_dims: bool,
) -> FloorIr {
    let tp = |x: Tick, y: Tick| -> (Tick, Tick) {
        let (nx, ny) = tf(x.0, y.0, w, d);
        (Tick(nx), Tick(ny))
    };

    let slabs = base
        .slabs
        .iter()
        .map(|s| match s {
            Slab::Rect {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => {
                let (nx1, ny1) = tp(*x1, *y1);
                let (nx2, ny2) = tp(*x2, *y2);
                Slab::Rect {
                    x1: nx1.min(nx2),
                    y1: ny1.min(ny2),
                    x2: nx1.max(nx2),
                    y2: ny1.max(ny2),
                    thickness: *thickness,
                }
            }
            Slab::Poly { thickness, points } => Slab::Poly {
                thickness: *thickness,
                points: points.iter().map(|&(x, y)| tp(x, y)).collect(),
            },
        })
        .collect();

    let walls = base
        .walls
        .iter()
        .map(|wall| {
            let (nx1, ny1) = tp(wall.x1, wall.y1);
            let (nx2, ny2) = tp(wall.x2, wall.y2);
            Wall {
                role: wall.role,
                x1: nx1,
                y1: ny1,
                x2: nx2,
                y2: ny2,
                thickness: wall.thickness,
                openings: wall.openings.clone(),
            }
        })
        .collect();

    let columns = base
        .columns
        .iter()
        .map(|c| {
            let (nx, ny) = tp(c.x, c.y);
            Column {
                x: nx,
                y: ny,
                width: if swap_dims { c.depth } else { c.width },
                depth: if swap_dims { c.width } else { c.depth },
            }
        })
        .collect();

    let mut out = FloorIr {
        spec: base.spec.clone(),
        level_height: base.level_height,
        slabs,
        walls,
        columns,
    };
    canonicalize(&mut out);
    out
}

fn hash_canonical_already(floor: &FloorIr) -> String {
    let mut hasher = Sha256::new();
    hasher.update(floor.level_height.0.to_le_bytes());

    for slab in &floor.slabs {
        match slab {
            Slab::Rect {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => {
                hasher.update(b"SR");
                for v in [x1.0, y1.0, x2.0, y2.0, thickness.0] {
                    hasher.update(v.to_le_bytes());
                }
            }
            Slab::Poly { thickness, points } => {
                hasher.update(b"SP");
                hasher.update(thickness.0.to_le_bytes());
                for (x, y) in points {
                    hasher.update(x.0.to_le_bytes());
                    hasher.update(y.0.to_le_bytes());
                }
            }
        }
    }

    for wall in &floor.walls {
        hasher.update(b"W");
        hasher.update([wall.role as u8]);
        for v in [wall.x1.0, wall.y1.0, wall.x2.0, wall.y2.0, wall.thickness.0] {
            hasher.update(v.to_le_bytes());
        }
        for op in &wall.openings {
            hasher.update(b"O");
            hasher.update([op.kind as u8]);
            for v in [op.dist.0, op.width.0, op.height.0, op.sill.0] {
                hasher.update(v.to_le_bytes());
            }
        }
    }

    for col in &floor.columns {
        hasher.update(b"C");
        for v in [col.x.0, col.y.0, col.width.0, col.depth.0] {
            hasher.update(v.to_le_bytes());
        }
    }

    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn raw_bounds(floor: &FloorIr) -> (u16, u16, u16, u16) {
    let mut min_x = u16::MAX;
    let mut min_y = u16::MAX;
    let mut max_x = 0u16;
    let mut max_y = 0u16;
    let mut any = false;

    let mut include = |x: Tick, y: Tick| {
        any = true;
        min_x = min_x.min(x.0);
        min_y = min_y.min(y.0);
        max_x = max_x.max(x.0);
        max_y = max_y.max(y.0);
    };

    for slab in &floor.slabs {
        match slab {
            Slab::Rect { x1, y1, x2, y2, .. } => {
                include(*x1, *y1);
                include(*x2, *y2);
            }
            Slab::Poly { points, .. } => {
                for &(x, y) in points {
                    include(x, y);
                }
            }
        }
    }
    for wall in &floor.walls {
        include(wall.x1, wall.y1);
        include(wall.x2, wall.y2);
    }
    for col in &floor.columns {
        include(col.x, col.y);
    }

    if !any {
        (0, 0, 0, 0)
    } else {
        (min_x, min_y, max_x, max_y)
    }
}

fn slab_sort_key(slab: &Slab) -> (u16, u16, u16, u16) {
    match slab {
        Slab::Rect { x1, y1, x2, y2, .. } => (y1.0, x1.0, y2.0, x2.0),
        Slab::Poly { points, .. } => {
            let min_x = points.iter().map(|p| p.0 .0).min().unwrap_or(0);
            let min_y = points.iter().map(|p| p.1 .0).min().unwrap_or(0);
            let max_x = points.iter().map(|p| p.0 .0).max().unwrap_or(0);
            let max_y = points.iter().map(|p| p.1 .0).max().unwrap_or(0);
            (min_y, min_x, max_y, max_x)
        }
    }
}

fn normalize_poly_start(points: &mut Vec<(Tick, Tick)>) {
    if points.len() < 3 {
        return;
    }
    // Enforce CCW orientation using signed area
    let mut area2: i64 = 0;
    for i in 0..points.len() {
        let (x1, y1) = points[i];
        let (x2, y2) = points[(i + 1) % points.len()];
        area2 += (x1.0 as i64) * (y2.0 as i64) - (x2.0 as i64) * (y1.0 as i64);
    }
    if area2 < 0 {
        points.reverse();
    }
    if let Some((min_idx, _)) = points
        .iter()
        .enumerate()
        .min_by_key(|&(_, &(x, y))| (y.0, x.0))
    {
        points.rotate_left(min_idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FloorSpec, Opening, WallRole};

    #[test]
    fn dihedral_hash_is_invariant_under_rotations_and_flips() {
        let floor = FloorIr {
            spec: FloorSpec {
                width: Tick::from_meters(10.0),
                depth: Tick::from_meters(8.0),
                height: Tick::from_meters(3.0),
                rooms: 1,
                doors: 1,
                wins: 0,
                cols: 1,
            },
            level_height: Tick::from_meters(3.0),
            slabs: vec![Slab::Rect {
                x1: Tick::from_meters(2.0),
                y1: Tick::from_meters(3.0),
                x2: Tick::from_meters(12.0),
                y2: Tick::from_meters(11.0),
                thickness: Tick::from_meters(0.15),
            }],
            walls: vec![Wall {
                role: WallRole::Ext,
                x1: Tick::from_meters(2.0),
                y1: Tick::from_meters(3.0),
                x2: Tick::from_meters(12.0),
                y2: Tick::from_meters(3.0),
                thickness: Tick::from_meters(0.20),
                openings: vec![Opening {
                    kind: OpeningKind::Door,
                    dist: Tick::from_meters(2.0),
                    width: Tick::from_meters(1.0),
                    height: Tick::from_meters(2.1),
                    sill: Tick::from_meters(0.0),
                }],
            }],
            columns: vec![Column {
                x: Tick::from_meters(2.0),
                y: Tick::from_meters(3.0),
                width: Tick::from_meters(0.30),
                depth: Tick::from_meters(0.20),
            }],
        };

        let expected = dihedral_hash(&floor);
        for variant in dihedral_variants(&floor) {
            assert_eq!(dihedral_hash(&variant), expected);
        }
    }
}
