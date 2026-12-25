//! Geometric and architectural validation for `BIM-IR v1` floor plans.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::{FloorIr, OpeningKind, Slab, Tick, Wall, WallRole};

/// Structured geometric validation metrics for a floor plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub exterior_closed: bool,
    pub opening_validity_rate: f64,
    pub overlapping_walls: usize,
    pub duplicate_columns: usize,
    pub wall_count: usize,
    pub opening_count: usize,
    pub slab_count: usize,
    pub column_count: usize,
    pub width_error_m: f64,
    pub depth_error_m: f64,
    pub doors_error: i32,
    pub wins_error: i32,
    pub cols_error: i32,
}

/// Complete validation report produced by [`validate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationReport {
    pub is_valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub metrics: ValidationMetrics,
}

impl ValidationReport {
    /// Composite engineering quality score used by Best-of-N verifier-guided sampling.
    /// Higher is better.
    pub fn quality_score(&self) -> f64 {
        let m = &self.metrics;
        let mut score = 0.0;
        if self.is_valid {
            score += 100.0;
        } else {
            score -= 25.0 * (self.errors.len() as f64);
        }
        if m.exterior_closed {
            score += 60.0;
        }
        score += 20.0 * m.opening_validity_rate;
        score -= 30.0 * (m.overlapping_walls as f64);
        score -= 10.0 * (m.duplicate_columns as f64);
        score -= 12.0 * (m.width_error_m + m.depth_error_m);
        score -= 2.5 * (m.doors_error.unsigned_abs() as f64);
        score -= 2.0 * (m.wins_error.unsigned_abs() as f64);
        score -= 1.0 * (m.cols_error.unsigned_abs() as f64);
        if m.slab_count == 1 {
            score += 10.0;
        } else if m.slab_count == 0 {
            score -= 10.0;
        }
        if m.column_count > 0 {
            score += 5.0;
        }
        score
    }
}

/// Validates geometric integrity, opening fit, wall non-overlap, perimeter closure,
/// and `<SPEC>` consistency.
pub fn validate(floor: &FloorIr) -> ValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    if floor.level_height.0 < Tick::from_meters(2.0).0 {
        errors.push(format!(
            "level height {}m is below 2.00m minimum",
            floor.level_height
        ));
    }

    if floor.walls.is_empty() {
        errors.push("floor has no walls".into());
    }

    if floor.slabs.is_empty() {
        warnings.push("floor has no slabs".into());
    }

    // Validate slabs
    for (idx, slab) in floor.slabs.iter().enumerate() {
        match slab {
            Slab::Rect {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => {
                if x2.0 <= x1.0 || y2.0 <= y1.0 {
                    errors.push(format!("slab #{idx} has non-positive area"));
                }
                if thickness.0 == 0 {
                    errors.push(format!("slab #{idx} has zero thickness"));
                }
            }
            Slab::Poly { thickness, points } => {
                if points.len() < 3 {
                    errors.push(format!("poly slab #{idx} has fewer than 3 points"));
                }
                if thickness.0 == 0 {
                    errors.push(format!("poly slab #{idx} has zero thickness"));
                }
            }
        }
    }

    // Detect duplicate or collinear-overlapping walls
    let mut overlapping_walls = 0usize;
    for i in 0..floor.walls.len() {
        for j in (i + 1)..floor.walls.len() {
            if walls_overlap_collinear(&floor.walls[i], &floor.walls[j]) {
                overlapping_walls += 1;
                errors.push(format!("walls #{i} and #{j} overlap collinearly"));
            }
        }
    }

    // Validate walls and hosted openings
    let mut total_openings = 0usize;
    let mut valid_openings = 0usize;
    let mut doors_actual = 0u16;
    let mut wins_actual = 0u16;

    let mut min_x = u16::MAX;
    let mut min_y = u16::MAX;
    let mut max_x = 0u16;
    let mut max_y = 0u16;

    let mut ext_endpoint_degree: HashMap<(u16, u16), usize> = HashMap::new();
    let mut ext_wall_count = 0usize;

    for (w_idx, wall) in floor.walls.iter().enumerate() {
        let len_m = wall.length_meters();
        if len_m < 0.05 {
            errors.push(format!("wall #{w_idx} is degenerate (zero length)"));
        }
        if wall.thickness.0 == 0 {
            errors.push(format!("wall #{w_idx} has zero thickness"));
        }

        min_x = min_x.min(wall.x1.0).min(wall.x2.0);
        min_y = min_y.min(wall.y1.0).min(wall.y2.0);
        max_x = max_x.max(wall.x1.0).max(wall.x2.0);
        max_y = max_y.max(wall.y1.0).max(wall.y2.0);

        if wall.role == WallRole::Ext {
            ext_wall_count += 1;
            *ext_endpoint_degree.entry((wall.x1.0, wall.y1.0)).or_insert(0) += 1;
            *ext_endpoint_degree.entry((wall.x2.0, wall.y2.0)).or_insert(0) += 1;
        }

        let mut intervals: Vec<(f64, f64, usize)> = Vec::with_capacity(wall.openings.len());
        for (o_idx, op) in wall.openings.iter().enumerate() {
            total_openings += 1;
            match op.kind {
                OpeningKind::Door => doors_actual += 1,
                OpeningKind::Win => wins_actual += 1,
            }

            let mut op_ok = true;
            let start = op.dist.to_meters();
            let end = start + op.width.to_meters();
            if op.width.0 == 0 || op.height.0 == 0 {
                errors.push(format!("wall #{w_idx} opening #{o_idx} has zero dimension"));
                op_ok = false;
            }
            if end > len_m + 0.025 {
                errors.push(format!(
                    "wall #{w_idx} opening #{o_idx} exceeds wall length ({end:.2}m > {len_m:.2}m)"
                ));
                op_ok = false;
            }
            if op.sill.0 + op.height.0 > floor.level_height.0 {
                errors.push(format!(
                    "wall #{w_idx} opening #{o_idx} exceeds level height"
                ));
                op_ok = false;
            }

            for &(prev_s, prev_e, prev_idx) in &intervals {
                if start < prev_e - 0.01 && prev_s < end - 0.01 {
                    errors.push(format!(
                        "wall #{w_idx} openings #{prev_idx} and #{o_idx} overlap"
                    ));
                    op_ok = false;
                }
            }
            intervals.push((start, end, o_idx));

            if op_ok {
                valid_openings += 1;
            }
        }
    }

    // Validate columns and check duplicates
    let mut seen_cols: HashSet<(u16, u16)> = HashSet::new();
    let mut duplicate_columns = 0usize;
    for (c_idx, col) in floor.columns.iter().enumerate() {
        if col.width.0 == 0 || col.depth.0 == 0 {
            errors.push(format!("column #{c_idx} has zero cross-section"));
        }
        if !seen_cols.insert((col.x.0, col.y.0)) {
            duplicate_columns += 1;
            warnings.push(format!("column #{c_idx} duplicates position ({}, {})", col.x, col.y));
        }
    }

    // Exterior perimeter closure check
    let exterior_closed = if ext_wall_count >= 3 {
        ext_endpoint_degree.iter().all(|(&(px, py), &deg)| {
            deg >= 2 || point_lies_on_any_ext_wall_interior(px, py, floor)
        })
    } else {
        false
    };

    if ext_wall_count >= 3 && !exterior_closed {
        warnings.push("exterior wall perimeter has open endpoint(s)".into());
    }

    let actual_w_m = if max_x >= min_x {
        Tick(max_x - min_x).to_meters()
    } else {
        0.0
    };
    let actual_d_m = if max_y >= min_y {
        Tick(max_y - min_y).to_meters()
    } else {
        0.0
    };
    let width_error_m = (actual_w_m - floor.spec.width.to_meters()).abs();
    let depth_error_m = (actual_d_m - floor.spec.depth.to_meters()).abs();

    let doors_error = doors_actual as i32 - floor.spec.doors as i32;
    let wins_error = wins_actual as i32 - floor.spec.wins as i32;
    let cols_error = floor.columns.len() as i32 - floor.spec.cols as i32;

    if doors_error != 0 {
        warnings.push(format!(
            "spec DOORS={} differs from actual={doors_actual}",
            floor.spec.doors
        ));
    }
    if wins_error != 0 {
        warnings.push(format!(
            "spec WINS={} differs from actual={wins_actual}",
            floor.spec.wins
        ));
    }

    let opening_validity_rate = if total_openings == 0 {
        1.0
    } else {
        valid_openings as f64 / total_openings as f64
    };

    ValidationReport {
        is_valid: errors.is_empty(),
        errors,
        warnings,
        metrics: ValidationMetrics {
            exterior_closed,
            opening_validity_rate,
            overlapping_walls,
            duplicate_columns,
            wall_count: floor.walls.len(),
            opening_count: total_openings,
            slab_count: floor.slabs.len(),
            column_count: floor.columns.len(),
            width_error_m,
            depth_error_m,
            doors_error,
            wins_error,
            cols_error,
        },
    }
}

/// Returns `true` if two walls are identical or share a strictly positive collinear overlap.
pub fn walls_overlap_collinear(a: &Wall, b: &Wall) -> bool {
    segments_overlap_collinear(
        (a.x1.0, a.y1.0, a.x2.0, a.y2.0),
        (b.x1.0, b.y1.0, b.x2.0, b.y2.0),
    )
}

/// Checks if two 2D segments (in tick coordinates) are identical or overlap collinearly
/// over a non-zero interior interval.
pub fn segments_overlap_collinear(a: (u16, u16, u16, u16), b: (u16, u16, u16, u16)) -> bool {
    let (ax1, ay1, ax2, ay2) = a;
    let (bx1, by1, bx2, by2) = b;

    // Identical segment (either direction)
    if (ax1 == bx1 && ay1 == by1 && ax2 == bx2 && ay2 == by2)
        || (ax1 == bx2 && ay1 == by2 && ax2 == bx1 && ay2 == by1)
    {
        return true;
    }

    // Fast exact axis-aligned checks (covers 99% of walls)
    if ay1 == ay2 && by1 == by2 && ay1 == by1 {
        let (a_lo, a_hi) = (ax1.min(ax2), ax1.max(ax2));
        let (b_lo, b_hi) = (bx1.min(bx2), bx1.max(bx2));
        return a_lo < b_hi && b_lo < a_hi;
    }
    if ax1 == ax2 && bx1 == bx2 && ax1 == bx1 {
        let (a_lo, a_hi) = (ay1.min(ay2), ay1.max(ay2));
        let (b_lo, b_hi) = (by1.min(by2), by1.max(by2));
        return a_lo < b_hi && b_lo < a_hi;
    }

    // General collinear check via cross products
    let dx = ax2 as i64 - ax1 as i64;
    let dy = ay2 as i64 - ay1 as i64;
    let c1 = dx * (by1 as i64 - ay1 as i64) - dy * (bx1 as i64 - ax1 as i64);
    let c2 = dx * (by2 as i64 - ay1 as i64) - dy * (bx2 as i64 - ax1 as i64);
    if c1 != 0 || c2 != 0 {
        return false;
    }

    // Project onto dominant axis
    if dx.abs() >= dy.abs() {
        let (a_lo, a_hi) = (ax1.min(ax2), ax1.max(ax2));
        let (b_lo, b_hi) = (bx1.min(bx2), bx1.max(bx2));
        a_lo < b_hi && b_lo < a_hi
    } else {
        let (a_lo, a_hi) = (ay1.min(ay2), ay1.max(ay2));
        let (b_lo, b_hi) = (by1.min(by2), by1.max(by2));
        a_lo < b_hi && b_lo < a_hi
    }
}

fn point_lies_on_any_ext_wall_interior(px: u16, py: u16, floor: &FloorIr) -> bool {
    let pxf = px as f64;
    let pyf = py as f64;
    for w in &floor.walls {
        if w.role != WallRole::Ext {
            continue;
        }
        if (w.x1.0 == px && w.y1.0 == py) || (w.x2.0 == px && w.y2.0 == py) {
            continue;
        }
        let x1 = w.x1.0 as f64;
        let y1 = w.y1.0 as f64;
        let x2 = w.x2.0 as f64;
        let y2 = w.y2.0 as f64;
        let dx = x2 - x1;
        let dy = y2 - y1;
        let len2 = dx * dx + dy * dy;
        if len2 < 1e-6 {
            continue;
        }
        let t = ((pxf - x1) * dx + (pyf - y1) * dy) / len2;
        if t > 0.01 && t < 0.99 {
            let proj_x = x1 + t * dx;
            let proj_y = y1 + t * dy;
            let dist2 = (pxf - proj_x).powi(2) + (pyf - proj_y).powi(2);
            if dist2 <= 0.25 {
                return true;
            }
        }
    }
    false
}
