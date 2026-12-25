//! Geometric and architectural validation for `BIM-IR v1` floor plans.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::{FloorIr, OpeningKind, Slab, Tick, WallRole};

/// Structured geometric validation metrics for a floor plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub exterior_closed: bool,
    pub opening_validity_rate: f64,
    pub wall_count: usize,
    pub opening_count: usize,
    pub slab_count: usize,
    pub column_count: usize,
    pub width_error_m: f64,
    pub depth_error_m: f64,
}

/// Complete validation report produced by [`validate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationReport {
    pub is_valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub metrics: ValidationMetrics,
}

/// Validates geometric integrity, opening fit, perimeter closure, and `<SPEC>` consistency.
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

        // Check openings on this wall for bounds & pairwise overlap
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

    // Validate columns
    for (c_idx, col) in floor.columns.iter().enumerate() {
        if col.width.0 == 0 || col.depth.0 == 0 {
            errors.push(format!("column #{c_idx} has zero cross-section"));
        }
    }

    // Exterior perimeter closure: every exterior wall endpoint must connect to >= 2 exterior walls
    // (or lie on the interior of another collinear/perpendicular exterior wall).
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

    if doors_actual != floor.spec.doors {
        warnings.push(format!(
            "spec DOORS={} differs from actual={doors_actual}",
            floor.spec.doors
        ));
    }
    if wins_actual != floor.spec.wins {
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
            wall_count: floor.walls.len(),
            opening_count: total_openings,
            slab_count: floor.slabs.len(),
            column_count: floor.columns.len(),
            width_error_m,
            depth_error_m,
        },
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
