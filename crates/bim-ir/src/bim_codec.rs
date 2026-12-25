//! Bidirectional DotNetBIM `.bim` JSON compiler and real-project floor extractor.

use std::collections::{HashMap, VecDeque};

use anyhow::Result;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::canonical::{canonicalize, dihedral_hash};
use crate::{Column, FloorIr, FloorSpec, Opening, OpeningKind, Slab, Tick, Wall, WallRole};

/// Filtering options when extracting single-floor plans from real `.bim` projects.
#[derive(Debug, Clone)]
pub struct ExtractConfig {
    pub min_walls: usize,
    pub max_walls: usize,
    pub max_extent_meters: f64,
    pub max_tokens: usize,
    pub max_poly_vertices: usize,
}

impl Default for ExtractConfig {
    fn default() -> Self {
        Self {
            min_walls: 3,
            max_walls: 80,
            max_extent_meters: 48.0,
            max_tokens: 1024,
            max_poly_vertices: 16,
        }
    }
}

/// One extracted, canonicalized floor together with provenance metadata.
#[derive(Debug, Clone)]
pub struct ExtractedFloor {
    pub level_id: String,
    pub dihedral_hash: String,
    pub floor: FloorIr,
}

/// Compiles a [`FloorIr`] deterministically into a DotNetBIM-compatible `.bim` JSON string.
pub fn compile_to_bim_json(floor: &FloorIr, project_name: &str) -> Result<String> {
    let level_id = "lvl-0";
    let level_h = floor.level_height.to_meters();

    let mut elements: Vec<Value> = Vec::new();

    // 1. Slabs
    for (idx, slab) in floor.slabs.iter().enumerate() {
        let (profile, thickness) = match slab {
            Slab::Rect {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => (
                vec![
                    pt_json(x1.to_meters(), y1.to_meters()),
                    pt_json(x2.to_meters(), y1.to_meters()),
                    pt_json(x2.to_meters(), y2.to_meters()),
                    pt_json(x1.to_meters(), y2.to_meters()),
                ],
                thickness.to_meters(),
            ),
            Slab::Poly { thickness, points } => (
                points
                    .iter()
                    .map(|(x, y)| pt_json(x.to_meters(), y.to_meters()))
                    .collect(),
                thickness.to_meters(),
            ),
        };

        elements.push(json!({
            "$type": "slab",
            "profile": profile,
            "holes": [],
            "thicknessMeters": round2(thickness),
            "elevationOffsetMeters": round2(-thickness),
            "isStructural": true,
            "id": short_id(),
            "ifcGlobalId": ifc_guid(),
            "name": format!("Slab {}", idx + 1),
            "levelId": level_id,
            "materialId": "mat-concrete",
            "materialBindings": [],
            "parameters": {}
        }));
    }

    // 2. Walls + Openings
    for (w_idx, wall) in floor.walls.iter().enumerate() {
        let wall_id = short_id();
        let (is_structural, material_id, label) = match wall.role {
            WallRole::Ext => (false, "mat-masonry", format!("Exterior Wall {}", w_idx + 1)),
            WallRole::Int => (false, "mat-masonry", format!("Interior Wall {}", w_idx + 1)),
            WallRole::Str => (true, "mat-concrete", format!("Structural Wall {}", w_idx + 1)),
        };

        elements.push(json!({
            "$type": "wall",
            "isStructural": is_structural,
            "start": pt_json(wall.x1.to_meters(), wall.y1.to_meters()),
            "end": pt_json(wall.x2.to_meters(), wall.y2.to_meters()),
            "thicknessMeters": round2(wall.thickness.to_meters()),
            "baseOffsetMeters": 0.0,
            "heightMeters": round2(level_h),
            "bulge": 0.0,
            "locationLine": "centerline",
            "id": wall_id,
            "ifcGlobalId": ifc_guid(),
            "name": label,
            "levelId": level_id,
            "materialId": material_id,
            "materialBindings": [],
            "parameters": {}
        }));

        for (o_idx, op) in wall.openings.iter().enumerate() {
            let (kind, mat, name) = match op.kind {
                OpeningKind::Door => ("door", "mat-wood", format!("Door {}-{}", w_idx + 1, o_idx + 1)),
                OpeningKind::Win => ("window", "mat-glass", format!("Window {}-{}", w_idx + 1, o_idx + 1)),
            };
            elements.push(json!({
                "$type": "opening",
                "wallId": wall_id,
                "kind": kind,
                "distanceAlongWallMeters": round2(op.dist.to_meters()),
                "widthMeters": round2(op.width.to_meters()),
                "heightMeters": round2(op.height.to_meters()),
                "sillHeightMeters": round2(op.sill.to_meters()),
                "flipFacing": false,
                "flipHand": false,
                "id": short_id(),
                "ifcGlobalId": ifc_guid(),
                "name": name,
                "levelId": level_id,
                "materialId": mat,
                "materialBindings": [],
                "parameters": {}
            }));
        }
    }

    // 3. Columns
    for (c_idx, col) in floor.columns.iter().enumerate() {
        elements.push(json!({
            "$type": "column",
            "center": pt_json(col.x.to_meters(), col.y.to_meters()),
            "widthMeters": round2(col.width.to_meters()),
            "depthMeters": round2(col.depth.to_meters()),
            "heightMeters": round2(level_h),
            "baseOffsetMeters": 0.0,
            "rotationDegrees": 0.0,
            "analyticalOffsetMeters": pt_json(0.0, 0.0),
            "sectionId": null,
            "structuralSystem": "reinforcedConcrete",
            "id": short_id(),
            "ifcGlobalId": ifc_guid(),
            "name": format!("Column {}", c_idx + 1),
            "levelId": level_id,
            "materialId": "mat-concrete",
            "materialBindings": [],
            "parameters": {}
        }));
    }

    let doc = json!({
        "schemaVersion": 1,
        "projectName": project_name,
        "ifcProjectGlobalId": ifc_guid(),
        "ifcSiteGlobalId": ifc_guid(),
        "ifcBuildingGlobalId": ifc_guid(),
        "ifcRelationshipGuids": {},
        "levels": [
            {
                "id": level_id,
                "ifcGlobalId": ifc_guid(),
                "name": "01 - Ground Floor",
                "elevationMeters": 0.0,
                "defaultHeightMeters": round2(level_h)
            }
        ],
        "materials": default_materials(),
        "elements": elements,
        "activeLevelId": level_id
    });

    Ok(serde_json::to_string_pretty(&doc)?)
}

/// Extracts single-floor [`FloorIr`] records from a real DotNetBIM `.bim` JSON document.
pub fn extract_floors_from_bim(
    json_str: &str,
    config: &ExtractConfig,
) -> Result<Vec<ExtractedFloor>> {
    let root: Value = serde_json::from_str(json_str)?;
    let mut level_heights: HashMap<String, f64> = HashMap::new();

    if let Some(levels) = root.get("levels").and_then(|v| v.as_array()) {
        for lvl in levels {
            if let Some(id) = lvl.get("id").and_then(|v| v.as_str()) {
                let h = lvl
                    .get("defaultHeightMeters")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(3.0);
                level_heights.insert(id.to_string(), h);
            }
        }
    }

    let Some(elements) = root.get("elements").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };

    // Group core primitives by levelId
    let mut by_level: HashMap<String, Vec<&Value>> = HashMap::new();
    for el in elements {
        let Some(ty) = el.get("$type").and_then(|v| v.as_str()) else {
            continue;
        };
        if matches!(ty, "wall" | "opening" | "slab" | "column") {
            let lid = el
                .get("levelId")
                .and_then(|v| v.as_str())
                .unwrap_or("lvl-0")
                .to_string();
            by_level.entry(lid).or_default().push(el);
        }
    }

    let mut extracted = Vec::new();

    for (lid, els) in by_level {
        let raw_walls: Vec<&Value> = els
            .iter()
            .copied()
            .filter(|e| e.get("$type").and_then(|v| v.as_str()) == Some("wall"))
            .collect();

        if raw_walls.len() < config.min_walls || raw_walls.len() > config.max_walls {
            continue;
        }

        // Collect all XY coordinates to check extent and normalize origin before quantization
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        let mut include_xy = |x: f64, y: f64| {
            if x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        };

        for w in &raw_walls {
            if let Some((x, y)) = read_xy(w.get("start")) {
                include_xy(x, y);
            }
            if let Some((x, y)) = read_xy(w.get("end")) {
                include_xy(x, y);
            }
        }
        for el in &els {
            match el.get("$type").and_then(|v| v.as_str()) {
                Some("column") => {
                    if let Some((x, y)) = read_xy(el.get("center")) {
                        include_xy(x, y);
                    }
                }
                Some("slab") => {
                    if let Some(pts) = el.get("profile").and_then(|v| v.as_array()) {
                        for p in pts {
                            if let Some((x, y)) = read_xy(Some(p)) {
                                include_xy(x, y);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if !min_x.is_finite() || !min_y.is_finite() {
            continue;
        }
        let extent_x = max_x - min_x;
        let extent_y = max_y - min_y;
        if extent_x > config.max_extent_meters || extent_y > config.max_extent_meters {
            continue;
        }

        // Index openings by wallId
        let mut openings_by_wall: HashMap<String, Vec<Opening>> = HashMap::new();
        for el in &els {
            if el.get("$type").and_then(|v| v.as_str()) != Some("opening") {
                continue;
            }
            let Some(wid) = el.get("wallId").and_then(|v| v.as_str()) else {
                continue;
            };
            let kind = match el.get("kind").and_then(|v| v.as_str()) {
                Some("door") => OpeningKind::Door,
                _ => OpeningKind::Win,
            };
            let dist = el
                .get("distanceAlongWallMeters")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let width = el
                .get("widthMeters")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.9);
            let height = el
                .get("heightMeters")
                .and_then(|v| v.as_f64())
                .unwrap_or(2.1);
            let sill = el
                .get("sillHeightMeters")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            openings_by_wall
                .entry(wid.to_string())
                .or_default()
                .push(Opening {
                    kind,
                    dist: Tick::from_meters(dist),
                    width: Tick::from_meters(width),
                    height: Tick::from_meters(height),
                    sill: Tick::from_meters(sill),
                });
        }

        // Convert walls
        let mut walls = Vec::with_capacity(raw_walls.len());
        let mut wall_heights = Vec::new();
        for w in &raw_walls {
            let Some((sx, sy)) = read_xy(w.get("start")) else {
                continue;
            };
            let Some((ex, ey)) = read_xy(w.get("end")) else {
                continue;
            };
            let x1 = Tick::from_meters(sx - min_x);
            let y1 = Tick::from_meters(sy - min_y);
            let x2 = Tick::from_meters(ex - min_x);
            let y2 = Tick::from_meters(ey - min_y);
            if x1 == x2 && y1 == y2 {
                continue;
            }
            let thickness = Tick::from_meters(
                w.get("thicknessMeters")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.15)
                    .max(0.05),
            );
            if let Some(h) = w.get("heightMeters").and_then(|v| v.as_f64()) {
                if h >= 2.0 && h <= 6.0 {
                    wall_heights.push(h);
                }
            }

            let is_structural = w
                .get("isStructural")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let name_lower = w
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase();
            let role = if is_structural {
                WallRole::Str
            } else if name_lower.contains("fachada")
                || name_lower.contains("extern")
                || thickness.0 >= Tick::from_meters(0.20).0
                || is_on_bbox_boundary(sx, sy, ex, ey, min_x, min_y, max_x, max_y)
            {
                WallRole::Ext
            } else {
                WallRole::Int
            };

            let wid = w.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let openings = openings_by_wall.remove(wid).unwrap_or_default();

            walls.push(Wall {
                role,
                x1,
                y1,
                x2,
                y2,
                thickness,
                openings,
            });
        }

        if walls.len() < config.min_walls {
            continue;
        }

        // Convert slabs (detect rectangular slabs cleanly; simplify polygons via Douglas-Peucker)
        let mut slabs = Vec::new();
        for el in &els {
            if el.get("$type").and_then(|v| v.as_str()) != Some("slab") {
                continue;
            }
            let Some(raw_pts) = el.get("profile").and_then(|v| v.as_array()) else {
                continue;
            };
            let pts_f64: Vec<(f64, f64)> = raw_pts
                .iter()
                .filter_map(|p| read_xy(Some(p)))
                .map(|(x, y)| (x - min_x, y - min_y))
                .collect();
            if pts_f64.len() < 3 {
                continue;
            }
            let thickness = Tick::from_meters(
                el.get("thicknessMeters")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.15)
                    .max(0.05),
            );
            let simplified = simplify_closed_polygon(&pts_f64, 0.15, config.max_poly_vertices);
            let mut tick_pts: Vec<(Tick, Tick)> = simplified
                .into_iter()
                .map(|(x, y)| (Tick::from_meters(x), Tick::from_meters(y)))
                .collect();
            tick_pts.dedup();
            if tick_pts.len() >= 2 && tick_pts.first() == tick_pts.last() {
                tick_pts.pop();
            }
            if tick_pts.len() < 3 {
                continue;
            }
            if let Some((rx1, ry1, rx2, ry2)) = try_as_axis_aligned_rect(&tick_pts) {
                slabs.push(Slab::Rect {
                    x1: rx1,
                    y1: ry1,
                    x2: rx2,
                    y2: ry2,
                    thickness,
                });
            } else {
                slabs.push(Slab::Poly {
                    thickness,
                    points: tick_pts,
                });
            }
        }

        // Convert columns
        let mut columns = Vec::new();
        for el in &els {
            if el.get("$type").and_then(|v| v.as_str()) != Some("column") {
                continue;
            }
            let Some((cx, cy)) = read_xy(el.get("center")) else {
                continue;
            };
            let w = el
                .get("widthMeters")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25)
                .max(0.10);
            let d = el
                .get("depthMeters")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25)
                .max(0.10);
            columns.push(Column {
                x: Tick::from_meters(cx - min_x),
                y: Tick::from_meters(cy - min_y),
                width: Tick::from_meters(w),
                depth: Tick::from_meters(d),
            });
        }

        let level_h_m = level_heights
            .get(&lid)
            .copied()
            .filter(|&h| (2.2..=6.0).contains(&h))
            .or_else(|| {
                if wall_heights.is_empty() {
                    None
                } else {
                    wall_heights.sort_by(|a, b| a.total_cmp(b));
                    Some(wall_heights[wall_heights.len() / 2])
                }
            })
            .unwrap_or(3.0);

        let mut floor = FloorIr {
            spec: FloorSpec {
                width: Tick(0),
                depth: Tick(0),
                height: Tick::from_meters(level_h_m),
                rooms: 0,
                doors: 0,
                wins: 0,
                cols: 0,
            },
            level_height: Tick::from_meters(level_h_m),
            slabs,
            walls,
            columns,
        };

        canonicalize(&mut floor);
        floor.spec.rooms = estimate_enclosed_rooms(&floor);

        if floor.estimated_tokens() > config.max_tokens {
            continue;
        }

        let hash = dihedral_hash(&floor);
        extracted.push(ExtractedFloor {
            level_id: lid,
            dihedral_hash: hash,
            floor,
        });
    }

    Ok(extracted)
}

/// Estimates the number of enclosed interior rooms by rasterizing walls on a 25 cm grid
/// and counting interior connected components (excluding the exterior flood region).
pub fn estimate_enclosed_rooms(floor: &FloorIr) -> u16 {
    let step_ticks: usize = 5; // 25 cm cells
    let gw = (floor.spec.width.0 as usize / step_ticks) + 3;
    let gd = (floor.spec.depth.0 as usize / step_ticks) + 3;
    if gw > 250 || gd > 250 {
        return 0;
    }

    let mut grid = vec![0u8; gw * gd]; // 0 = empty, 1 = wall, 2 = visited

    // Rasterize walls (1-cell padding around the perimeter so outside is connected)
    for w in &floor.walls {
        let x1 = w.x1.0 as f64 / step_ticks as f64 + 1.0;
        let y1 = w.y1.0 as f64 / step_ticks as f64 + 1.0;
        let x2 = w.x2.0 as f64 / step_ticks as f64 + 1.0;
        let y2 = w.y2.0 as f64 / step_ticks as f64 + 1.0;
        let steps = ((x2 - x1).hypot(y2 - y1) * 2.0).ceil().max(1.0) as usize;
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let gx = (x1 + t * (x2 - x1)).round().clamp(0.0, (gw - 1) as f64) as usize;
            let gy = (y1 + t * (y2 - y1)).round().clamp(0.0, (gd - 1) as f64) as usize;
            grid[gy * gw + gx] = 1;
        }
    }

    let flood = |start_x: usize, start_y: usize, grid: &mut [u8]| -> usize {
        let mut q = VecDeque::new();
        grid[start_y * gw + start_x] = 2;
        q.push_back((start_x, start_y));
        let mut area_cells = 0usize;
        while let Some((cx, cy)) = q.pop_front() {
            area_cells += 1;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < gw && (ny as usize) < gd {
                    let idx = (ny as usize) * gw + (nx as usize);
                    if grid[idx] == 0 {
                        grid[idx] = 2;
                        q.push_back((nx as usize, ny as usize));
                    }
                }
            }
        }
        area_cells
    };

    // Flood outside from (0, 0)
    if grid[0] == 0 {
        flood(0, 0, &mut grid);
    }

    // Count enclosed components with area >= 1.0 m² (>= 16 cells of 0.25×0.25m)
    let mut rooms = 0u16;
    for y in 0..gd {
        for x in 0..gw {
            if grid[y * gw + x] == 0 {
                let cells = flood(x, y, &mut grid);
                if cells >= 16 {
                    rooms = rooms.saturating_add(1);
                }
            }
        }
    }
    rooms.min(32)
}

fn read_xy(val: Option<&Value>) -> Option<(f64, f64)> {
    let obj = val?.as_object()?;
    let x = obj.get("x")?.as_f64()?;
    let y = obj.get("y")?.as_f64()?;
    Some((x, y))
}

fn is_on_bbox_boundary(
    sx: f64,
    sy: f64,
    ex: f64,
    ey: f64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> bool {
    let tol = 0.25;
    ((sx - min_x).abs() < tol && (ex - min_x).abs() < tol)
        || ((sx - max_x).abs() < tol && (ex - max_x).abs() < tol)
        || ((sy - min_y).abs() < tol && (ey - min_y).abs() < tol)
        || ((sy - max_y).abs() < tol && (ey - max_y).abs() < tol)
}

fn try_as_axis_aligned_rect(pts: &[(Tick, Tick)]) -> Option<(Tick, Tick, Tick, Tick)> {
    if pts.len() != 4 {
        return None;
    }
    let min_x = pts.iter().map(|p| p.0).min()?;
    let max_x = pts.iter().map(|p| p.0).max()?;
    let min_y = pts.iter().map(|p| p.1).min()?;
    let max_y = pts.iter().map(|p| p.1).max()?;
    if min_x == max_x || min_y == max_y {
        return None;
    }
    let all_corners = pts
        .iter()
        .all(|&(x, y)| (x == min_x || x == max_x) && (y == min_y || y == max_y));
    if all_corners {
        Some((min_x, min_y, max_x, max_y))
    } else {
        None
    }
}

fn simplify_closed_polygon(pts: &[(f64, f64)], mut eps: f64, max_verts: usize) -> Vec<(f64, f64)> {
    if pts.len() <= max_verts {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    for _ in 0..8 {
        cur = rdp(&cur, eps);
        if cur.len() <= max_verts {
            return cur;
        }
        eps *= 1.6;
    }
    // Fallback uniform downsample if curve is still dense
    let step = (cur.len() as f64 / max_verts as f64).ceil() as usize;
    cur.into_iter().step_by(step.max(1)).take(max_verts).collect()
}

fn rdp(pts: &[(f64, f64)], eps: f64) -> Vec<(f64, f64)> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let (ax, ay) = pts[0];
    let (bx, by) = pts[pts.len() - 1];
    let mut max_dist = 0.0;
    let mut index = 0usize;
    for (i, &(px, py)) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = point_line_dist(px, py, ax, ay, bx, by);
        if d > max_dist {
            max_dist = d;
            index = i;
        }
    }
    if max_dist > eps {
        let mut left = rdp(&pts[..=index], eps);
        let right = rdp(&pts[index..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![pts[0], pts[pts.len() - 1]]
    }
}

fn point_line_dist(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let len = dx.hypot(dy);
    if len < 1e-9 {
        return (px - ax).hypot(py - ay);
    }
    ((py - ay) * dx - (px - ax) * dy).abs() / len
}

fn pt_json(x: f64, y: f64) -> Value {
    let rx = round2(x);
    let ry = round2(y);
    json!({ "x": rx, "y": ry, "length": (rx * rx + ry * ry).sqrt() })
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn short_id() -> String {
    Uuid::new_v4().simple().to_string()[..8].to_string()
}

/// Generates a 22-character IFC-style base64 GlobalId from UUIDv4.
fn ifc_guid() -> String {
    const TABLE: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let bytes = *Uuid::new_v4().as_bytes();
    let val = u128::from_be_bytes(bytes);
    let mut chars = ['0'; 22];
    for i in 0..22 {
        let shift = (21 - i) * 6;
        let idx = if shift < 128 { ((val >> shift) & 0x3F) as usize } else { 0 };
        chars[i] = TABLE[idx] as char;
    }
    chars.iter().collect()
}

fn default_materials() -> Value {
    json!([
        {
            "id": "mat-masonry",
            "name": "Plastered Masonry",
            "category": "Alvenaria",
            "colorHex": "#E2E8F0",
            "opacity": 1.0,
            "roughness": 0.85,
            "metallic": 0.0,
            "proceduralPattern": "Plaster",
            "patternScale": 1.0,
            "structural": null
        },
        {
            "id": "mat-concrete",
            "name": "Reinforced Concrete",
            "category": "Estrutura",
            "colorHex": "#94A3B8",
            "opacity": 1.0,
            "roughness": 0.75,
            "metallic": 0.0,
            "proceduralPattern": "Concrete",
            "patternScale": 1.0,
            "structural": {
                "family": "concrete",
                "densityKgPerM3": 2500,
                "youngsModulusMPa": 28000,
                "poissonsRatio": 0.2,
                "characteristicCompressiveStrengthMPa": 25
            }
        },
        {
            "id": "mat-wood",
            "name": "Hardwood Door",
            "category": "Esquadria",
            "colorHex": "#B45309",
            "opacity": 1.0,
            "roughness": 0.55,
            "metallic": 0.0,
            "proceduralPattern": "Wood",
            "patternScale": 1.0,
            "structural": null
        },
        {
            "id": "mat-glass",
            "name": "Tempered Glass",
            "category": "Vidro",
            "colorHex": "#38BDF8",
            "opacity": 0.38,
            "roughness": 0.08,
            "metallic": 0.05,
            "proceduralPattern": "Glass",
            "patternScale": 1.0,
            "structural": null
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::generate_synthetic_floor;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn compile_and_reextract_roundtrip() {
        let mut rng = StdRng::seed_from_u64(42);
        let floor = generate_synthetic_floor(&mut rng);
        let json_str = compile_to_bim_json(&floor, "Test Floor").unwrap();

        let extracted = extract_floors_from_bim(&json_str, &ExtractConfig::default()).unwrap();
        assert_eq!(extracted.len(), 1);
        let re = &extracted[0].floor;
        assert_eq!(re.walls.len(), floor.walls.len());
        assert_eq!(re.columns.len(), floor.columns.len());
        assert_eq!(re.slabs.len(), floor.slabs.len());
        assert_eq!(re.spec.doors, floor.spec.doors);
        assert_eq!(re.spec.wins, floor.spec.wins);
    }
}
