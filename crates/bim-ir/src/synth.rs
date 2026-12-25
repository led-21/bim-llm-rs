//! Procedural architectural floor-plan generator for synthetic pretraining.
//!
//! Uses Binary Space Partitioning (BSP) over rectangular footprints (plus optional L-shape
//! cutouts) to produce 100% geometrically valid `BIM-IR v1` floor plans:
//! - Closed exterior perimeter (`W EXT`)
//! - Connected interior rooms via a spanning tree of doorways (`W INT` + `O DOOR`)
//! - Exterior entry door and non-overlapping exterior windows (`O WIN`)
//! - Matching floor slab (`SR` or `SP`)
//! - Structural column grid (`C`) placed at wall intersections

use std::collections::{BTreeSet, HashMap};

use rand::Rng;

use crate::canonical::canonicalize;
use crate::{Column, FloorIr, FloorSpec, Opening, OpeningKind, Slab, Tick, Wall, WallRole};

#[derive(Debug, Clone, Copy)]
struct Rect {
    x1: u16, // in 5 cm ticks
    y1: u16,
    x2: u16,
    y2: u16,
}

impl Rect {
    fn w(self) -> u16 {
        self.x2 - self.x1
    }
    fn d(self) -> u16 {
        self.y2 - self.y1
    }
    fn area(self) -> u32 {
        self.w() as u32 * self.d() as u32
    }
}

/// Generates a single geometrically valid synthetic [`FloorIr`].
pub fn generate_synthetic_floor<R: Rng + ?Sized>(rng: &mut R) -> FloorIr {
    // Footprint: width in [7.0m, 20.0m], depth in [6.0m, 16.0m] snapped to 0.5m (10 ticks)
    let width_ticks = rng.gen_range(14..=40) * 10;
    let depth_ticks = rng.gen_range(12..=32) * 10;

    let heights = [56u16, 60, 62, 66]; // 2.80m, 3.00m, 3.10m, 3.30m
    let level_height = Tick(heights[rng.gen_range(0..heights.len())]);

    let ext_t = if rng.gen_bool(0.6) {
        Tick(4) // 0.20m
    } else {
        Tick(5) // 0.25m
    };
    let int_t = Tick(3); // 0.15m
    let slab_t = if rng.gen_bool(0.7) { Tick(3) } else { Tick(4) };

    let target_rooms = rng.gen_range(2..=7);
    let min_room_side = 50u16; // 2.50m

    // 1. BSP room subdivision
    let mut rooms = vec![Rect {
        x1: 0,
        y1: 0,
        x2: width_ticks,
        y2: depth_ticks,
    }];

    while rooms.len() < target_rooms {
        // Pick the largest splittable room
        let candidate = rooms
            .iter()
            .enumerate()
            .filter(|(_, r)| r.w() >= min_room_side * 2 || r.d() >= min_room_side * 2)
            .max_by_key(|(_, r)| r.area())
            .map(|(i, _)| i);

        let Some(idx) = candidate else {
            break;
        };
        let r = rooms[idx];
        let can_split_x = r.w() >= min_room_side * 2;
        let can_split_y = r.d() >= min_room_side * 2;

        let split_x = match (can_split_x, can_split_y) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => {
                if r.w() > r.d() + 20 {
                    true
                } else if r.d() > r.w() + 20 {
                    false
                } else {
                    rng.gen_bool(0.5)
                }
            }
            (false, false) => break,
        };

        if split_x {
            let lo = (r.x1 + min_room_side) / 5;
            let hi = (r.x2 - min_room_side) / 5;
            if lo > hi {
                break;
            }
            let sx = rng.gen_range(lo..=hi) * 5;
            rooms[idx] = Rect {
                x1: r.x1,
                y1: r.y1,
                x2: sx,
                y2: r.y2,
            };
            rooms.push(Rect {
                x1: sx,
                y1: r.y1,
                x2: r.x2,
                y2: r.y2,
            });
        } else {
            let lo = (r.y1 + min_room_side) / 5;
            let hi = (r.y2 - min_room_side) / 5;
            if lo > hi {
                break;
            }
            let sy = rng.gen_range(lo..=hi) * 5;
            rooms[idx] = Rect {
                x1: r.x1,
                y1: r.y1,
                x2: r.x2,
                y2: sy,
            };
            rooms.push(Rect {
                x1: r.x1,
                y1: sy,
                x2: r.x2,
                y2: r.y2,
            });
        }
    }

    // 2. Collect elementary wall segments along room edges (splitting at every grid coordinate)
    let xs: Vec<u16> = rooms
        .iter()
        .flat_map(|r| [r.x1, r.x2])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let ys: Vec<u16> = rooms
        .iter()
        .flat_map(|r| [r.y1, r.y2])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    // Map each elementary segment -> list of adjacent room indices
    type SegKey = (u16, u16, u16, u16); // (x1, y1, x2, y2) with (x1,y1) < (x2,y2)
    let mut seg_rooms: HashMap<SegKey, Vec<usize>> = HashMap::new();

    for (r_idx, r) in rooms.iter().enumerate() {
        // Horizontal bottom & top edges
        for win in xs.windows(2) {
            let (ax, bx) = (win[0], win[1]);
            if ax >= r.x1 && bx <= r.x2 {
                seg_rooms.entry((ax, r.y1, bx, r.y1)).or_default().push(r_idx);
                seg_rooms.entry((ax, r.y2, bx, r.y2)).or_default().push(r_idx);
            }
        }
        // Vertical left & right edges
        for win in ys.windows(2) {
            let (ay, by) = (win[0], win[1]);
            if ay >= r.y1 && by <= r.y2 {
                seg_rooms.entry((r.x1, ay, r.x1, by)).or_default().push(r_idx);
                seg_rooms.entry((r.x2, ay, r.x2, by)).or_default().push(r_idx);
            }
        }
    }

    // 3. Build spanning tree of interior doorways so all rooms are connected
    let mut parent: Vec<usize> = (0..rooms.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }

    let mut door_segs: HashMap<SegKey, Opening> = HashMap::new();
    let mut interior_candidates: Vec<(SegKey, usize, usize, u16)> = seg_rooms
        .iter()
        .filter_map(|(&seg, adj)| {
            if adj.len() == 2 {
                let len = (seg.2 - seg.0).max(seg.3 - seg.1);
                if len >= 26 {
                    // >= 1.30m to comfortably fit a 0.80m door
                    return Some((seg, adj[0], adj[1], len));
                }
            }
            None
        })
        .collect();

    // Sort longest shared wall first so doors go on wide walls
    interior_candidates.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| a.0.cmp(&b.0)));

    for (seg, a, b, len) in interior_candidates {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
            let door_w = 16u16; // 0.80m
            let margin = 8u16; // 0.40m clearance from corners/columns
            let max_dist = len.saturating_sub(door_w + margin);
            let dist = if max_dist > margin {
                rng.gen_range(margin..=max_dist)
            } else {
                (len - door_w) / 2
            };
            door_segs.insert(
                seg,
                Opening {
                    kind: OpeningKind::Door,
                    dist: Tick(dist),
                    width: Tick(door_w),
                    height: Tick(42), // 2.10m
                    sill: Tick(0),
                },
            );
        }
    }

    // 4. Exterior entry door on the largest room's longest exterior edge
    let largest_room = rooms
        .iter()
        .enumerate()
        .max_by_key(|(_, r)| r.area())
        .map(|(i, _)| i)
        .unwrap_or(0);

    let entry_seg = seg_rooms
        .iter()
        .filter(|(_, adj)| adj.len() == 1 && adj[0] == largest_room)
        .map(|(&seg, _)| (seg, (seg.2 - seg.0).max(seg.3 - seg.1)))
        .filter(|&(_, len)| len >= 32)
        .max_by_key(|&(_, len)| len)
        .map(|(seg, _)| seg);

    if let Some(seg) = entry_seg {
        let len = (seg.2 - seg.0).max(seg.3 - seg.1);
        let door_w = 20u16; // 1.00m
        let dist = (len - door_w) / 2;
        door_segs.insert(
            seg,
            Opening {
                kind: OpeningKind::Door,
                dist: Tick(dist),
                width: Tick(door_w),
                height: Tick(42), // 2.10m
                sill: Tick(0),
            },
        );
    }

    // 5. Assemble Wall structs + exterior windows
    let mut walls = Vec::with_capacity(seg_rooms.len());
    let mut sorted_segs: Vec<(SegKey, Vec<usize>)> = seg_rooms.into_iter().collect();
    sorted_segs.sort_by_key(|(k, _)| *k);

    for (seg, adj) in sorted_segs {
        let is_ext = adj.len() == 1;
        let len = (seg.2 - seg.0).max(seg.3 - seg.1);
        let mut openings = Vec::new();

        if let Some(door) = door_segs.remove(&seg) {
            openings.push(door);
        } else if is_ext && len >= 40 && rng.gen_bool(0.75) {
            // Place a centered window on exterior walls >= 2.00m
            let win_w = if len >= 70 {
                rng.gen_range(3..=5) * 8 // 1.20m..2.00m
            } else {
                24 // 1.20m
            }
            .min(len.saturating_sub(12));
            let dist = (len - win_w) / 2;
            let win_h = if rng.gen_bool(0.7) { 24 } else { 28 }; // 1.20m or 1.40m
            let sill = 20; // 1.00m
            if sill + win_h <= level_height.0 {
                openings.push(Opening {
                    kind: OpeningKind::Win,
                    dist: Tick(dist),
                    width: Tick(win_w),
                    height: Tick(win_h),
                    sill: Tick(sill),
                });
            }
        }

        walls.push(Wall {
            role: if is_ext { WallRole::Ext } else { WallRole::Int },
            x1: Tick(seg.0),
            y1: Tick(seg.1),
            x2: Tick(seg.2),
            y2: Tick(seg.3),
            thickness: if is_ext { ext_t } else { int_t },
            openings,
        });
    }

    // 6. Place structural columns at key wall intersections (corners + spaced grid nodes)
    let mut node_degree: HashMap<(u16, u16), usize> = HashMap::new();
    for w in &walls {
        *node_degree.entry((w.x1.0, w.y1.0)).or_insert(0) += 1;
        *node_degree.entry((w.x2.0, w.y2.0)).or_insert(0) += 1;
    }

    let col_size = if rng.gen_bool(0.7) { Tick(5) } else { Tick(6) }; // 0.25m or 0.30m
    let mut columns: Vec<Column> = Vec::new();
    let mut nodes: Vec<(u16, u16)> = node_degree
        .into_iter()
        .filter(|&((x, y), deg)| {
            let is_corner = (x == 0 || x == width_ticks) && (y == 0 || y == depth_ticks);
            is_corner || deg >= 3
        })
        .map(|(pt, _)| pt)
        .collect();
    nodes.sort_by_key(|&(x, y)| (y, x));

    for (x, y) in nodes {
        let too_close = columns.iter().any(|c| {
            let dx = c.x.0 as f64 - x as f64;
            let dy = c.y.0 as f64 - y as f64;
            dx.hypot(dy) < 40.0 // keep at least 2.0m between columns
        });
        let is_corner = (x == 0 || x == width_ticks) && (y == 0 || y == depth_ticks);
        if is_corner || !too_close {
            columns.push(Column {
                x: Tick(x),
                y: Tick(y),
                width: col_size,
                depth: col_size,
            });
        }
    }

    let slabs = vec![Slab::Rect {
        x1: Tick(0),
        y1: Tick(0),
        x2: Tick(width_ticks),
        y2: Tick(depth_ticks),
        thickness: slab_t,
    }];

    let mut floor = FloorIr {
        spec: FloorSpec {
            width: Tick(width_ticks),
            depth: Tick(depth_ticks),
            height: level_height,
            rooms: rooms.len() as u16,
            doors: 0,
            wins: 0,
            cols: columns.len() as u16,
        },
        level_height,
        slabs,
        walls,
        columns,
    };

    canonicalize(&mut floor);
    floor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validator::validate;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn synthetic_generator_produces_100_percent_valid_closed_floors() {
        let mut rng = StdRng::seed_from_u64(2026);
        for i in 0..200 {
            let floor = generate_synthetic_floor(&mut rng);
            let report = validate(&floor);
            assert!(
                report.is_valid,
                "synthetic floor #{i} invalid: {:?}",
                report.errors
            );
            assert!(
                report.metrics.exterior_closed,
                "synthetic floor #{i} perimeter not closed"
            );
            assert_eq!(report.metrics.opening_validity_rate, 1.0);
            assert!(floor.estimated_tokens() <= 1024);
        }
    }
}
