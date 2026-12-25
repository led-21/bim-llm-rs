//! Text serializer and parser for `BIM-IR v1`.

use std::fmt::Write as _;

use thiserror::Error;

use crate::{Column, FloorIr, FloorSpec, Opening, OpeningKind, Slab, Tick, Wall, WallRole};

#[derive(Debug, Error)]
pub enum DslError {
    #[error("line {line}: {message}")]
    Syntax { line: usize, message: String },
    #[error("missing required section: {0}")]
    MissingSection(&'static str),
}

/// Formats a [`FloorIr`] into canonical human-readable `BIM-IR v1` text.
pub fn format_ir(floor: &FloorIr) -> String {
    let mut out = String::with_capacity(1024);

    writeln!(out, "<SPEC>").unwrap();
    writeln!(out, "WIDTH {}", floor.spec.width).unwrap();
    writeln!(out, "DEPTH {}", floor.spec.depth).unwrap();
    writeln!(out, "HEIGHT {}", floor.spec.height).unwrap();
    writeln!(out, "ROOMS {}", floor.spec.rooms).unwrap();
    writeln!(out, "DOORS {}", floor.spec.doors).unwrap();
    writeln!(out, "WINS {}", floor.spec.wins).unwrap();
    writeln!(out, "COLS {}", floor.spec.cols).unwrap();
    writeln!(out, "</SPEC>").unwrap();

    writeln!(out, "<BIM>").unwrap();
    writeln!(out, "LVL {}", floor.level_height).unwrap();

    for slab in &floor.slabs {
        match slab {
            Slab::Rect {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => {
                writeln!(out, "SR {x1} {y1} {x2} {y2} {thickness}").unwrap();
            }
            Slab::Poly { thickness, points } => {
                write!(out, "SP {thickness}").unwrap();
                for (x, y) in points {
                    write!(out, " {x} {y}").unwrap();
                }
                writeln!(out, " END").unwrap();
            }
        }
    }

    for wall in &floor.walls {
        let role = match wall.role {
            WallRole::Ext => "EXT",
            WallRole::Int => "INT",
            WallRole::Str => "STR",
        };
        writeln!(
            out,
            "W {role} {} {} {} {} {}",
            wall.x1, wall.y1, wall.x2, wall.y2, wall.thickness
        )
        .unwrap();
        for op in &wall.openings {
            let kind = match op.kind {
                OpeningKind::Door => "DOOR",
                OpeningKind::Win => "WIN",
            };
            writeln!(
                out,
                "O {kind} {} {} {} {}",
                op.dist, op.width, op.height, op.sill
            )
            .unwrap();
        }
    }

    for col in &floor.columns {
        writeln!(out, "C {} {} {} {}", col.x, col.y, col.width, col.depth).unwrap();
    }

    writeln!(out, "</BIM>").unwrap();
    out
}

/// Parses a `BIM-IR v1` text document into a [`FloorIr`].
pub fn parse_ir(input: &str) -> Result<FloorIr, DslError> {
    #[derive(PartialEq, Eq)]
    enum Section {
        None,
        Spec,
        Bim,
    }

    let mut section = Section::None;
    let mut saw_spec = false;
    let mut saw_bim = false;

    let mut width = Tick(0);
    let mut depth = Tick(0);
    let mut height = Tick::from_meters(3.0);
    let mut rooms = 0u16;
    let mut doors = 0u16;
    let mut wins = 0u16;
    let mut cols = 0u16;

    let mut level_height: Option<Tick> = None;
    let mut slabs = Vec::new();
    let mut walls: Vec<Wall> = Vec::new();
    let mut columns = Vec::new();

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        match line {
            "<SPEC>" => {
                section = Section::Spec;
                saw_spec = true;
                continue;
            }
            "</SPEC>" => {
                section = Section::None;
                continue;
            }
            "<BIM>" => {
                section = Section::Bim;
                saw_bim = true;
                continue;
            }
            "</BIM>" => {
                section = Section::None;
                continue;
            }
            _ => {}
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        match section {
            Section::None => {
                return Err(DslError::Syntax {
                    line: line_no,
                    message: format!("unexpected token outside <SPEC>/<BIM>: '{line}'"),
                });
            }
            Section::Spec => {
                if parts.len() != 2 {
                    return Err(DslError::Syntax {
                        line: line_no,
                        message: format!("expected 'KEY VALUE' in <SPEC>, got '{line}'"),
                    });
                }
                match parts[0] {
                    "WIDTH" => width = parse_tick(parts[1], line_no)?,
                    "DEPTH" => depth = parse_tick(parts[1], line_no)?,
                    "HEIGHT" => height = parse_tick(parts[1], line_no)?,
                    "ROOMS" => rooms = parse_u16(parts[1], line_no)?,
                    "DOORS" => doors = parse_u16(parts[1], line_no)?,
                    "WINS" => wins = parse_u16(parts[1], line_no)?,
                    "COLS" => cols = parse_u16(parts[1], line_no)?,
                    other => {
                        return Err(DslError::Syntax {
                            line: line_no,
                            message: format!("unknown <SPEC> key '{other}'"),
                        });
                    }
                }
            }
            Section::Bim => match parts[0] {
                "LVL" => {
                    expect_len(&parts, 2, line_no)?;
                    level_height = Some(parse_tick(parts[1], line_no)?);
                }
                "SR" => {
                    expect_len(&parts, 6, line_no)?;
                    slabs.push(Slab::Rect {
                        x1: parse_tick(parts[1], line_no)?,
                        y1: parse_tick(parts[2], line_no)?,
                        x2: parse_tick(parts[3], line_no)?,
                        y2: parse_tick(parts[4], line_no)?,
                        thickness: parse_tick(parts[5], line_no)?,
                    });
                }
                "SP" => {
                    if parts.len() < 9 || *parts.last().unwrap() != "END" || (parts.len() - 3) % 2 != 0
                    {
                        return Err(DslError::Syntax {
                            line: line_no,
                            message: "invalid SP polygon syntax (expected: SP <t> x1 y1 ... END)"
                                .into(),
                        });
                    }
                    let thickness = parse_tick(parts[1], line_no)?;
                    let mut points = Vec::new();
                    let coord_slice = &parts[2..parts.len() - 1];
                    for pair in coord_slice.chunks_exact(2) {
                        points.push((parse_tick(pair[0], line_no)?, parse_tick(pair[1], line_no)?));
                    }
                    slabs.push(Slab::Poly { thickness, points });
                }
                "W" => {
                    expect_len(&parts, 7, line_no)?;
                    let role = match parts[1] {
                        "EXT" => WallRole::Ext,
                        "INT" => WallRole::Int,
                        "STR" => WallRole::Str,
                        other => {
                            return Err(DslError::Syntax {
                                line: line_no,
                                message: format!("unknown wall role '{other}'"),
                            });
                        }
                    };
                    walls.push(Wall {
                        role,
                        x1: parse_tick(parts[2], line_no)?,
                        y1: parse_tick(parts[3], line_no)?,
                        x2: parse_tick(parts[4], line_no)?,
                        y2: parse_tick(parts[5], line_no)?,
                        thickness: parse_tick(parts[6], line_no)?,
                        openings: Vec::new(),
                    });
                }
                "O" => {
                    expect_len(&parts, 6, line_no)?;
                    let host = walls.last_mut().ok_or_else(|| DslError::Syntax {
                        line: line_no,
                        message: "opening 'O' must immediately follow a wall 'W'".into(),
                    })?;
                    let kind = match parts[1] {
                        "DOOR" => OpeningKind::Door,
                        "WIN" => OpeningKind::Win,
                        other => {
                            return Err(DslError::Syntax {
                                line: line_no,
                                message: format!("unknown opening kind '{other}'"),
                            });
                        }
                    };
                    host.openings.push(Opening {
                        kind,
                        dist: parse_tick(parts[2], line_no)?,
                        width: parse_tick(parts[3], line_no)?,
                        height: parse_tick(parts[4], line_no)?,
                        sill: parse_tick(parts[5], line_no)?,
                    });
                }
                "C" => {
                    expect_len(&parts, 5, line_no)?;
                    columns.push(Column {
                        x: parse_tick(parts[1], line_no)?,
                        y: parse_tick(parts[2], line_no)?,
                        width: parse_tick(parts[3], line_no)?,
                        depth: parse_tick(parts[4], line_no)?,
                    });
                }
                other => {
                    return Err(DslError::Syntax {
                        line: line_no,
                        message: format!("unknown <BIM> command '{other}'"),
                    });
                }
            },
        }
    }

    if !saw_spec {
        return Err(DslError::MissingSection("<SPEC>"));
    }
    if !saw_bim {
        return Err(DslError::MissingSection("<BIM>"));
    }

    let level_height = level_height.unwrap_or(height);

    Ok(FloorIr {
        spec: FloorSpec {
            width,
            depth,
            height,
            rooms,
            doors,
            wins,
            cols,
        },
        level_height,
        slabs,
        walls,
        columns,
    })
}

fn expect_len(parts: &[&str], expected: usize, line: usize) -> Result<(), DslError> {
    if parts.len() != expected {
        return Err(DslError::Syntax {
            line,
            message: format!(
                "command '{}' expects {} tokens, got {}",
                parts[0],
                expected,
                parts.len()
            ),
        });
    }
    Ok(())
}

fn parse_tick(s: &str, line: usize) -> Result<Tick, DslError> {
    let val: f64 = s.parse().map_err(|_| DslError::Syntax {
        line,
        message: format!("invalid number '{s}'"),
    })?;
    if !val.is_finite() || val < 0.0 {
        return Err(DslError::Syntax {
            line,
            message: format!("coordinate/size must be finite and >= 0, got '{s}'"),
        });
    }
    Ok(Tick::from_meters(val))
}

fn parse_u16(s: &str, line: usize) -> Result<u16, DslError> {
    s.parse().map_err(|_| DslError::Syntax {
        line,
        message: format!("invalid integer '{s}'"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsl_roundtrip_exact() {
        let floor = FloorIr {
            spec: FloorSpec {
                width: Tick::from_meters(12.0),
                depth: Tick::from_meters(10.0),
                height: Tick::from_meters(3.0),
                rooms: 4,
                doors: 1,
                wins: 1,
                cols: 2,
            },
            level_height: Tick::from_meters(3.0),
            slabs: vec![
                Slab::Rect {
                    x1: Tick::from_meters(0.0),
                    y1: Tick::from_meters(0.0),
                    x2: Tick::from_meters(12.0),
                    y2: Tick::from_meters(10.0),
                    thickness: Tick::from_meters(0.15),
                },
                Slab::Poly {
                    thickness: Tick::from_meters(0.20),
                    points: vec![
                        (Tick::from_meters(0.0), Tick::from_meters(0.0)),
                        (Tick::from_meters(6.0), Tick::from_meters(0.0)),
                        (Tick::from_meters(6.0), Tick::from_meters(4.0)),
                    ],
                },
            ],
            walls: vec![Wall {
                role: WallRole::Ext,
                x1: Tick::from_meters(0.0),
                y1: Tick::from_meters(0.0),
                x2: Tick::from_meters(12.0),
                y2: Tick::from_meters(0.0),
                thickness: Tick::from_meters(0.20),
                openings: vec![
                    Opening {
                        kind: OpeningKind::Door,
                        dist: Tick::from_meters(5.5),
                        width: Tick::from_meters(1.0),
                        height: Tick::from_meters(2.1),
                        sill: Tick::from_meters(0.0),
                    },
                    Opening {
                        kind: OpeningKind::Win,
                        dist: Tick::from_meters(1.5),
                        width: Tick::from_meters(1.8),
                        height: Tick::from_meters(1.2),
                        sill: Tick::from_meters(1.0),
                    },
                ],
            }],
            columns: vec![
                Column {
                    x: Tick::from_meters(0.0),
                    y: Tick::from_meters(0.0),
                    width: Tick::from_meters(0.25),
                    depth: Tick::from_meters(0.25),
                },
                Column {
                    x: Tick::from_meters(12.0),
                    y: Tick::from_meters(0.0),
                    width: Tick::from_meters(0.25),
                    depth: Tick::from_meters(0.25),
                },
            ],
        };

        let text = format_ir(&floor);
        let parsed = parse_ir(&text).expect("roundtrip parse should succeed");
        assert_eq!(floor, parsed);
    }
}
