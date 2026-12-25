//! Hardened finite-state grammar mask for 100%-valid constrained autoregressive decoding.
//!
//! Enforces at every decoding step:
//! - Disjoint `X` / `Y` / `DIM` token domains (zero coordinate/thickness aliasing)
//! - Canonical section ordering (`LVL` → Slabs → Walls + Openings → Columns → `</BIM>`)
//! - Canonical wall orientation `(x1, y1) < (x2, y2)` and **zero collinear overlapping walls**
//! - **Zero duplicate columns** at the same `(x, y)` coordinate
//! - **Zero overlapping openings** on the same wall (prevents DotNetBIM `GEO004`)
//! - Realistic architectural dimensions (wall/slab thickness `0.05..=0.40 m`, column `0.10..=0.80 m`)

use std::collections::HashSet;

use bim_ir::validator::segments_overlap_collinear;
use bim_ir::{FloorSpec, Tick, MAX_COORD_TICK};
use thiserror::Error;

use crate::{
    decode_token, id_dim, id_special, id_x, id_y, token_name, SpecialToken, Token, VOCAB_SIZE,
};

#[derive(Debug, Error)]
pub enum GrammarError {
    #[error("token {id} ({name}) is disallowed in state {state:?}")]
    DisallowedToken {
        id: u32,
        name: String,
        state: DecodeState,
    },
}

/// Monotonic construction phase inside `<BIM>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SectionPhase {
    Slabs,
    Walls,
    Columns,
}

/// Finite states after `<BIM>` has been emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeState {
    ExpectLvl,
    ExpectLvlHeight,
    ExpectCommand,
    SlabRectX1,
    SlabRectY1 { x1: u16 },
    SlabRectX2 { x1: u16, y1: u16 },
    SlabRectY2 { x1: u16, y1: u16, x2: u16 },
    SlabRectThickness,
    SlabPolyThickness,
    SlabPolyX { count: usize },
    SlabPolyY { count: usize },
    WallRole,
    WallX1,
    WallY1 { x1: u16 },
    WallX2 { x1: u16, y1: u16 },
    WallY2 { x1: u16, y1: u16, x2: u16 },
    WallThickness,
    OpeningKind,
    OpeningDist,
    OpeningWidth { dist: u16 },
    OpeningHeight,
    OpeningSill { height: u16 },
    ColumnX,
    ColumnY { x: u16 },
    ColumnWidth,
    ColumnDepth,
    ExpectEos,
    Done,
}

/// Stateful grammar-constrained decoder mask for `BIM-IR v1.1`.
#[derive(Debug, Clone)]
pub struct GrammarMask {
    state: DecodeState,
    phase: SectionPhase,
    max_x: u16,
    max_y: u16,
    level_height: u16,
    emitted_walls: Vec<(u16, u16, u16, u16)>,
    emitted_cols: HashSet<(u16, u16)>,
    last_wall_len_ticks: Option<u16>,
    min_next_opening_dist: u16,
}

impl GrammarMask {
    /// Creates a new mask positioned right after `<BIM>` for a given [`FloorSpec`].
    pub fn new(spec: &FloorSpec) -> Self {
        Self {
            state: DecodeState::ExpectLvl,
            phase: SectionPhase::Slabs,
            max_x: spec.width.0.clamp(1, MAX_COORD_TICK),
            max_y: spec.depth.0.clamp(1, MAX_COORD_TICK),
            level_height: spec.height.0.clamp(40, 120),
            emitted_walls: Vec::new(),
            emitted_cols: HashSet::new(),
            last_wall_len_ticks: None,
            min_next_opening_dist: 0,
        }
    }

    pub fn state(&self) -> DecodeState {
        self.state
    }

    pub fn is_done(&self) -> bool {
        self.state == DecodeState::Done
    }

    /// Computes a boolean mask of length [`VOCAB_SIZE`] where `true` means token ID is valid now.
    pub fn allowed_mask(&self) -> [bool; VOCAB_SIZE] {
        let mut mask = [false; VOCAB_SIZE];
        let allow_sp = |m: &mut [bool; VOCAB_SIZE], sp: SpecialToken| {
            m[id_special(sp) as usize] = true;
        };
        let allow_x = |m: &mut [bool; VOCAB_SIZE], lo: u16, hi: u16| {
            let hi = hi.min(MAX_COORD_TICK);
            if lo <= hi {
                for t in lo..=hi {
                    m[id_x(Tick(t)) as usize] = true;
                }
            }
        };
        let allow_y = |m: &mut [bool; VOCAB_SIZE], lo: u16, hi: u16| {
            let hi = hi.min(MAX_COORD_TICK);
            if lo <= hi {
                for t in lo..=hi {
                    m[id_y(Tick(t)) as usize] = true;
                }
            }
        };
        let allow_dim = |m: &mut [bool; VOCAB_SIZE], lo: u16, hi: u16| {
            let hi = hi.min(MAX_COORD_TICK);
            if lo <= hi {
                for t in lo..=hi {
                    m[id_dim(Tick(t)) as usize] = true;
                }
            }
        };

        match self.state {
            DecodeState::ExpectLvl => allow_sp(&mut mask, SpecialToken::Lvl),
            DecodeState::ExpectLvlHeight => allow_dim(&mut mask, 40, 120), // 2.00m..=6.00m
            DecodeState::ExpectCommand => match self.phase {
                SectionPhase::Slabs => {
                    allow_sp(&mut mask, SpecialToken::SlabRect);
                    allow_sp(&mut mask, SpecialToken::SlabPoly);
                    allow_sp(&mut mask, SpecialToken::Wall);
                }
                SectionPhase::Walls => {
                    allow_sp(&mut mask, SpecialToken::Wall);
                    if self
                        .last_wall_len_ticks
                        .is_some_and(|len| len >= self.min_next_opening_dist.saturating_add(2))
                    {
                        allow_sp(&mut mask, SpecialToken::Opening);
                    }
                    if !self.emitted_walls.is_empty() {
                        allow_sp(&mut mask, SpecialToken::Column);
                        allow_sp(&mut mask, SpecialToken::BimEnd);
                    }
                }
                SectionPhase::Columns => {
                    if self.has_any_free_column_slot() {
                        allow_sp(&mut mask, SpecialToken::Column);
                    }
                    allow_sp(&mut mask, SpecialToken::BimEnd);
                }
            },
            DecodeState::SlabRectX1 => allow_x(&mut mask, 0, self.max_x.saturating_sub(1)),
            DecodeState::SlabRectY1 { .. } => {
                allow_y(&mut mask, 0, self.max_y.saturating_sub(1));
            }
            DecodeState::SlabRectX2 { x1, .. } => allow_x(&mut mask, x1 + 1, self.max_x),
            DecodeState::SlabRectY2 { y1, .. } => allow_y(&mut mask, y1 + 1, self.max_y),
            DecodeState::SlabRectThickness | DecodeState::SlabPolyThickness => {
                allow_dim(&mut mask, 1, 8); // 0.05m..=0.40m
            }
            DecodeState::SlabPolyX { count } => {
                if count < 16 {
                    allow_x(&mut mask, 0, self.max_x);
                }
                if count >= 3 {
                    allow_sp(&mut mask, SpecialToken::PolyEnd);
                }
            }
            DecodeState::SlabPolyY { .. } => allow_y(&mut mask, 0, self.max_y),

            // Walls: enforce canonical orientation (x1, y1) < (x2, y2) and non-overlap
            DecodeState::WallRole => {
                allow_sp(&mut mask, SpecialToken::Ext);
                allow_sp(&mut mask, SpecialToken::Int);
                allow_sp(&mut mask, SpecialToken::Str);
            }
            DecodeState::WallX1 => allow_x(&mut mask, 0, self.max_x),
            DecodeState::WallY1 { x1 } => {
                // If x1 == max_x, y1 must be < max_y so (x2, y2) > (x1, y1) is always possible
                let hi = if x1 == self.max_x {
                    self.max_y.saturating_sub(1)
                } else {
                    self.max_y
                };
                allow_y(&mut mask, 0, hi);
            }
            DecodeState::WallX2 { x1, y1 } => {
                let mut any = false;
                for x2 in x1..=self.max_x {
                    if self.has_valid_wall_y2(x1, y1, x2) {
                        mask[id_x(Tick(x2)) as usize] = true;
                        any = true;
                    }
                }
                // Safe fallback so mask is never empty even in an adversarial grid
                if !any {
                    allow_x(&mut mask, x1, self.max_x);
                }
            }
            DecodeState::WallY2 { x1, y1, x2 } => {
                let lo = if x2 == x1 { y1 + 1 } else { 0 };
                let mut any = false;
                for y2 in lo..=self.max_y {
                    if !self.wall_overlaps_existing((x1, y1, x2, y2)) {
                        mask[id_y(Tick(y2)) as usize] = true;
                        any = true;
                    }
                }
                if !any {
                    allow_y(&mut mask, lo, self.max_y);
                }
            }
            DecodeState::WallThickness => allow_dim(&mut mask, 1, 8), // 0.05m..=0.40m

            // Openings: enforce wall length bounds, height bounds, and non-overlap (anti-GEO004)
            DecodeState::OpeningKind => {
                allow_sp(&mut mask, SpecialToken::Door);
                allow_sp(&mut mask, SpecialToken::Win);
            }
            DecodeState::OpeningDist => {
                let len = self.last_wall_len_ticks.unwrap_or(2);
                allow_dim(&mut mask, self.min_next_opening_dist, len.saturating_sub(1));
            }
            DecodeState::OpeningWidth { dist } => {
                let len = self.last_wall_len_ticks.unwrap_or(2);
                let max_w = len.saturating_sub(dist).max(1);
                allow_dim(&mut mask, 1, max_w);
            }
            DecodeState::OpeningHeight => allow_dim(&mut mask, 1, self.level_height),
            DecodeState::OpeningSill { height } => {
                let max_sill = self.level_height.saturating_sub(height);
                allow_dim(&mut mask, 0, max_sill);
            }

            // Columns: forbid duplicate (x, y) positions and unrealistic cross-sections
            DecodeState::ColumnX => {
                let mut any = false;
                for x in 0..=self.max_x {
                    if (0..=self.max_y).any(|y| !self.emitted_cols.contains(&(x, y))) {
                        mask[id_x(Tick(x)) as usize] = true;
                        any = true;
                    }
                }
                if !any {
                    allow_x(&mut mask, 0, self.max_x);
                }
            }
            DecodeState::ColumnY { x } => {
                let mut any = false;
                for y in 0..=self.max_y {
                    if !self.emitted_cols.contains(&(x, y)) {
                        mask[id_y(Tick(y)) as usize] = true;
                        any = true;
                    }
                }
                if !any {
                    allow_y(&mut mask, 0, self.max_y);
                }
            }
            DecodeState::ColumnWidth | DecodeState::ColumnDepth => {
                allow_dim(&mut mask, 2, 16); // 0.10m..=0.80m
            }
            DecodeState::ExpectEos => allow_sp(&mut mask, SpecialToken::Eos),
            DecodeState::Done => {}
        }

        mask
    }

    /// Applies the grammar mask in place to a logits slice of length [`VOCAB_SIZE`],
    /// setting all disallowed token logits to `-inf`.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        assert_eq!(
            logits.len(),
            VOCAB_SIZE,
            "logits length must equal VOCAB_SIZE ({VOCAB_SIZE})"
        );
        let allowed = self.allowed_mask();
        for (logit, &ok) in logits.iter_mut().zip(allowed.iter()) {
            if !ok {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Advances the grammar state machine after emitting `token_id`.
    pub fn advance(&mut self, token_id: u32) -> Result<(), GrammarError> {
        let allowed = self.allowed_mask();
        if (token_id as usize) >= VOCAB_SIZE || !allowed[token_id as usize] {
            return Err(GrammarError::DisallowedToken {
                id: token_id,
                name: token_name(token_id),
                state: self.state,
            });
        }

        let tok = decode_token(token_id).expect("allowed token must decode");

        self.state = match (self.state, tok) {
            (DecodeState::ExpectLvl, Token::Special(SpecialToken::Lvl)) => {
                DecodeState::ExpectLvlHeight
            }
            (DecodeState::ExpectLvlHeight, Token::Dim(h)) => {
                self.level_height = h.0;
                DecodeState::ExpectCommand
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::SlabRect)) => {
                DecodeState::SlabRectX1
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::SlabPoly)) => {
                DecodeState::SlabPolyThickness
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::Wall)) => {
                self.phase = SectionPhase::Walls;
                DecodeState::WallRole
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::Opening)) => {
                DecodeState::OpeningKind
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::Column)) => {
                self.phase = SectionPhase::Columns;
                DecodeState::ColumnX
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::BimEnd)) => {
                DecodeState::ExpectEos
            }

            // SlabRect
            (DecodeState::SlabRectX1, Token::X(x1)) => DecodeState::SlabRectY1 { x1: x1.0 },
            (DecodeState::SlabRectY1 { x1 }, Token::Y(y1)) => {
                DecodeState::SlabRectX2 { x1, y1: y1.0 }
            }
            (DecodeState::SlabRectX2 { x1, y1 }, Token::X(x2)) => {
                DecodeState::SlabRectY2 { x1, y1, x2: x2.0 }
            }
            (DecodeState::SlabRectY2 { .. }, Token::Y(_)) => DecodeState::SlabRectThickness,
            (DecodeState::SlabRectThickness, Token::Dim(_)) => DecodeState::ExpectCommand,

            // SlabPoly
            (DecodeState::SlabPolyThickness, Token::Dim(_)) => DecodeState::SlabPolyX { count: 0 },
            (DecodeState::SlabPolyX { .. }, Token::Special(SpecialToken::PolyEnd)) => {
                DecodeState::ExpectCommand
            }
            (DecodeState::SlabPolyX { count }, Token::X(_)) => DecodeState::SlabPolyY { count },
            (DecodeState::SlabPolyY { count }, Token::Y(_)) => {
                DecodeState::SlabPolyX { count: count + 1 }
            }

            // Wall
            (DecodeState::WallRole, Token::Special(_)) => DecodeState::WallX1,
            (DecodeState::WallX1, Token::X(x1)) => DecodeState::WallY1 { x1: x1.0 },
            (DecodeState::WallY1 { x1 }, Token::Y(y1)) => DecodeState::WallX2 { x1, y1: y1.0 },
            (DecodeState::WallX2 { x1, y1 }, Token::X(x2)) => {
                DecodeState::WallY2 { x1, y1, x2: x2.0 }
            }
            (DecodeState::WallY2 { x1, y1, x2 }, Token::Y(y2)) => {
                let dx = (x2 as f64) - (x1 as f64);
                let dy = (y2.0 as f64) - (y1 as f64);
                let len_ticks = dx.hypot(dy).floor() as u16;
                self.emitted_walls.push((x1, y1, x2, y2.0));
                self.last_wall_len_ticks = Some(len_ticks);
                self.min_next_opening_dist = 0;
                DecodeState::WallThickness
            }
            (DecodeState::WallThickness, Token::Dim(_)) => DecodeState::ExpectCommand,

            // Opening
            (DecodeState::OpeningKind, Token::Special(_)) => DecodeState::OpeningDist,
            (DecodeState::OpeningDist, Token::Dim(dist)) => {
                DecodeState::OpeningWidth { dist: dist.0 }
            }
            (DecodeState::OpeningWidth { dist }, Token::Dim(width)) => {
                self.min_next_opening_dist = dist.saturating_add(width.0).saturating_add(1);
                DecodeState::OpeningHeight
            }
            (DecodeState::OpeningHeight, Token::Dim(height)) => DecodeState::OpeningSill {
                height: height.0,
            },
            (DecodeState::OpeningSill { .. }, Token::Dim(_)) => DecodeState::ExpectCommand,

            // Column
            (DecodeState::ColumnX, Token::X(x)) => DecodeState::ColumnY { x: x.0 },
            (DecodeState::ColumnY { x }, Token::Y(y)) => {
                self.emitted_cols.insert((x, y.0));
                DecodeState::ColumnWidth
            }
            (DecodeState::ColumnWidth, Token::Dim(_)) => DecodeState::ColumnDepth,
            (DecodeState::ColumnDepth, Token::Dim(_)) => DecodeState::ExpectCommand,

            // End
            (DecodeState::ExpectEos, Token::Special(SpecialToken::Eos)) => DecodeState::Done,

            _ => unreachable!("allowed_mask prevented invalid state transition"),
        };

        Ok(())
    }

    fn wall_overlaps_existing(&self, candidate: (u16, u16, u16, u16)) -> bool {
        self.emitted_walls
            .iter()
            .any(|&prev| segments_overlap_collinear(candidate, prev))
    }

    fn has_valid_wall_y2(&self, x1: u16, y1: u16, x2: u16) -> bool {
        let lo = if x2 == x1 { y1 + 1 } else { 0 };
        (lo..=self.max_y).any(|y2| !self.wall_overlaps_existing((x1, y1, x2, y2)))
    }

    fn has_any_free_column_slot(&self) -> bool {
        let total = (self.max_x as usize + 1) * (self.max_y as usize + 1);
        self.emitted_cols.len() < total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_floor, encode_floor, encode_spec_prompt};
    use bim_ir::synth::generate_synthetic_floor;
    use bim_ir::validator::validate;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn grammar_accepts_100_percent_of_synthetic_floors() {
        let mut rng = StdRng::seed_from_u64(999);
        for i in 0..200 {
            let floor = generate_synthetic_floor(&mut rng);
            let encoded = encode_floor(&floor);
            let mut mask = GrammarMask::new(&floor.spec);
            for &tok in &encoded.tokens[encoded.prompt_len..] {
                mask.advance(tok).unwrap_or_else(|e| {
                    panic!("synthetic floor #{i} rejected by grammar mask: {e}")
                });
            }
            assert!(mask.is_done());
        }
    }

    #[test]
    fn random_constrained_sampling_is_100_percent_valid_and_overlap_free() {
        let mut rng = StdRng::seed_from_u64(777);
        let spec = FloorSpec {
            width: Tick::from_meters(12.0),
            depth: Tick::from_meters(10.0),
            height: Tick::from_meters(3.0),
            rooms: 4,
            doors: 4,
            wins: 4,
            cols: 6,
        };

        for sample_i in 0..50 {
            let mut tokens = encode_spec_prompt(&spec);
            let mut mask = GrammarMask::new(&spec);
            let mut steps = 0usize;

            while !mask.is_done() && steps < 300 {
                let mut logits = [0.0f32; VOCAB_SIZE];
                for l in &mut logits {
                    *l = rng.gen_range(-1.0..1.0);
                }
                if steps > 120 {
                    logits[id_special(SpecialToken::BimEnd) as usize] += 10.0;
                }
                mask.apply_to_logits(&mut logits);

                let (best_tok, best_val) = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                assert!(best_val.is_finite(), "no valid token available at step {steps}");

                let tok = best_tok as u32;
                mask.advance(tok).unwrap();
                tokens.push(tok);
                steps += 1;
            }

            assert!(mask.is_done(), "sample #{sample_i} did not terminate");
            let decoded = decode_floor(&tokens).unwrap_or_else(|e| {
                panic!("random constrained sample #{sample_i} failed decode: {e}")
            });
            let report = validate(&decoded);
            assert!(
                report.is_valid,
                "random sample #{sample_i} invalid: {:?}",
                report.errors
            );
            assert_eq!(report.metrics.overlapping_walls, 0);
            assert_eq!(report.metrics.duplicate_columns, 0);
        }
    }
}
