//! Finite-state grammar mask for 100%-valid constrained autoregressive decoding.
//!
//! Enforces at every decoding step:
//! - Exact command syntax and fixed-arity argument slots
//! - Coordinate bounds (`0 <= x <= spec.width`, `0 <= y <= spec.depth`)
//! - Non-degenerate walls (`(x1, y1) != (x2, y2)`) and positive-area rectangular slabs
//! - Opening fit strictly within the preceding wall's length and the level's height
//! - Minimum of 1 wall before `</BIM>` is permitted

use bim_ir::{FloorSpec, Tick, MAX_COORD_TICK};
use thiserror::Error;

use crate::{
    decode_token, id_special, id_tick, token_name, SpecialToken, Token, VOCAB_SIZE,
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
    ColumnY,
    ColumnWidth,
    ColumnDepth,
    ExpectEos,
    Done,
}

/// Stateful grammar-constrained decoder mask for `BIM-IR v1`.
#[derive(Debug, Clone)]
pub struct GrammarMask {
    state: DecodeState,
    max_x: u16,
    max_y: u16,
    level_height: u16,
    walls_emitted: usize,
    last_wall_len_ticks: Option<u16>,
    /// Minimum allowed `dist` (in 5 cm ticks) for the next opening on the current wall,
    /// guaranteeing non-overlapping openings (prevents DotNetBIM `GEO004` errors).
    min_next_opening_dist: u16,
}

impl GrammarMask {
    /// Creates a new mask positioned right after `<BIM>` for a given [`FloorSpec`].
    pub fn new(spec: &FloorSpec) -> Self {
        Self {
            state: DecodeState::ExpectLvl,
            max_x: spec.width.0.clamp(1, MAX_COORD_TICK),
            max_y: spec.depth.0.clamp(1, MAX_COORD_TICK),
            level_height: spec.height.0.clamp(40, 120),
            walls_emitted: 0,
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
        let allow_ticks = |m: &mut [bool; VOCAB_SIZE], lo: u16, hi: u16| {
            let hi = hi.min(MAX_COORD_TICK);
            if lo <= hi {
                for t in lo..=hi {
                    m[id_tick(Tick(t)) as usize] = true;
                }
            }
        };

        match self.state {
            DecodeState::ExpectLvl => allow_sp(&mut mask, SpecialToken::Lvl),
            DecodeState::ExpectLvlHeight => allow_ticks(&mut mask, 40, 120), // 2.00m..=6.00m
            DecodeState::ExpectCommand => {
                allow_sp(&mut mask, SpecialToken::SlabRect);
                allow_sp(&mut mask, SpecialToken::SlabPoly);
                allow_sp(&mut mask, SpecialToken::Wall);
                allow_sp(&mut mask, SpecialToken::Column);
                if self
                    .last_wall_len_ticks
                    .is_some_and(|len| len >= self.min_next_opening_dist.saturating_add(2))
                {
                    allow_sp(&mut mask, SpecialToken::Opening);
                }
                if self.walls_emitted >= 1 {
                    allow_sp(&mut mask, SpecialToken::BimEnd);
                }
            }
            DecodeState::SlabRectX1 => allow_ticks(&mut mask, 0, self.max_x.saturating_sub(1)),
            DecodeState::SlabRectY1 { .. } => {
                allow_ticks(&mut mask, 0, self.max_y.saturating_sub(1));
            }
            DecodeState::SlabRectX2 { x1, .. } => allow_ticks(&mut mask, x1 + 1, self.max_x),
            DecodeState::SlabRectY2 { y1, .. } => allow_ticks(&mut mask, y1 + 1, self.max_y),
            DecodeState::SlabRectThickness | DecodeState::SlabPolyThickness => {
                allow_ticks(&mut mask, 1, 20); // 0.05m..=1.00m
            }
            DecodeState::SlabPolyX { count } => {
                if count < 16 {
                    allow_ticks(&mut mask, 0, self.max_x);
                }
                if count >= 3 {
                    allow_sp(&mut mask, SpecialToken::PolyEnd);
                }
            }
            DecodeState::SlabPolyY { .. } => allow_ticks(&mut mask, 0, self.max_y),
            DecodeState::WallRole => {
                allow_sp(&mut mask, SpecialToken::Ext);
                allow_sp(&mut mask, SpecialToken::Int);
                allow_sp(&mut mask, SpecialToken::Str);
            }
            DecodeState::WallX1 => allow_ticks(&mut mask, 0, self.max_x),
            DecodeState::WallY1 { .. } => allow_ticks(&mut mask, 0, self.max_y),
            DecodeState::WallX2 { .. } => allow_ticks(&mut mask, 0, self.max_x),
            DecodeState::WallY2 { x1, y1, x2 } => {
                allow_ticks(&mut mask, 0, self.max_y);
                // Forbid degenerate zero-length wall (x2 == x1 && y2 == y1)
                if x2 == x1 {
                    mask[id_tick(Tick(y1)) as usize] = false;
                }
            }
            DecodeState::WallThickness => allow_ticks(&mut mask, 1, 30), // 0.05m..=1.50m
            DecodeState::OpeningKind => {
                allow_sp(&mut mask, SpecialToken::Door);
                allow_sp(&mut mask, SpecialToken::Win);
            }
            DecodeState::OpeningDist => {
                let len = self.last_wall_len_ticks.unwrap_or(2);
                allow_ticks(&mut mask, self.min_next_opening_dist, len.saturating_sub(1));
            }
            DecodeState::OpeningWidth { dist } => {
                let len = self.last_wall_len_ticks.unwrap_or(2);
                let max_w = len.saturating_sub(dist).max(1);
                allow_ticks(&mut mask, 1, max_w);
            }
            DecodeState::OpeningHeight => allow_ticks(&mut mask, 1, self.level_height),
            DecodeState::OpeningSill { height } => {
                let max_sill = self.level_height.saturating_sub(height);
                allow_ticks(&mut mask, 0, max_sill);
            }
            DecodeState::ColumnX => allow_ticks(&mut mask, 0, self.max_x),
            DecodeState::ColumnY => allow_ticks(&mut mask, 0, self.max_y),
            DecodeState::ColumnWidth | DecodeState::ColumnDepth => {
                allow_ticks(&mut mask, 1, 60); // 0.05m..=3.00m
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
            (DecodeState::ExpectLvlHeight, Token::Tick(h)) => {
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
                DecodeState::WallRole
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::Opening)) => {
                DecodeState::OpeningKind
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::Column)) => {
                DecodeState::ColumnX
            }
            (DecodeState::ExpectCommand, Token::Special(SpecialToken::BimEnd)) => {
                DecodeState::ExpectEos
            }

            // SlabRect
            (DecodeState::SlabRectX1, Token::Tick(x1)) => DecodeState::SlabRectY1 { x1: x1.0 },
            (DecodeState::SlabRectY1 { x1 }, Token::Tick(y1)) => {
                DecodeState::SlabRectX2 { x1, y1: y1.0 }
            }
            (DecodeState::SlabRectX2 { x1, y1 }, Token::Tick(x2)) => {
                DecodeState::SlabRectY2 { x1, y1, x2: x2.0 }
            }
            (DecodeState::SlabRectY2 { .. }, Token::Tick(_)) => DecodeState::SlabRectThickness,
            (DecodeState::SlabRectThickness, Token::Tick(_)) => DecodeState::ExpectCommand,

            // SlabPoly
            (DecodeState::SlabPolyThickness, Token::Tick(_)) => {
                DecodeState::SlabPolyX { count: 0 }
            }
            (DecodeState::SlabPolyX { .. }, Token::Special(SpecialToken::PolyEnd)) => {
                DecodeState::ExpectCommand
            }
            (DecodeState::SlabPolyX { count }, Token::Tick(_)) => {
                DecodeState::SlabPolyY { count }
            }
            (DecodeState::SlabPolyY { count }, Token::Tick(_)) => {
                DecodeState::SlabPolyX { count: count + 1 }
            }

            // Wall
            (DecodeState::WallRole, Token::Special(_)) => DecodeState::WallX1,
            (DecodeState::WallX1, Token::Tick(x1)) => DecodeState::WallY1 { x1: x1.0 },
            (DecodeState::WallY1 { x1 }, Token::Tick(y1)) => {
                DecodeState::WallX2 { x1, y1: y1.0 }
            }
            (DecodeState::WallX2 { x1, y1 }, Token::Tick(x2)) => {
                DecodeState::WallY2 { x1, y1, x2: x2.0 }
            }
            (DecodeState::WallY2 { x1, y1, x2 }, Token::Tick(y2)) => {
                let dx = (x2 as f64) - (x1 as f64);
                let dy = (y2.0 as f64) - (y1 as f64);
                let len_ticks = dx.hypot(dy).floor() as u16;
                self.walls_emitted += 1;
                self.last_wall_len_ticks = Some(len_ticks);
                self.min_next_opening_dist = 0;
                DecodeState::WallThickness
            }
            (DecodeState::WallThickness, Token::Tick(_)) => DecodeState::ExpectCommand,

            // Opening
            (DecodeState::OpeningKind, Token::Special(_)) => DecodeState::OpeningDist,
            (DecodeState::OpeningDist, Token::Tick(dist)) => {
                DecodeState::OpeningWidth { dist: dist.0 }
            }
            (DecodeState::OpeningWidth { dist }, Token::Tick(width)) => {
                // Enforce >= 5 cm clearance before any subsequent opening on the same wall
                self.min_next_opening_dist = dist.saturating_add(width.0).saturating_add(1);
                DecodeState::OpeningHeight
            }
            (DecodeState::OpeningHeight, Token::Tick(height)) => DecodeState::OpeningSill {
                height: height.0,
            },
            (DecodeState::OpeningSill { .. }, Token::Tick(_)) => DecodeState::ExpectCommand,

            // Column
            (DecodeState::ColumnX, Token::Tick(_)) => DecodeState::ColumnY,
            (DecodeState::ColumnY, Token::Tick(_)) => DecodeState::ColumnWidth,
            (DecodeState::ColumnWidth, Token::Tick(_)) => DecodeState::ColumnDepth,
            (DecodeState::ColumnDepth, Token::Tick(_)) => DecodeState::ExpectCommand,

            // End
            (DecodeState::ExpectEos, Token::Special(SpecialToken::Eos)) => DecodeState::Done,

            _ => unreachable!("allowed_mask prevented invalid state transition"),
        };

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_floor, encode_floor, encode_spec_prompt};
    use bim_ir::synth::generate_synthetic_floor;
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
    fn random_constrained_sampling_always_decodes_cleanly() {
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

        for sample_i in 0..100 {
            let mut tokens = encode_spec_prompt(&spec);
            let mut mask = GrammarMask::new(&spec);
            let mut steps = 0usize;

            while !mask.is_done() && steps < 300 {
                let mut logits = [0.0f32; VOCAB_SIZE];
                // Add small random noise, then mask disallowed tokens to -inf
                for l in &mut logits {
                    *l = rng.gen_range(-1.0..1.0);
                }
                // Slightly bias BimEnd after 120 steps so random walk terminates cleanly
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
            let decoded = decode_floor(&tokens)
                .unwrap_or_else(|e| panic!("random constrained sample #{sample_i} failed decode: {e}"));
            assert!(!decoded.walls.is_empty());
            for w in &decoded.walls {
                assert!(w.length_meters() >= 0.05, "degenerate wall slipped through mask");
                for o in &w.openings {
                    assert!(o.dist.to_meters() + o.width.to_meters() <= w.length_meters() + 0.05);
                    assert!(o.sill.0 + o.height.0 <= decoded.level_height.0);
                }
            }
        }
    }
}
