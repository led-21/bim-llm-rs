//! `bim-tokenizer` — Disjoint spatial vocabulary (`3,100` tokens) and grammar-constrained masks.
//!
//! Token space layout (eliminates token aliasing between X, Y, and dimensions):
//! - `0..=25`       : [`SpecialToken`] structural & control tokens
//! - `32..=1032`    : `X(Tick)`    — X coordinates `0.00..=50.00 m` (5 cm grid)
//! - `1033..=2033`  : `Y(Tick)`    — Y coordinates `0.00..=50.00 m` (5 cm grid)
//! - `2034..=3034`  : `Dim(Tick)`  — thicknesses, heights, widths, offsets `0.00..=50.00 m`
//! - `3035..=3099`  : `Count(u16)` — integer `<SPEC>` counts `0..=64`

pub mod codec;
pub mod grammar;

use bim_ir::{Tick, MAX_COORD_TICK};
use thiserror::Error;

/// Special control and structural tokens in `BIM-IR v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SpecialToken {
    Pad = 0,
    Bos = 1,
    Eos = 2,
    SpecStart = 3,
    SpecEnd = 4,
    BimStart = 5,
    BimEnd = 6,
    Width = 7,
    Depth = 8,
    Height = 9,
    Rooms = 10,
    Doors = 11,
    Wins = 12,
    Cols = 13,
    Lvl = 14,
    SlabRect = 15,
    SlabPoly = 16,
    PolyEnd = 17,
    Wall = 18,
    Ext = 19,
    Int = 20,
    Str = 21,
    Opening = 22,
    Door = 23,
    Win = 24,
    Column = 25,
}

impl SpecialToken {
    /// Converts a raw token ID back to a [`SpecialToken`], if it falls in `0..=25`.
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::Pad,
            1 => Self::Bos,
            2 => Self::Eos,
            3 => Self::SpecStart,
            4 => Self::SpecEnd,
            5 => Self::BimStart,
            6 => Self::BimEnd,
            7 => Self::Width,
            8 => Self::Depth,
            9 => Self::Height,
            10 => Self::Rooms,
            11 => Self::Doors,
            12 => Self::Wins,
            13 => Self::Cols,
            14 => Self::Lvl,
            15 => Self::SlabRect,
            16 => Self::SlabPoly,
            17 => Self::PolyEnd,
            18 => Self::Wall,
            19 => Self::Ext,
            20 => Self::Int,
            21 => Self::Str,
            22 => Self::Opening,
            23 => Self::Door,
            24 => Self::Win,
            25 => Self::Column,
            _ => return None,
        })
    }

    pub fn id(self) -> u32 {
        self as u32
    }
}

const TICK_SPAN: u32 = (MAX_COORD_TICK as u32) + 1; // 1001

/// Token ID range for X coordinates (`0.00..=50.00 m`).
pub const FIRST_X_TOKEN_ID: u32 = 32;
pub const LAST_X_TOKEN_ID: u32 = FIRST_X_TOKEN_ID + TICK_SPAN - 1;

/// Token ID range for Y coordinates (`0.00..=50.00 m`).
pub const FIRST_Y_TOKEN_ID: u32 = LAST_X_TOKEN_ID + 1;
pub const LAST_Y_TOKEN_ID: u32 = FIRST_Y_TOKEN_ID + TICK_SPAN - 1;

/// Token ID range for non-positional dimensions (thickness, height, width, dist, sill).
pub const FIRST_DIM_TOKEN_ID: u32 = LAST_Y_TOKEN_ID + 1;
pub const LAST_DIM_TOKEN_ID: u32 = FIRST_DIM_TOKEN_ID + TICK_SPAN - 1;

/// Maximum integer count supported in `<SPEC>` (`0..=64`).
pub const MAX_SPEC_COUNT: u16 = 64;

/// Token ID range for integer `<SPEC>` counts (`0..=64`).
pub const FIRST_COUNT_TOKEN_ID: u32 = LAST_DIM_TOKEN_ID + 1;
pub const LAST_COUNT_TOKEN_ID: u32 = FIRST_COUNT_TOKEN_ID + (MAX_SPEC_COUNT as u32);

/// Total disjoint vocabulary size (`3,100` tokens).
pub const VOCAB_SIZE: usize = (LAST_COUNT_TOKEN_ID + 1) as usize;

/// Decoded semantic meaning of a token ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Token {
    Special(SpecialToken),
    X(Tick),
    Y(Tick),
    Dim(Tick),
    Count(u16),
}

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("unexpected end of token stream while expecting {0}")]
    UnexpectedEof(&'static str),
    #[error("unexpected token id {id} ({name}) at position {pos}; expected {expected}")]
    UnexpectedToken {
        pos: usize,
        id: u32,
        name: String,
        expected: &'static str,
    },
    #[error("opening token at position {pos} has no preceding wall")]
    OrphanOpening { pos: usize },
}

#[inline]
pub fn id_special(tok: SpecialToken) -> u32 {
    tok.id()
}

#[inline]
pub fn id_x(tick: Tick) -> u32 {
    FIRST_X_TOKEN_ID + tick.0.min(MAX_COORD_TICK) as u32
}

#[inline]
pub fn id_y(tick: Tick) -> u32 {
    FIRST_Y_TOKEN_ID + tick.0.min(MAX_COORD_TICK) as u32
}

#[inline]
pub fn id_dim(tick: Tick) -> u32 {
    FIRST_DIM_TOKEN_ID + tick.0.min(MAX_COORD_TICK) as u32
}

#[inline]
pub fn id_count(count: u16) -> u32 {
    FIRST_COUNT_TOKEN_ID + count.min(MAX_SPEC_COUNT) as u32
}

/// Decodes a token ID into its typed [`Token`] variant.
pub fn decode_token(id: u32) -> Option<Token> {
    if let Some(sp) = SpecialToken::from_id(id) {
        return Some(Token::Special(sp));
    }
    if (FIRST_X_TOKEN_ID..=LAST_X_TOKEN_ID).contains(&id) {
        return Some(Token::X(Tick((id - FIRST_X_TOKEN_ID) as u16)));
    }
    if (FIRST_Y_TOKEN_ID..=LAST_Y_TOKEN_ID).contains(&id) {
        return Some(Token::Y(Tick((id - FIRST_Y_TOKEN_ID) as u16)));
    }
    if (FIRST_DIM_TOKEN_ID..=LAST_DIM_TOKEN_ID).contains(&id) {
        return Some(Token::Dim(Tick((id - FIRST_DIM_TOKEN_ID) as u16)));
    }
    if (FIRST_COUNT_TOKEN_ID..=LAST_COUNT_TOKEN_ID).contains(&id) {
        return Some(Token::Count((id - FIRST_COUNT_TOKEN_ID) as u16));
    }
    None
}

/// Human-readable debug label for any token ID.
pub fn token_name(id: u32) -> String {
    match decode_token(id) {
        Some(Token::Special(s)) => format!("{s:?}"),
        Some(Token::X(t)) => format!("X({t}m)"),
        Some(Token::Y(t)) => format!("Y({t}m)"),
        Some(Token::Dim(t)) => format!("DIM({t}m)"),
        Some(Token::Count(n)) => format!("N({n})"),
        None => format!("RESERVED({id})"),
    }
}
