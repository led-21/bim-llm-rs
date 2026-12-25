//! `bim-tokenizer` — Custom ~1,098-token vocabulary and grammar-constrained decoding masks.
//!
//! Maps `BIM-IR v1` structural commands, tags, quantized `5 cm` ticks (`0.00..=50.00 m`),
//! and `<SPEC>` integer counts (`0..=64`) into single integer token IDs.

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

/// First token ID reserved for quantized spatial ticks `Q_0000 ..= Q_1000`.
pub const FIRST_TICK_TOKEN_ID: u32 = 32;

/// Last token ID (inclusive) for quantized spatial ticks.
pub const LAST_TICK_TOKEN_ID: u32 = FIRST_TICK_TOKEN_ID + (MAX_COORD_TICK as u32);

/// First token ID reserved for integer counts `N_00 ..= N_64`.
pub const FIRST_COUNT_TOKEN_ID: u32 = LAST_TICK_TOKEN_ID + 1;

/// Maximum integer count supported in `<SPEC>` (`0..=64`).
pub const MAX_SPEC_COUNT: u16 = 64;

/// Last token ID (inclusive) for `<SPEC>` integer counts.
pub const LAST_COUNT_TOKEN_ID: u32 = FIRST_COUNT_TOKEN_ID + (MAX_SPEC_COUNT as u32);

/// Total vocabulary size (`1,098` tokens).
pub const VOCAB_SIZE: usize = (LAST_COUNT_TOKEN_ID + 1) as usize;

/// Decoded semantic meaning of a token ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Token {
    Special(SpecialToken),
    Tick(Tick),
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

/// Encodes a [`SpecialToken`] into its token ID.
#[inline]
pub fn id_special(tok: SpecialToken) -> u32 {
    tok.id()
}

/// Encodes a [`Tick`] (`0..=1000`) into its single token ID.
#[inline]
pub fn id_tick(tick: Tick) -> u32 {
    FIRST_TICK_TOKEN_ID + tick.0.min(MAX_COORD_TICK) as u32
}

/// Encodes an integer `<SPEC>` count (`0..=64`) into its single token ID.
#[inline]
pub fn id_count(count: u16) -> u32 {
    FIRST_COUNT_TOKEN_ID + count.min(MAX_SPEC_COUNT) as u32
}

/// Decodes a token ID into its structured [`Token`] variant.
pub fn decode_token(id: u32) -> Option<Token> {
    if let Some(sp) = SpecialToken::from_id(id) {
        return Some(Token::Special(sp));
    }
    if (FIRST_TICK_TOKEN_ID..=LAST_TICK_TOKEN_ID).contains(&id) {
        return Some(Token::Tick(Tick((id - FIRST_TICK_TOKEN_ID) as u16)));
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
        Some(Token::Tick(t)) => format!("Q({t}m)"),
        Some(Token::Count(n)) => format!("N({n})"),
        None => format!("RESERVED({id})"),
    }
}
