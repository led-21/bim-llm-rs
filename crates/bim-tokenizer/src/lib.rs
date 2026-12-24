//! `bim-tokenizer` — Custom ~1,050-token vocabulary and grammar-constrained decoding masks.
//!
//! Maps `BIM-IR v1` structural commands, tags, and quantized `5 cm` ticks (`0.00..=50.00 m`)
//! into single integer token IDs.

use bim_ir::MAX_COORD_TICK;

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

/// First token ID reserved for quantized spatial ticks `Q_0000 ..= Q_1000`.
pub const FIRST_TICK_TOKEN_ID: u32 = 32;

/// First token ID reserved for integer counts `N_00 ..= N_64`.
pub const FIRST_COUNT_TOKEN_ID: u32 = FIRST_TICK_TOKEN_ID + (MAX_COORD_TICK as u32) + 1;

/// Maximum integer count supported in `<SPEC>` (`0..=64`).
pub const MAX_SPEC_COUNT: u16 = 64;

/// Total vocabulary size (~1,098 tokens).
pub const VOCAB_SIZE: usize = (FIRST_COUNT_TOKEN_ID + MAX_SPEC_COUNT as u32 + 1) as usize;
