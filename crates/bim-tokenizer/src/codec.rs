//! Lossless binary token encoder and decoder for `FloorIr ↔ Vec<u32>`.

use bim_ir::{Column, FloorIr, FloorSpec, Opening, OpeningKind, Slab, Tick, Wall, WallRole};

use crate::{
    decode_token, id_count, id_special, id_tick, token_name, SpecialToken, Token, TokenizerError,
};

/// Encoded token sequence together with the index where `<BIM>` generation begins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedFloor {
    /// Complete sequence: `[BOS, <SPEC>, ..., </SPEC>, <BIM>, LVL, ..., </BIM>, EOS]`.
    pub tokens: Vec<u32>,
    /// Number of conditioning prompt tokens (`tokens[..prompt_len]` ends with `<BIM>`).
    /// Training loss is masked on `..prompt_len` and computed on `prompt_len..`.
    pub prompt_len: usize,
}

/// Encodes only the conditioning prompt (`[BOS, <SPEC>, ..., </SPEC>, <BIM>]`).
///
/// Used as the initial prefix during autoregressive inference.
pub fn encode_spec_prompt(spec: &FloorSpec) -> Vec<u32> {
    vec![
        id_special(SpecialToken::Bos),
        id_special(SpecialToken::SpecStart),
        id_special(SpecialToken::Width),
        id_tick(spec.width),
        id_special(SpecialToken::Depth),
        id_tick(spec.depth),
        id_special(SpecialToken::Height),
        id_tick(spec.height),
        id_special(SpecialToken::Rooms),
        id_count(spec.rooms),
        id_special(SpecialToken::Doors),
        id_count(spec.doors),
        id_special(SpecialToken::Wins),
        id_count(spec.wins),
        id_special(SpecialToken::Cols),
        id_count(spec.cols),
        id_special(SpecialToken::SpecEnd),
        id_special(SpecialToken::BimStart),
    ]
}

/// Encodes a complete [`FloorIr`] into token IDs plus its `prompt_len` boundary.
pub fn encode_floor(floor: &FloorIr) -> EncodedFloor {
    let mut tokens = encode_spec_prompt(&floor.spec);
    let prompt_len = tokens.len();

    tokens.push(id_special(SpecialToken::Lvl));
    tokens.push(id_tick(floor.level_height));

    for slab in &floor.slabs {
        match slab {
            Slab::Rect {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => {
                tokens.push(id_special(SpecialToken::SlabRect));
                tokens.push(id_tick(*x1));
                tokens.push(id_tick(*y1));
                tokens.push(id_tick(*x2));
                tokens.push(id_tick(*y2));
                tokens.push(id_tick(*thickness));
            }
            Slab::Poly { thickness, points } => {
                tokens.push(id_special(SpecialToken::SlabPoly));
                tokens.push(id_tick(*thickness));
                for &(x, y) in points {
                    tokens.push(id_tick(x));
                    tokens.push(id_tick(y));
                }
                tokens.push(id_special(SpecialToken::PolyEnd));
            }
        }
    }

    for wall in &floor.walls {
        tokens.push(id_special(SpecialToken::Wall));
        tokens.push(id_special(match wall.role {
            WallRole::Ext => SpecialToken::Ext,
            WallRole::Int => SpecialToken::Int,
            WallRole::Str => SpecialToken::Str,
        }));
        tokens.push(id_tick(wall.x1));
        tokens.push(id_tick(wall.y1));
        tokens.push(id_tick(wall.x2));
        tokens.push(id_tick(wall.y2));
        tokens.push(id_tick(wall.thickness));

        for op in &wall.openings {
            tokens.push(id_special(SpecialToken::Opening));
            tokens.push(id_special(match op.kind {
                OpeningKind::Door => SpecialToken::Door,
                OpeningKind::Win => SpecialToken::Win,
            }));
            tokens.push(id_tick(op.dist));
            tokens.push(id_tick(op.width));
            tokens.push(id_tick(op.height));
            tokens.push(id_tick(op.sill));
        }
    }

    for col in &floor.columns {
        tokens.push(id_special(SpecialToken::Column));
        tokens.push(id_tick(col.x));
        tokens.push(id_tick(col.y));
        tokens.push(id_tick(col.width));
        tokens.push(id_tick(col.depth));
    }

    tokens.push(id_special(SpecialToken::BimEnd));
    tokens.push(id_special(SpecialToken::Eos));

    EncodedFloor { tokens, prompt_len }
}

/// Decodes a token sequence back into a structured [`FloorIr`].
pub fn decode_floor(tokens: &[u32]) -> Result<FloorIr, TokenizerError> {
    let mut cur = Cursor::new(tokens);

    // Optional leading BOS
    if cur.peek() == Some(id_special(SpecialToken::Bos)) {
        cur.next_raw();
    }

    // Parse <SPEC>
    cur.expect_special(SpecialToken::SpecStart)?;
    cur.expect_special(SpecialToken::Width)?;
    let width = cur.expect_tick()?;
    cur.expect_special(SpecialToken::Depth)?;
    let depth = cur.expect_tick()?;
    cur.expect_special(SpecialToken::Height)?;
    let height = cur.expect_tick()?;
    cur.expect_special(SpecialToken::Rooms)?;
    let rooms = cur.expect_count()?;
    cur.expect_special(SpecialToken::Doors)?;
    let doors = cur.expect_count()?;
    cur.expect_special(SpecialToken::Wins)?;
    let wins = cur.expect_count()?;
    cur.expect_special(SpecialToken::Cols)?;
    let cols = cur.expect_count()?;
    cur.expect_special(SpecialToken::SpecEnd)?;

    // Parse <BIM>
    cur.expect_special(SpecialToken::BimStart)?;
    cur.expect_special(SpecialToken::Lvl)?;
    let level_height = cur.expect_tick()?;

    let mut slabs = Vec::new();
    let mut walls: Vec<Wall> = Vec::new();
    let mut columns = Vec::new();

    loop {
        let (pos, tok_id) = cur
            .next_with_pos()
            .ok_or(TokenizerError::UnexpectedEof("command or </BIM>"))?;

        match decode_token(tok_id) {
            Some(Token::Special(SpecialToken::BimEnd)) => break,
            Some(Token::Special(SpecialToken::SlabRect)) => {
                let x1 = cur.expect_tick()?;
                let y1 = cur.expect_tick()?;
                let x2 = cur.expect_tick()?;
                let y2 = cur.expect_tick()?;
                let thickness = cur.expect_tick()?;
                slabs.push(Slab::Rect {
                    x1,
                    y1,
                    x2,
                    y2,
                    thickness,
                });
            }
            Some(Token::Special(SpecialToken::SlabPoly)) => {
                let thickness = cur.expect_tick()?;
                let mut points = Vec::new();
                while cur.peek() != Some(id_special(SpecialToken::PolyEnd)) {
                    let x = cur.expect_tick()?;
                    let y = cur.expect_tick()?;
                    points.push((x, y));
                }
                cur.expect_special(SpecialToken::PolyEnd)?;
                slabs.push(Slab::Poly { thickness, points });
            }
            Some(Token::Special(SpecialToken::Wall)) => {
                let role = match cur.expect_any_special(&[
                    SpecialToken::Ext,
                    SpecialToken::Int,
                    SpecialToken::Str,
                ])? {
                    SpecialToken::Ext => WallRole::Ext,
                    SpecialToken::Int => WallRole::Int,
                    SpecialToken::Str => WallRole::Str,
                    _ => unreachable!(),
                };
                let x1 = cur.expect_tick()?;
                let y1 = cur.expect_tick()?;
                let x2 = cur.expect_tick()?;
                let y2 = cur.expect_tick()?;
                let thickness = cur.expect_tick()?;
                walls.push(Wall {
                    role,
                    x1,
                    y1,
                    x2,
                    y2,
                    thickness,
                    openings: Vec::new(),
                });
            }
            Some(Token::Special(SpecialToken::Opening)) => {
                let host = walls
                    .last_mut()
                    .ok_or(TokenizerError::OrphanOpening { pos })?;
                let kind = match cur
                    .expect_any_special(&[SpecialToken::Door, SpecialToken::Win])?
                {
                    SpecialToken::Door => OpeningKind::Door,
                    SpecialToken::Win => OpeningKind::Win,
                    _ => unreachable!(),
                };
                let dist = cur.expect_tick()?;
                let width = cur.expect_tick()?;
                let height = cur.expect_tick()?;
                let sill = cur.expect_tick()?;
                host.openings.push(Opening {
                    kind,
                    dist,
                    width,
                    height,
                    sill,
                });
            }
            Some(Token::Special(SpecialToken::Column)) => {
                let x = cur.expect_tick()?;
                let y = cur.expect_tick()?;
                let width = cur.expect_tick()?;
                let depth = cur.expect_tick()?;
                columns.push(Column { x, y, width, depth });
            }
            _ => {
                return Err(TokenizerError::UnexpectedToken {
                    pos,
                    id: tok_id,
                    name: token_name(tok_id),
                    expected: "SR | SP | W | O | C | </BIM>",
                });
            }
        }
    }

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

struct Cursor<'a> {
    tokens: &'a [u32],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(tokens: &'a [u32]) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<u32> {
        self.tokens.get(self.pos).copied()
    }

    fn next_raw(&mut self) -> Option<u32> {
        let tok = self.peek()?;
        self.pos += 1;
        Some(tok)
    }

    fn next_with_pos(&mut self) -> Option<(usize, u32)> {
        let pos = self.pos;
        let tok = self.next_raw()?;
        Some((pos, tok))
    }

    fn expect_special(&mut self, expected: SpecialToken) -> Result<(), TokenizerError> {
        let (pos, id) = self
            .next_with_pos()
            .ok_or(TokenizerError::UnexpectedEof("special token"))?;
        if id == expected.id() {
            Ok(())
        } else {
            Err(TokenizerError::UnexpectedToken {
                pos,
                id,
                name: token_name(id),
                expected: "matching special token",
            })
        }
    }

    fn expect_any_special(
        &mut self,
        allowed: &[SpecialToken],
    ) -> Result<SpecialToken, TokenizerError> {
        let (pos, id) = self
            .next_with_pos()
            .ok_or(TokenizerError::UnexpectedEof("special enum token"))?;
        if let Some(sp) = SpecialToken::from_id(id) {
            if allowed.contains(&sp) {
                return Ok(sp);
            }
        }
        Err(TokenizerError::UnexpectedToken {
            pos,
            id,
            name: token_name(id),
            expected: "allowed special enum token",
        })
    }

    fn expect_tick(&mut self) -> Result<Tick, TokenizerError> {
        let (pos, id) = self
            .next_with_pos()
            .ok_or(TokenizerError::UnexpectedEof("tick token"))?;
        match decode_token(id) {
            Some(Token::Tick(t)) => Ok(t),
            _ => Err(TokenizerError::UnexpectedToken {
                pos,
                id,
                name: token_name(id),
                expected: "quantized tick token",
            }),
        }
    }

    fn expect_count(&mut self) -> Result<u16, TokenizerError> {
        let (pos, id) = self
            .next_with_pos()
            .ok_or(TokenizerError::UnexpectedEof("count token"))?;
        match decode_token(id) {
            Some(Token::Count(n)) => Ok(n),
            _ => Err(TokenizerError::UnexpectedToken {
                pos,
                id,
                name: token_name(id),
                expected: "integer count token",
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bim_ir::synth::generate_synthetic_floor;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn encode_decode_roundtrip_over_200_synthetic_floors() {
        let mut rng = StdRng::seed_from_u64(1234);
        for i in 0..200 {
            let floor = generate_synthetic_floor(&mut rng);
            let encoded = encode_floor(&floor);
            assert_eq!(encoded.prompt_len, 18);
            assert_eq!(
                encoded.tokens[encoded.prompt_len - 1],
                id_special(SpecialToken::BimStart)
            );
            assert_eq!(*encoded.tokens.last().unwrap(), id_special(SpecialToken::Eos));

            let decoded = decode_floor(&encoded.tokens)
                .unwrap_or_else(|e| panic!("floor #{i} decode failed: {e}"));
            assert_eq!(floor, decoded, "floor #{i} mismatch after token roundtrip");
        }
    }
}
