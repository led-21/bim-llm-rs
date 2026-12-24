# `BIM-IR v1` Specification

This document defines the formal grammar, spatial quantization rules, canonical ordering, and compilation contract between **`BIM-IR v1`** and **DotNetBIM** `.bim` files.

---

## 1. Design Goals

1. **Minimal Token Footprint:** Reduce floor plans by ~15–20× compared to raw `.bim` JSON so a typical floor fits comfortably inside `1,024` tokens.
2. **Exact Spatial Alignment:** Eliminate floating-point drift by snapping coordinates to a `5 cm` (`0.05 m`) architectural grid where every coordinate is a single token.
3. **Zero Cross-Element IDs:** Remove UUIDs, IFC GlobalIds, and explicit `wallId` references from the token stream.
4. **Fixed-Arity Commands:** Keep parsing trivial and enable exact **grammar-constrained decoding**.
5. **Deterministic Compilation:** Any syntactically valid `BIM-IR v1` sequence compiles deterministically into a valid `.bim` JSON file for DotNetBIM.

---

## 2. Scope (v1)

`BIM-IR v1` models a **single floor (level)** with the four core architectural/structural primitives:

- **Level (`LVL`)** — floor-to-floor height
- **Slab (`SR`, `SP`)** — rectangular or simplified polygonal floor slab
- **Wall (`W`)** — exterior, interior, or structural wall segments
- **Opening (`O`)** — doors and windows attached to their host wall
- **Column (`C`)** — rectilinear structural columns

---

## 3. Coordinate System & Quantization

- **Origin Normalization:** Every floor is translated so that `min(x) = 0.00` and `min(y) = 0.00` across its core geometry.
- **Grid Resolution:** `0.05 m` (`5 cm`).
- **Range:** `[0.00 m, 50.00 m]` → integer tick `t ∈ [0, 1000]`, where `meters = t * 0.05`.
- **Single-Token Encoding:** Each tick `t` maps to a dedicated numeric token `Q_0000` .. `Q_1000` (displayed as `0.00` .. `50.00` in human-readable text).

---

## 4. Document Structure

A complete training or inference sample consists of a `<SPEC>` conditioning block followed by a `<BIM>` geometry block:

```text
<SPEC>
WIDTH <q>
DEPTH <q>
HEIGHT <q>
ROOMS <n>
DOORS <n>
WINS <n>
COLS <n>
</SPEC>
<BIM>
LVL <h>
... slabs (SR / SP) ...
... exterior walls (W EXT) and their openings (O) ...
... interior / structural walls (W INT / W STR) and their openings (O) ...
... columns (C) ...
</BIM>
```

### `<SPEC>` Fields

All `<SPEC>` fields are deterministically computable from any `.bim` floor (no manual annotation required for v1):

| Field | Domain | Meaning |
| :--- | :--- | :--- |
| `WIDTH` | `q ∈ [1.00, 50.00]` | Bounding-box width along X (meters) |
| `DEPTH` | `q ∈ [1.00, 50.00]` | Bounding-box depth along Y (meters) |
| `HEIGHT` | `q ∈ [2.20, 6.00]` | Floor-to-floor height (meters) |
| `ROOMS` | `n ∈ [0, 32]` | Count of enclosed rooms/spaces detected |
| `DOORS` | `n ∈ [0, 64]` | Count of door openings |
| `WINS` | `n ∈ [0, 64]` | Count of window openings |
| `COLS` | `n ∈ [0, 64]` | Count of structural columns |

---

## 5. Command Grammar (`<BIM>` Block)

| Command | Syntax | Arity | Semantics |
| :--- | :--- | :---: | :--- |
| `LVL` | `LVL <h>` | 1 | Sets floor height `h` (meters). Appears once at the start of `<BIM>`. |
| `SR` | `SR <x1> <y1> <x2> <y2> <t>` | 5 | Axis-aligned rectangular slab from `(x1, y1)` to `(x2, y2)` with thickness `t`. |
| `SP` | `SP <t> <x1> <y1> ... <xk> <yk> END` | `1 + 2k + 1` | Polygonal slab (`k >= 3`, simplified via Douglas-Peucker, max 16 vertices) with thickness `t`. |
| `W` | `W <EXT\|INT\|STR> <x1> <y1> <x2> <y2> <t>` | 6 | Wall segment from `(x1, y1)` to `(x2, y2)`, thickness `t`, inheriting height `LVL.h`. |
| `O` | `O <DOOR\|WIN> <dist> <w> <h> <sill>` | 5 | Opening hosted on the **immediately preceding `W`**, at offset `dist` from wall start, width `w`, height `h`, sill height `sill`. |
| `C` | `C <x> <y> <w> <d>` | 4 | Column centered at `(x, y)` with cross-section `w × d`, height `LVL.h`, rotation `0°`. |

---

## 6. Canonical Ordering

To maximize autoregressive learnability and enable deterministic deduplication, elements inside `<BIM>` are emitted in a strict canonical order:

1. `LVL`
2. Slabs (`SR` / `SP`), sorted by `(min_y, min_x, max_y, max_x)`
3. Exterior walls (`W EXT`), oriented so `(x1, y1) <= (x2, y2)`, sorted by `(y1, x1, y2, x2)`; each immediately followed by its openings (`O`) sorted by `dist` ascending
4. Interior and structural walls (`W INT`, `W STR`), same orientation & sorting, each immediately followed by its openings (`O`) sorted by `dist` ascending
5. Columns (`C`), sorted by `(y, x)`

---

## 7. Deterministic Compilation (`BIM-IR v1` → `.bim`)

When compiling to a DotNetBIM `.bim` JSON file:
- `schemaVersion`: `1`
- `levels`: single level `lvl-0` at `elevationMeters: 0.0`, `defaultHeightMeters: LVL.h`
- `materials`: standard built-in DotNetBIM material palette (`mat-masonry`, `mat-concrete`, `mat-glass`, `mat-wood`)
- `W EXT` → `$type: "wall"`, `isStructural: false`, `materialId: "mat-masonry"`
- `W INT` → `$type: "wall"`, `isStructural: false`, `materialId: "mat-masonry"`
- `W STR` → `$type: "wall"`, `isStructural: true`, `materialId: "mat-concrete"`
- `O DOOR` → `$type: "opening"`, `kind: "door"`, `wallId: <previous_wall_id>`, `materialId: "mat-wood"`
- `O WIN` → `$type: "opening"`, `kind: "window"`, `wallId: <previous_wall_id>`, `materialId: "mat-glass"`
- `SR` / `SP` → `$type: "slab"`, `profile: [...]`, `thicknessMeters: t`, `materialId: "mat-concrete"`
- `C` → `$type: "column"`, `center: {x, y}`, `widthMeters: w`, `depthMeters: d`, `heightMeters: LVL.h`, `materialId: "mat-concrete"`
- All `id` (8-char hex) and `ifcGlobalId` (22-char IFC base64) fields are generated deterministically or via UUIDv4 by the compiler.

---

## 8. Constrained Decoding & Validation Rules

During autoregressive sampling, a finite-state logit mask enforces:
1. Valid command transitions (`LVL` first, `O` only after `W`, valid argument types per slot).
2. Coordinate bounds (`x <= WIDTH`, `y <= DEPTH`).
3. Wall non-degeneracy (`(x1, y1) != (x2, y2)`).
4. Opening fit (`dist >= 0.05` and `dist + w <= wall_length - 0.05`, `sill + h <= LVL.h`).

Post-generation geometric validation additionally scores:
- Exterior perimeter closure
- Zero overlapping walls or openings
- Opening placement consistency (windows on exterior walls, doors connecting spaces)
- `<SPEC>` adherence (bounding box and element counts)
