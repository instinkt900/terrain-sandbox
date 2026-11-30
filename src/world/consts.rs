//! World sizes. 1.0 = 1 metre, Y is up.

/// Grid cells along one side of a chunk.
pub const CHUNK_CELLS: usize = 16;
/// Height vertices along one side of a chunk (cells + 1: chunks share their edge vertices).
pub const CHUNK_VERTS: usize = CHUNK_CELLS + 1;
/// Chunks along one side of a tile.
pub const CHUNKS_PER_TILE: usize = 16;
/// Grid cells along one side of a tile.
pub const TILE_CELLS: usize = CHUNK_CELLS * CHUNKS_PER_TILE;
/// Height vertices along one side of a tile.
pub const TILE_VERTS: usize = TILE_CELLS + 1;
/// Metres between height vertices.
pub const VERTEX_SPACING: f32 = 1.0;
/// Chunk edge length in metres.
pub const CHUNK_SIZE: f32 = CHUNK_CELLS as f32 * VERTEX_SPACING;
/// Tile edge length in metres.
pub const TILE_SIZE: f32 = TILE_CELLS as f32 * VERTEX_SPACING;

/// Texture layers per chunk.
pub const LAYERS_PER_CHUNK: usize = 4;
/// Texels along one side of a chunk's layer weight map (16 m / 64 = 25 cm per texel).
pub const WEIGHT_RES: usize = 64;

/// Hole cells along one side of a chunk: 8 × 8 cells of 2 m (WoW's "high-res" holes).
pub const HOLE_CELLS: usize = 8;

/// The world is tiles -HALF_WORLD_TILES .. HALF_WORLD_TILES in x and z: 64 × 64 tiles, 16 km.
/// Tiles outside still stream, but the horizon mesh (chapter 12) only covers this square.
pub const HALF_WORLD_TILES: i32 = 32;
/// Metres between horizon mesh vertices: 4 × 4 cells per tile.
pub const HORIZON_SPACING: f32 = 64.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_the_design() {
        assert_eq!(CHUNK_VERTS, 17);
        assert_eq!(TILE_VERTS, 257);
        assert_eq!(CHUNK_SIZE, 16.0);
        assert_eq!(TILE_SIZE, 256.0);
    }
}
