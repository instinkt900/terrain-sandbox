//! A terrain tile: one 257×257 height grid, drawn as 16×16 chunks.

use glam::Vec3;

use super::heightmap::Heightmap;
use super::layers::{ChunkLayers, normalize_weights};
use super::noise;
use super::textures::{DIRT, GRASS, ROCK, SAND};
use crate::math::Aabb;
use crate::objects::ObjectInstance;
use crate::world::TileCoord;
use crate::world::consts::{
    CHUNK_CELLS, CHUNK_SIZE, CHUNKS_PER_TILE, HOLE_CELLS, TILE_SIZE, TILE_VERTS, VERTEX_SPACING,
    WEIGHT_RES,
};

pub struct TerrainTile {
    pub heights: Heightmap,
    /// One entry per chunk, row by row: index `cz * CHUNKS_PER_TILE + cx`.
    pub layers: Vec<ChunkLayers>,
    /// Placed objects, in tile space.
    pub objects: Vec<ObjectInstance>,
    /// Zone id of each chunk, row by row (see `src/zones.rs`).
    pub zones: Vec<u8>,
    /// Water surface height of each chunk, if it has water.
    pub water: Vec<Option<f32>>,
    /// Holes of each chunk: 64 bits, bit `hz * 8 + hx` set where the 2 m cell (hx, hz) is a hole.
    pub holes: Vec<u64>,
}

impl TerrainTile {
    /// A tile of noise hills, painted by slope and height. The noise uses world positions,
    /// so neighbouring tiles join up.
    pub fn generate(seed: u32, coord: TileCoord) -> Self {
        let (ox, oz) = (coord.x as f32 * TILE_SIZE, coord.z as f32 * TILE_SIZE);
        let heights = Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |x, z| {
            noise::terrain_height(ox + x, oz + z, seed)
        });
        let mut tile = Self {
            heights,
            layers: vec![ChunkLayers::single(GRASS); CHUNKS_PER_TILE * CHUNKS_PER_TILE],
            objects: Vec::new(),
            zones: vec![0; CHUNKS_PER_TILE * CHUNKS_PER_TILE],
            water: vec![None; CHUNKS_PER_TILE * CHUNKS_PER_TILE],
            holes: vec![0; CHUNKS_PER_TILE * CHUNKS_PER_TILE],
        };
        tile.auto_paint(seed, (ox, oz));
        tile
    }

    /// Flat ground at height 0, all grass.
    pub fn flat() -> Self {
        Self {
            heights: Heightmap::flat(TILE_VERTS, VERTEX_SPACING),
            layers: vec![ChunkLayers::single(GRASS); CHUNKS_PER_TILE * CHUNKS_PER_TILE],
            objects: Vec::new(),
            zones: vec![0; CHUNKS_PER_TILE * CHUNKS_PER_TILE],
            water: vec![None; CHUNKS_PER_TILE * CHUNKS_PER_TILE],
            holes: vec![0; CHUNKS_PER_TILE * CHUNKS_PER_TILE],
        }
    }

    pub fn chunk_index(cx: usize, cz: usize) -> usize {
        cz * CHUNKS_PER_TILE + cx
    }

    /// How much of ground texture `id` shows at a point (tile space): 0 to 1.
    /// Reads the nearest weight texel; good enough for placing things.
    pub fn ground_weight(&self, x: f32, z: f32, id: u8) -> f32 {
        let texel = CHUNK_SIZE / WEIGHT_RES as f32;
        let tx = ((x / texel) as usize).min(CHUNKS_PER_TILE * WEIGHT_RES - 1);
        let tz = ((z / texel) as usize).min(CHUNKS_PER_TILE * WEIGHT_RES - 1);
        let layers = &self.layers[Self::chunk_index(tx / WEIGHT_RES, tz / WEIGHT_RES)];
        let w = layers.weights[(tz % WEIGHT_RES) * WEIGHT_RES + tx % WEIGHT_RES];
        (0..4)
            .filter(|&slot| layers.ids[slot] == id)
            .map(|slot| w[slot] as f32 / 255.0)
            .sum()
    }

    /// The water surface height at a point (tile space), if its chunk has water.
    pub fn water_at(&self, x: f32, z: f32) -> Option<f32> {
        let cell = |v: f32| ((v / CHUNK_SIZE) as usize).min(CHUNKS_PER_TILE - 1);
        self.water[Self::chunk_index(cell(x), cell(z))]
    }

    /// Is the point (tile space) inside a hole?
    pub fn is_hole(&self, x: f32, z: f32) -> bool {
        let cell = CHUNK_SIZE / HOLE_CELLS as f32; // 2 m
        let last = CHUNKS_PER_TILE * HOLE_CELLS - 1;
        let hx = ((x / cell) as usize).min(last);
        let hz = ((z / cell) as usize).min(last);
        let bits = self.holes[Self::chunk_index(hx / HOLE_CELLS, hz / HOLE_CELLS)];
        bits & hole_bit(hx % HOLE_CELLS, hz % HOLE_CELLS) != 0
    }

    /// The opposite of `chunk_index`.
    pub fn chunk_coords(index: usize) -> (usize, usize) {
        (index % CHUNKS_PER_TILE, index / CHUNKS_PER_TILE)
    }

    /// Paint every chunk with grass, dirt, rock and sand from the shape of the ground:
    /// rock on steep slopes, sand low down, dirt in noisy patches, grass everywhere else.
    /// `origin` is the tile's corner in world space, for the noise.
    pub fn auto_paint(&mut self, seed: u32, origin: (f32, f32)) {
        for cz in 0..CHUNKS_PER_TILE {
            for cx in 0..CHUNKS_PER_TILE {
                let mut layers = ChunkLayers::single(GRASS);
                layers.ids = [GRASS, DIRT, ROCK, SAND];
                for tz in 0..WEIGHT_RES {
                    for tx in 0..WEIGHT_RES {
                        // The texel centre, in tile space.
                        let texel = CHUNK_SIZE / WEIGHT_RES as f32;
                        let x = cx as f32 * CHUNK_SIZE + (tx as f32 + 0.5) * texel;
                        let z = cz as f32 * CHUNK_SIZE + (tz as f32 + 0.5) * texel;
                        layers.weights[tz * WEIGHT_RES + tx] =
                            self.ground_weights(x, z, seed, origin);
                    }
                }
                self.layers[Self::chunk_index(cx, cz)] = layers;
            }
        }
    }

    /// Weights for [grass, dirt, rock, sand] at one point (tile space).
    fn ground_weights(&self, x: f32, z: f32, seed: u32, origin: (f32, f32)) -> [u8; 4] {
        let h = self.heights.sample(x, z);
        // Slope from the height change over one metre in each direction.
        let dx = self.heights.sample(x + 0.5, z) - self.heights.sample(x - 0.5, z);
        let dz = self.heights.sample(x, z + 0.5) - self.heights.sample(x, z - 0.5);
        let steepness = (dx * dx + dz * dz).sqrt(); // rise per metre

        let rock = smoothstep(0.5, 0.9, steepness);
        let sand = smoothstep(20.0, 12.0, h) * (1.0 - rock);
        let (wx, wz) = (origin.0 + x, origin.1 + z);
        let patches = noise::fbm(wx / 20.0, wz / 20.0, seed + 7, 3);
        let dirt = smoothstep(0.1, 0.4, patches) * (1.0 - rock) * (1.0 - sand);
        let grass = (1.0 - rock - sand - dirt).max(0.0);
        normalize_weights([grass, dirt, rock, sand])
    }

    /// The first height vertex (x, z) of a chunk. Chunk (cx, cz) covers vertices
    /// `first ..= first + CHUNK_CELLS` in each direction, so neighbours share an edge row.
    pub fn chunk_origin(cx: usize, cz: usize) -> (usize, usize) {
        (cx * CHUNK_CELLS, cz * CHUNK_CELLS)
    }

    /// Bounding box of a chunk, in tile space.
    pub fn chunk_bounds(&self, cx: usize, cz: usize) -> Aabb {
        let (x0, z0) = Self::chunk_origin(cx, cz);
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for z in z0..=z0 + CHUNK_CELLS {
            for x in x0..=x0 + CHUNK_CELLS {
                let h = self.heights.get(x as isize, z as isize);
                low = low.min(h);
                high = high.max(h);
            }
        }
        let spacing = self.heights.spacing;
        let size = CHUNK_CELLS as f32 * spacing;
        let min = Vec3::new(x0 as f32 * spacing, low, z0 as f32 * spacing);
        Aabb::new(min, Vec3::new(min.x + size, high, min.z + size))
    }
}

/// The bit for hole cell (hx, hz) of a chunk, each 0..8.
pub fn hole_bit(hx: usize, hz: usize) -> u64 {
    1 << (hz * HOLE_CELLS + hx)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_bounds_cover_the_chunk() {
        let mut tile = TerrainTile::flat();
        tile.heights.set(20, 18, 5.0); // inside chunk (1, 1)
        let b = tile.chunk_bounds(1, 1);
        assert_eq!(b.min, Vec3::new(16.0, 0.0, 16.0));
        assert_eq!(b.max, Vec3::new(32.0, 5.0, 32.0));
        // The neighbour does not contain the bump.
        assert_eq!(tile.chunk_bounds(2, 1).max.y, 0.0);
    }

    #[test]
    fn auto_paint_puts_rock_on_cliffs() {
        // Flat ground at 30 m (above the sand line), with a cliff along x = 128.
        let heights = Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |x, _| {
            if x < 128.0 { 30.0 } else { 60.0 }
        });
        let mut tile = TerrainTile {
            heights,
            ..TerrainTile::flat()
        };
        tile.auto_paint(1, (0.0, 0.0));
        let flat = tile.ground_weights(40.0, 40.0, 1, (0.0, 0.0));
        let cliff = tile.ground_weights(128.0, 40.0, 1, (0.0, 0.0));
        assert_eq!(flat[2], 0, "no rock on flat ground: {flat:?}");
        assert!(cliff[2] > 200, "rock on the cliff: {cliff:?}");
    }

    #[test]
    fn holes_are_found_by_position() {
        let mut tile = TerrainTile::flat();
        // Chunk (1, 0), hole cell (3, 2): x 16 + 6..8, z 4..6.
        tile.holes[TerrainTile::chunk_index(1, 0)] |= hole_bit(3, 2);
        assert!(tile.is_hole(23.0, 5.0));
        assert!(!tile.is_hole(21.0, 5.0));
        assert!(!tile.is_hole(23.0, 7.0));
    }

    #[test]
    fn neighbours_share_their_edge_vertices() {
        let (a, _) = TerrainTile::chunk_origin(0, 0);
        let (b, _) = TerrainTile::chunk_origin(1, 0);
        // Chunk 0 ends at vertex 16, chunk 1 starts at vertex 16.
        assert_eq!(a + CHUNK_CELLS, b);
    }
}
