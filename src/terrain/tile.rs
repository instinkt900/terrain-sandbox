//! A terrain tile: one 257×257 height grid, drawn as 16×16 chunks.

use glam::Vec3;

use super::heightmap::Heightmap;
use super::noise;
use crate::math::Aabb;
use crate::world::consts::{CHUNK_CELLS, TILE_VERTS, VERTEX_SPACING};

pub struct TerrainTile {
    pub heights: Heightmap,
}

impl TerrainTile {
    /// A tile of noise hills.
    pub fn generate(seed: u32) -> Self {
        let heights = Heightmap::from_fn(TILE_VERTS, VERTEX_SPACING, |x, z| {
            noise::terrain_height(x, z, seed)
        });
        Self { heights }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_bounds_cover_the_chunk() {
        let mut tile = TerrainTile {
            heights: Heightmap::flat(TILE_VERTS, VERTEX_SPACING),
        };
        tile.heights.set(20, 18, 5.0); // inside chunk (1, 1)
        let b = tile.chunk_bounds(1, 1);
        assert_eq!(b.min, Vec3::new(16.0, 0.0, 16.0));
        assert_eq!(b.max, Vec3::new(32.0, 5.0, 32.0));
        // The neighbour does not contain the bump.
        assert_eq!(tile.chunk_bounds(2, 1).max.y, 0.0);
    }

    #[test]
    fn neighbours_share_their_edge_vertices() {
        let (a, _) = TerrainTile::chunk_origin(0, 0);
        let (b, _) = TerrainTile::chunk_origin(1, 0);
        // Chunk 0 ends at vertex 16, chunk 1 starts at vertex 16.
        assert_eq!(a + CHUNK_CELLS, b);
    }
}
