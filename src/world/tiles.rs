//! The tiles in memory, and height lookups that work across tile edges.

use std::collections::HashMap;

use super::TileCoord;
use super::consts::{TILE_CELLS, TILE_SIZE};
use crate::terrain::tile::TerrainTile;

/// A loaded tile and whether it has changes that are not on disk yet.
pub struct LoadedTile {
    pub tile: TerrainTile,
    pub unsaved: bool,
}

#[derive(Default)]
pub struct TileMap {
    pub tiles: HashMap<TileCoord, LoadedTile>,
}

impl TileCoord {
    /// The tile that holds a world position.
    pub fn at(x: f32, z: f32) -> Self {
        Self {
            x: (x / TILE_SIZE).floor() as i32,
            z: (z / TILE_SIZE).floor() as i32,
        }
    }

    /// World position of the tile's corner (x, z).
    pub fn origin(self) -> (f32, f32) {
        (self.x as f32 * TILE_SIZE, self.z as f32 * TILE_SIZE)
    }

    pub fn offset(self, dx: i32, dz: i32) -> Self {
        Self {
            x: self.x + dx,
            z: self.z + dz,
        }
    }
}

impl TileMap {
    /// Add a tile that is in the same state as on disk.
    pub fn insert(&mut self, coord: TileCoord, tile: TerrainTile) {
        self.tiles.insert(
            coord,
            LoadedTile {
                tile,
                unsaved: false,
            },
        );
    }

    pub fn contains(&self, coord: TileCoord) -> bool {
        self.tiles.contains_key(&coord)
    }

    pub fn get(&self, coord: TileCoord) -> Option<&TerrainTile> {
        self.tiles.get(&coord).map(|t| &t.tile)
    }

    /// Ground height at a world position, if that tile is loaded and there is no hole there.
    pub fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        let coord = TileCoord::at(x, z);
        let (ox, oz) = coord.origin();
        let tile = self.get(coord)?;
        if tile.is_hole(x - ox, z - oz) {
            return None; // picking rays go through holes
        }
        Some(tile.heights.sample(x - ox, z - oz))
    }

    /// The water surface height at a world position, if there is water there.
    pub fn water_at(&self, x: f32, z: f32) -> Option<f32> {
        let coord = TileCoord::at(x, z);
        let (ox, oz) = coord.origin();
        self.get(coord)?.water_at(x - ox, z - oz)
    }

    /// Height of vertex (x, z) of tile `coord`, where x and z may be one step outside the tile
    /// (-1 or TILE_VERTS). Then the neighbour tile is read, so normals on tile edges are right.
    /// If the neighbour is not loaded, the edge is clamped, as inside a single heightmap.
    pub fn vertex_height(&self, coord: TileCoord, x: isize, z: isize) -> f32 {
        let cells = TILE_CELLS as isize;
        let step = |v: isize| {
            if v < 0 {
                -1
            } else if v > cells {
                1
            } else {
                0
            }
        };
        let (dx, dz) = (step(x), step(z));
        if (dx, dz) != (0, 0)
            && let Some(neighbour) = self.get(coord.offset(dx as i32, dz as i32))
        {
            // Vertex `cells` of one tile is vertex 0 of the next.
            return neighbour.heights.get(x - dx * cells, z - dz * cells);
        }
        self.get(coord).map_or(0.0, |t| t.heights.get(x, z))
    }

    /// Make the edges `coord` shares with its loaded neighbours equal. `keep` is how much of
    /// this tile's edge to keep: 0.5 averages both sides, 0.0 copies the neighbour's edge.
    /// Returns the neighbours that changed.
    pub fn stitch(&mut self, coord: TileCoord, keep: f32) -> Vec<TileCoord> {
        let mut changed = Vec::new();
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let other = coord.offset(dx, dz);
            // Take the neighbour out of the map, so we can change both tiles at once.
            let Some(mut neighbour) = self.tiles.remove(&other) else {
                continue;
            };
            let me = &mut self.tiles.get_mut(&coord).expect("tile is loaded").tile;
            let mut differs = false;
            for i in 0..=TILE_CELLS {
                // Our edge towards the neighbour is the neighbour's edge towards us.
                let (ax, az) = edge_vertex(dx, dz, i);
                let (bx, bz) = edge_vertex(-dx, -dz, i);
                let a = me.heights.get(ax as isize, az as isize);
                let b = neighbour.tile.heights.get(bx as isize, bz as isize);
                if a != b {
                    let mixed = a * keep + b * (1.0 - keep);
                    me.heights.set(ax, az, mixed);
                    if mixed != b {
                        neighbour.tile.heights.set(bx, bz, mixed);
                        differs = true;
                    }
                }
            }
            if differs {
                neighbour.unsaved = true;
                changed.push(other);
            }
            self.tiles.insert(other, neighbour);
        }
        changed
    }
}

/// Vertex `i` along a tile's edge on the side towards (dx, dz).
fn edge_vertex(dx: i32, dz: i32, i: usize) -> (usize, usize) {
    match (dx, dz) {
        (1, 0) => (TILE_CELLS, i),
        (-1, 0) => (0, i),
        (0, 1) => (i, TILE_CELLS),
        _ => (i, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map_with(coords: &[TileCoord]) -> TileMap {
        let mut map = TileMap::default();
        for &c in coords {
            map.tiles.insert(
                c,
                LoadedTile {
                    tile: TerrainTile::flat(),
                    unsaved: false,
                },
            );
        }
        map
    }

    #[test]
    fn tile_at_handles_negative_positions() {
        assert_eq!(TileCoord::at(10.0, 10.0), TileCoord { x: 0, z: 0 });
        assert_eq!(TileCoord::at(-0.5, 300.0), TileCoord { x: -1, z: 1 });
        assert_eq!(TileCoord::at(-256.0, -256.1), TileCoord { x: -1, z: -2 });
    }

    #[test]
    fn height_at_reads_the_right_tile() {
        let a = TileCoord { x: 0, z: 0 };
        let b = TileCoord { x: 1, z: 0 };
        let mut map = map_with(&[a, b]);
        map.tiles.get_mut(&b).unwrap().tile.heights.set(10, 20, 7.0);
        assert_eq!(map.height_at(256.0 + 10.0, 20.0), Some(7.0));
        assert_eq!(map.height_at(10.0, 20.0), Some(0.0));
        assert_eq!(
            map.height_at(-10.0, 20.0),
            None,
            "tile (-1, 0) is not loaded"
        );
    }

    #[test]
    fn height_at_sees_through_holes() {
        let a = TileCoord { x: 0, z: 0 };
        let mut map = map_with(&[a]);
        let tile = &mut map.tiles.get_mut(&a).unwrap().tile;
        tile.holes[0] |= crate::terrain::tile::hole_bit(0, 0); // x, z 0..2
        assert_eq!(map.height_at(1.0, 1.0), None);
        assert_eq!(map.height_at(3.0, 1.0), Some(0.0));
    }

    #[test]
    fn vertex_height_crosses_into_the_neighbour() {
        let a = TileCoord { x: 0, z: 0 };
        let b = TileCoord { x: 1, z: 0 };
        let mut map = map_with(&[a, b]);
        map.tiles.get_mut(&b).unwrap().tile.heights.set(1, 5, 3.0);
        // Vertex 257 of tile a is vertex 1 of tile b.
        assert_eq!(map.vertex_height(a, 257, 5), 3.0);
        // Without a neighbour, it clamps.
        assert_eq!(map.vertex_height(a, -1, 5), 0.0);
    }

    #[test]
    fn stitch_averages_shared_edges() {
        let a = TileCoord { x: 0, z: 0 };
        let b = TileCoord { x: 1, z: 0 };
        let mut map = map_with(&[a, b]);
        map.tiles
            .get_mut(&a)
            .unwrap()
            .tile
            .heights
            .set(256, 40, 4.0);
        let changed = map.stitch(a, 0.5);
        assert_eq!(changed, vec![b]);
        assert_eq!(map.get(a).unwrap().heights.get(256, 40), 2.0);
        assert_eq!(map.get(b).unwrap().heights.get(0, 40), 2.0);
        assert!(map.tiles[&b].unsaved);
    }

    #[test]
    fn stitch_can_copy_the_neighbours_edge() {
        let a = TileCoord { x: 0, z: 0 };
        let b = TileCoord { x: 0, z: 1 };
        let mut map = map_with(&[a, b]);
        map.tiles.get_mut(&b).unwrap().tile.heights.set(30, 0, 6.0);
        let changed = map.stitch(a, 0.0);
        assert!(changed.is_empty(), "the neighbour is not changed");
        assert_eq!(map.get(a).unwrap().heights.get(30, 256), 6.0);
    }
}
