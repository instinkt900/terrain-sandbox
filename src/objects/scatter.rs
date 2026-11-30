//! Put trees, bushes and rocks on a tile, from the ground textures under them.

use super::ObjectInstance;
use crate::terrain::noise::random01;
use crate::terrain::textures::{GRASS, ROCK};
use crate::terrain::tile::TerrainTile;
use crate::world::TileCoord;
use crate::world::consts::TILE_SIZE;

/// Metres between candidate points. Each candidate is moved randomly inside its cell.
const SPACING: f32 = 6.0;

/// Fill `tile.objects`. The same tile and seed always give the same objects.
pub fn scatter(tile: &mut TerrainTile, coord: TileCoord, seed: u32) {
    let cells = (TILE_SIZE / SPACING) as i32;
    // Random numbers per world cell, so neighbouring tiles do not repeat each other.
    let (cx0, cz0) = (coord.x * cells, coord.z * cells);
    for cz in 0..cells {
        for cx in 0..cells {
            let (gx, gz) = (cx0 + cx, cz0 + cz);
            let r = |n: u32| random01(gx, gz, seed.wrapping_add(n));
            let x = (cx as f32 + r(1)) * SPACING;
            let z = (cz as f32 + r(2)) * SPACING;
            if tile.is_hole(x, z) {
                continue;
            }
            let Some(model) = pick_model(tile, x, z, r(3)) else {
                continue;
            };
            tile.objects.push(ObjectInstance {
                model: model.to_string(),
                position: [x, tile.heights.sample(x, z), z],
                yaw: r(4) * std::f32::consts::TAU,
                scale: 0.8 + r(5) * 0.5,
            });
        }
    }
}

/// What, if anything, grows at a point. `chance` is a random number in [0, 1).
fn pick_model(tile: &TerrainTile, x: f32, z: f32, chance: f32) -> Option<&'static str> {
    let grass = tile.ground_weight(x, z, GRASS);
    let rock = tile.ground_weight(x, z, ROCK);
    if rock > 0.5 {
        return (chance < 0.12).then_some("rock");
    }
    if grass > 0.7 {
        return match chance {
            c if c < 0.02 => Some("tree_pine"),
            c if c < 0.035 => Some("tree_round"),
            c if c < 0.06 => Some("bush"),
            _ => None,
        };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_is_repeatable_and_sits_on_the_ground() {
        let coord = TileCoord { x: 2, z: -1 };
        let mut a = TerrainTile::generate(1, coord);
        let mut b = TerrainTile::generate(1, coord);
        scatter(&mut a, coord, 1);
        scatter(&mut b, coord, 1);
        assert_eq!(a.objects, b.objects);
        assert!(a.objects.len() > 50, "only {} objects", a.objects.len());
        for o in &a.objects {
            let [x, y, z] = o.position;
            assert!((y - a.heights.sample(x, z)).abs() < 1e-4);
        }
    }

    #[test]
    fn nothing_grows_on_sand() {
        let mut tile = TerrainTile::flat();
        for layers in &mut tile.layers {
            layers.ids = [crate::terrain::textures::SAND; 4];
        }
        scatter(&mut tile, TileCoord { x: 0, z: 0 }, 1);
        assert!(tile.objects.is_empty());
    }
}
