//! Ground cover ("detail doodads" in WoW): grass and flowers that grow from the ground textures,
//! made near the camera only, and never saved.

pub mod pass;

use glam::Vec3;

use crate::terrain::noise::random01;
use crate::terrain::textures::{DIRT, GRASS};
use crate::terrain::tile::TerrainTile;
use crate::world::TileCoord;
use crate::world::consts::{CHUNK_SIZE, CHUNKS_PER_TILE};

/// The kinds of ground cover. Each has a small mesh in `pass.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoverKind {
    Grass = 0,
    DryGrass = 1,
    Flower = 2,
}

pub const KIND_COUNT: usize = 3;

/// What grows on a ground texture: (kind, how many per square metre where the texture is 100 %).
pub fn cover_for(ground: u8) -> &'static [(CoverKind, f32)] {
    match ground {
        GRASS => &[(CoverKind::Grass, 1.6), (CoverKind::Flower, 0.06)],
        DIRT => &[(CoverKind::DryGrass, 0.4)],
        _ => &[],
    }
}

/// One plant, in tile space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoverInstance {
    pub kind: CoverKind,
    pub position: Vec3,
    pub yaw: f32,
    pub scale: f32,
}

/// Candidate points per metre along each axis: up to 2 × 2 = 4 plants per square metre.
const CANDIDATES_PER_METRE: usize = 2;

/// All plants of one chunk. The same tile, chunk and seed always give the same plants.
pub fn generate_chunk(
    tile: &TerrainTile,
    coord: TileCoord,
    cx: usize,
    cz: usize,
    seed: u32,
) -> Vec<CoverInstance> {
    let n = (CHUNK_SIZE as usize) * CANDIDATES_PER_METRE;
    let step = CHUNK_SIZE / n as f32;
    // World-unique grid numbers, so no two chunks repeat the same pattern.
    let per_tile = (n * CHUNKS_PER_TILE) as i32;
    let (gx0, gz0) = (
        coord.x * per_tile + (cx * n) as i32,
        coord.z * per_tile + (cz * n) as i32,
    );
    let candidates_per_m2 = (CANDIDATES_PER_METRE * CANDIDATES_PER_METRE) as f32;

    // The chunk's ground textures, each once (two slots can hold the same texture).
    let mut grounds = tile.layers[TerrainTile::chunk_index(cx, cz)].ids.to_vec();
    grounds.sort();
    grounds.dedup();

    let mut out = Vec::new();
    for iz in 0..n {
        for ix in 0..n {
            let (gx, gz) = (gx0 + ix as i32, gz0 + iz as i32);
            let r = |k: u32| random01(gx, gz, seed.wrapping_add(k));
            let x = cx as f32 * CHUNK_SIZE + (ix as f32 + r(1)) * step;
            let z = cz as f32 * CHUNK_SIZE + (iz as f32 + r(2)) * step;
            // Nothing grows in holes, or under water.
            if tile.is_hole(x, z) {
                continue;
            }
            if tile
                .water_at(x, z)
                .is_some_and(|level| level > tile.heights.sample(x, z))
            {
                continue;
            }
            // Each kind that grows here claims a slice of [0, 1), as big as its share.
            // A random number picks one of them, or none.
            let pick = r(3);
            let mut threshold = 0.0;
            'kinds: for &ground in &grounds {
                let weight = tile.ground_weight(x, z, ground);
                for &(kind, density) in cover_for(ground) {
                    threshold += density * weight / candidates_per_m2;
                    if pick < threshold {
                        out.push(CoverInstance {
                            kind,
                            position: Vec3::new(x, tile.heights.sample(x, z), z),
                            yaw: r(4) * std::f32::consts::TAU,
                            scale: 0.7 + r(5) * 0.6,
                        });
                        break 'kinds;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::textures::ROCK;

    const HOME: TileCoord = TileCoord { x: 0, z: 0 };

    #[test]
    fn grass_grows_on_grass_at_about_the_set_density() {
        let tile = TerrainTile::flat(); // all grass
        let plants = generate_chunk(&tile, HOME, 3, 4, 1);
        let grass = plants.iter().filter(|p| p.kind == CoverKind::Grass).count() as f32;
        let expected = 1.6 * CHUNK_SIZE * CHUNK_SIZE;
        assert!(
            (grass - expected).abs() < expected * 0.15,
            "{grass} vs {expected}"
        );
        assert!(plants.iter().any(|p| p.kind == CoverKind::Flower));
    }

    #[test]
    fn nothing_grows_on_rock() {
        let mut tile = TerrainTile::flat();
        for layers in &mut tile.layers {
            layers.ids = [ROCK; 4];
        }
        assert!(generate_chunk(&tile, HOME, 0, 0, 1).is_empty());
    }

    #[test]
    fn plants_stay_inside_their_chunk_and_on_the_ground() {
        let tile = TerrainTile::generate(1, HOME);
        let plants = generate_chunk(&tile, HOME, 5, 6, 1);
        for p in &plants {
            assert!((80.0..96.0).contains(&p.position.x) && (96.0..112.0).contains(&p.position.z));
            assert!((p.position.y - tile.heights.sample(p.position.x, p.position.z)).abs() < 1e-4);
        }
        assert_eq!(plants, generate_chunk(&tile, HOME, 5, 6, 1), "repeatable");
    }
}
