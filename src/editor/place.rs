//! Object tools: place one object, scatter many with a brush, erase with a brush.

use glam::Vec3;
use rand::RngExt;
use rand::rngs::StdRng;

use crate::objects::ObjectInstance;
use crate::world::TileCoord;
use crate::world::tiles::TileMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectTool {
    Place,
    Scatter,
    Erase,
}

impl ObjectTool {
    pub const ALL: [ObjectTool; 3] = [Self::Place, Self::Scatter, Self::Erase];

    pub fn name(self) -> &'static str {
        match self {
            Self::Place => "Place",
            Self::Scatter => "Scatter",
            Self::Erase => "Erase",
        }
    }
}

/// A new object at a world position, with a random turn and size. Returns the tile it went into.
pub fn place(tiles: &mut TileMap, model: &str, at: Vec3, rng: &mut StdRng) -> Option<TileCoord> {
    let coord = TileCoord::at(at.x, at.z);
    let loaded = tiles.tiles.get_mut(&coord)?;
    let (ox, oz) = coord.origin();
    let (x, z) = (at.x - ox, at.z - oz);
    loaded.tile.objects.push(ObjectInstance {
        model: model.to_string(),
        position: [x, loaded.tile.heights.sample(x, z), z],
        yaw: rng.random_range(0.0..std::f32::consts::TAU),
        scale: rng.random_range(0.8..1.3),
    });
    Some(coord)
}

/// Place about `density × area × dt` objects at random points inside the brush circle.
/// `density` is objects per 100 m² per second. Returns the tiles that changed.
pub fn scatter(
    tiles: &mut TileMap,
    model: &str,
    center: Vec3,
    radius: f32,
    density: f32,
    dt: f32,
    rng: &mut StdRng,
) -> Vec<TileCoord> {
    let expected = density * std::f32::consts::PI * radius * radius / 100.0 * dt;
    // Whole objects only: 2.3 expected means 2, plus a 30 % chance of one more.
    let count = expected.floor() as usize + usize::from(rng.random::<f32>() < expected.fract());
    let mut changed = Vec::new();
    for _ in 0..count {
        // A random point in the circle: sqrt makes the points even over the area.
        let angle = rng.random_range(0.0..std::f32::consts::TAU);
        let distance = radius * rng.random::<f32>().sqrt();
        let at = center + Vec3::new(angle.cos(), 0.0, angle.sin()) * distance;
        if let Some(coord) = place(tiles, model, at, rng)
            && !changed.contains(&coord)
        {
            changed.push(coord);
        }
    }
    changed
}

/// Remove every object whose position is inside the brush circle. Returns the tiles that changed.
pub fn erase(tiles: &mut TileMap, center: Vec3, radius: f32) -> Vec<TileCoord> {
    let mut changed = Vec::new();
    for (coord, loaded) in tiles.tiles.iter_mut() {
        let (ox, oz) = coord.origin();
        let before = loaded.tile.objects.len();
        loaded.tile.objects.retain(|o| {
            let (dx, dz) = (ox + o.position[0] - center.x, oz + o.position[2] - center.z);
            dx * dx + dz * dz > radius * radius
        });
        if loaded.tile.objects.len() != before {
            changed.push(*coord);
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::tile::TerrainTile;
    use rand::SeedableRng;

    fn two_tiles() -> TileMap {
        let mut tiles = TileMap::default();
        tiles.insert(TileCoord { x: 0, z: 0 }, TerrainTile::flat());
        tiles.insert(TileCoord { x: 1, z: 0 }, TerrainTile::flat());
        tiles
    }

    fn count(tiles: &TileMap) -> usize {
        tiles.tiles.values().map(|t| t.tile.objects.len()).sum()
    }

    #[test]
    fn place_goes_into_the_right_tile_in_tile_space() {
        let mut tiles = two_tiles();
        let mut rng = StdRng::seed_from_u64(1);
        let coord = place(&mut tiles, "rock", Vec3::new(300.0, 0.0, 10.0), &mut rng).unwrap();
        assert_eq!(coord, TileCoord { x: 1, z: 0 });
        assert_eq!(
            tiles.get(coord).unwrap().objects[0].position,
            [44.0, 0.0, 10.0]
        );
    }

    #[test]
    fn scatter_places_about_the_expected_number() {
        let mut tiles = two_tiles();
        let mut rng = StdRng::seed_from_u64(2);
        // 10 per 100 m² per second, radius 10 m: about 31 per second. Run 10 seconds.
        for _ in 0..100 {
            scatter(
                &mut tiles,
                "rock",
                Vec3::new(100.0, 0.0, 100.0),
                10.0,
                10.0,
                0.1,
                &mut rng,
            );
        }
        let n = count(&tiles);
        assert!((250..380).contains(&n), "{n} objects");
    }

    #[test]
    fn erase_removes_only_inside_the_circle_across_tiles() {
        let mut tiles = two_tiles();
        let mut rng = StdRng::seed_from_u64(3);
        for x in [250.0, 254.0, 258.0, 290.0] {
            place(&mut tiles, "rock", Vec3::new(x, 0.0, 50.0), &mut rng);
        }
        let changed = erase(&mut tiles, Vec3::new(255.0, 0.0, 50.0), 6.0);
        assert_eq!(changed.len(), 2, "both tiles changed");
        assert_eq!(count(&tiles), 1, "only the far one is left");
    }
}
