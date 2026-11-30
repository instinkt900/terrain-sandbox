//! World layout and storage: tile coordinates, the world folder, tile files.

pub mod consts;
pub mod streaming;
pub mod tile_file;
pub mod tiles;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::terrain::heightmap::Heightmap;
use crate::terrain::tile::TerrainTile;
use consts::{HALF_WORLD_TILES, HORIZON_SPACING, TILE_CELLS, TILE_SIZE};

/// Which tile, in the world's tile grid. Tile (x, z) covers world x from `x * TILE_SIZE` to
/// `(x + 1) * TILE_SIZE`, and the same for z.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileCoord {
    pub x: i32,
    pub z: i32,
}

/// Settings for the whole world, saved as `world.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldInfo {
    pub name: String,
    /// Seed for the noise that makes tiles nobody has edited yet.
    pub seed: u32,
}

/// A world on disk:
///
/// ```text
/// <dir>/world.ron
/// <dir>/tiles/tile_<x>_<z>.bin
/// ```
#[derive(Clone)]
pub struct World {
    pub dir: PathBuf,
    pub info: WorldInfo,
}

impl World {
    /// The default world folder, inside the project.
    pub fn default_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("worlds/default")
    }

    /// Open a world folder, or make a new world there if it has no `world.ron`.
    pub fn open_or_create(dir: &Path) -> anyhow::Result<Self> {
        let info_path = dir.join("world.ron");
        let info = if info_path.exists() {
            let text = fs::read_to_string(&info_path)?;
            ron::from_str(&text).with_context(|| format!("reading {}", info_path.display()))?
        } else {
            let info = WorldInfo {
                name: "default".into(),
                seed: 1,
            };
            fs::create_dir_all(dir.join("tiles"))?;
            let text = ron::ser::to_string_pretty(&info, Default::default())?;
            fs::write(&info_path, text)?;
            log::info!("made a new world in {}", dir.display());
            info
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            info,
        })
    }

    pub fn tile_path(&self, coord: TileCoord) -> PathBuf {
        self.dir
            .join("tiles")
            .join(format!("tile_{}_{}.bin", coord.x, coord.z))
    }

    /// Load a saved tile, or make it from noise if it was never saved. New tiles, and tiles saved
    /// before objects were saved (file version 1), get objects scattered on them.
    pub fn load_tile(&self, coord: TileCoord) -> anyhow::Result<TerrainTile> {
        let path = self.tile_path(coord);
        let (mut tile, has_objects) = if path.exists() {
            let file = self.read_tile_file(coord)?;
            (file.tile, file.version >= 2)
        } else {
            (TerrainTile::generate(self.info.seed, coord), false)
        };
        if !has_objects {
            crate::objects::scatter::scatter(&mut tile, coord, self.info.seed);
        }
        Ok(tile)
    }

    fn read_tile_file(&self, coord: TileCoord) -> anyhow::Result<tile_file::TileFile> {
        let path = self.tile_path(coord);
        let mut file = std::io::BufReader::new(fs::File::open(&path)?);
        let tile = tile_file::read_tile(&mut file)
            .with_context(|| format!("reading {}", path.display()))?;
        anyhow::ensure!(
            tile.coord == coord,
            "{} holds tile {:?}",
            path.display(),
            tile.coord
        );
        Ok(tile)
    }

    /// Heights for the horizon mesh: one every HORIZON_SPACING metres over the whole world square,
    /// row by row. Saved tiles give their real heights; the rest come from the noise.
    pub fn horizon_heights(&self) -> anyhow::Result<Vec<f32>> {
        let per_tile = (TILE_SIZE / HORIZON_SPACING) as usize;
        let size = 2 * HALF_WORLD_TILES as usize * per_tile + 1;
        let start = -(HALF_WORLD_TILES as f32) * TILE_SIZE;
        let mut heights: Vec<f32> = (0..size * size)
            .map(|i| {
                let (x, z) = ((i % size) as f32, (i / size) as f32);
                let (wx, wz) = (start + x * HORIZON_SPACING, start + z * HORIZON_SPACING);
                crate::terrain::noise::terrain_height(wx, wz, self.info.seed)
            })
            .collect();
        // Saved tiles may be edited: use their heights.
        for entry in fs::read_dir(self.dir.join("tiles"))? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            let Some(coord) = parse_tile_name(&name) else {
                continue;
            };
            if coord.x.abs() >= HALF_WORLD_TILES || coord.z.abs() >= HALF_WORLD_TILES {
                continue;
            }
            let tile = self.load_tile(coord)?;
            write_horizon_patch(&mut heights, size, coord, &tile.heights);
        }
        Ok(heights)
    }

    /// Save a tile. Writes a temporary file first and then renames it, so a crash while saving
    /// never leaves a half-written tile behind.
    pub fn save_tile(&self, coord: TileCoord, tile: &TerrainTile) -> anyhow::Result<()> {
        let path = self.tile_path(coord);
        let temp = path.with_extension("bin.tmp");
        {
            let mut file = std::io::BufWriter::new(fs::File::create(&temp)?);
            tile_file::write_tile(&mut file, coord, tile)?;
            std::io::Write::flush(&mut file)?;
        }
        fs::rename(&temp, &path)?;
        log::info!("saved {}", path.display());
        Ok(())
    }
}

/// "tile_3_-2.bin" -> (3, -2).
fn parse_tile_name(name: &str) -> Option<TileCoord> {
    let rest = name.strip_prefix("tile_")?.strip_suffix(".bin")?;
    let (x, z) = rest.split_once('_')?;
    Some(TileCoord {
        x: x.parse().ok()?,
        z: z.parse().ok()?,
    })
}

/// Copy one tile's heights, every HORIZON_SPACING metres, into the horizon height grid.
pub fn write_horizon_patch(heights: &mut [f32], size: usize, coord: TileCoord, tile: &Heightmap) {
    let per_tile = (TILE_SIZE / HORIZON_SPACING) as usize;
    let stride = (TILE_CELLS / per_tile) as isize; // tile vertices between horizon vertices
    let gx = ((coord.x + HALF_WORLD_TILES) as usize) * per_tile;
    let gz = ((coord.z + HALF_WORLD_TILES) as usize) * per_tile;
    for z in 0..=per_tile {
        for x in 0..=per_tile {
            let h = tile.get(x as isize * stride, z as isize * stride);
            heights[(gz + z) * size + gx + x] = h;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh, empty folder for one test.
    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "terrain-sandbox-test-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn tile_names_parse() {
        assert_eq!(
            parse_tile_name("tile_3_-2.bin"),
            Some(TileCoord { x: 3, z: -2 })
        );
        assert_eq!(parse_tile_name("tile_3_-2.bin.tmp"), None);
        assert_eq!(parse_tile_name("world.ron"), None);
    }

    #[test]
    fn horizon_uses_saved_tiles() {
        let dir = temp_dir("horizon");
        let world = World::open_or_create(&dir).unwrap();
        let coord = TileCoord { x: 0, z: 0 };
        let mut tile = TerrainTile::generate(world.info.seed, coord);
        tile.heights.set(128, 64, 777.0); // a horizon vertex: 128 and 64 are multiples of 64 m
        world.save_tile(coord, &tile).unwrap();

        let heights = world.horizon_heights().unwrap();
        let size = 2 * 32 * 4 + 1;
        let (x, z) = (32 * 4 + 2, 32 * 4 + 1); // tile (0, 0) starts at grid (128, 128)
        assert_eq!(heights[z * size + x], 777.0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_objects_are_kept_even_when_there_are_none() {
        let dir = temp_dir("objects");
        let world = World::open_or_create(&dir).unwrap();
        let coord = TileCoord { x: 0, z: 0 };
        let mut tile = world.load_tile(coord).unwrap();
        assert!(
            !tile.objects.is_empty(),
            "a new tile gets scattered objects"
        );

        // Erase everything and save: loading must not scatter new ones.
        tile.objects.clear();
        world.save_tile(coord, &tile).unwrap();
        assert!(world.load_tile(coord).unwrap().objects.is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn new_world_writes_its_info() {
        let dir = temp_dir("info");
        let world = World::open_or_create(&dir).unwrap();
        assert!(dir.join("world.ron").exists());
        let again = World::open_or_create(&dir).unwrap();
        assert_eq!(again.info, world.info);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_tiles_load_back_and_unsaved_tiles_are_generated() {
        let dir = temp_dir("tiles");
        let world = World::open_or_create(&dir).unwrap();
        let coord = TileCoord { x: 1, z: -1 };

        let generated = world.load_tile(coord).unwrap();
        let mut edited = TerrainTile::generate(world.info.seed, coord);
        edited.heights.set(10, 10, 500.0);
        assert_ne!(generated.heights.get(10, 10), 500.0);

        world.save_tile(coord, &edited).unwrap();
        let loaded = world.load_tile(coord).unwrap();
        assert_eq!(loaded.heights.get(10, 10), 500.0);
        assert!(!world.tile_path(coord).with_extension("bin.tmp").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
