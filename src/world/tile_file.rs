//! The binary tile file: heights and texture layers of one tile.
//!
//! Layout (all numbers little-endian):
//!
//! | bytes            | what                                              |
//! |------------------|---------------------------------------------------|
//! | 4                | magic "TSTL"                                      |
//! | 4                | format version (u32)                              |
//! | 4 + 4            | tile x, tile z (i32)                              |
//! | 4                | vertices per side (u32), must be TILE_VERTS       |
//! | 4 × verts²       | heights (f32), row by row                         |
//! | 4                | chunk count (u32), must be CHUNKS_PER_TILE²       |
//! | per chunk:       |                                                   |
//! |   4              |   layer ids (u8 × 4)                              |
//! |   4 × 64 × 64    |   weights (u8 × 4 per texel), row by row          |
//! | 4                | object count (u32)              (version 2 and up) |
//! | per object:      |                                                   |
//! |   2 + n          |   model name: length (u16), then UTF-8 bytes      |
//! |   4 × 5          |   x, y, z (tile space), yaw, scale (f32)          |
//! | 256              | zone id of each chunk (u8)      (version 3 and up) |
//! | 256 × 5          | water: has water (u8 0/1), height (f32)  (v4 up) |
//! | 256 × 8          | hole mask of each chunk (u64)   (version 5 and up) |

use std::fmt;
use std::io::{self, Read, Write};

use super::TileCoord;
use super::consts::{CHUNKS_PER_TILE, TILE_VERTS, VERTEX_SPACING, WEIGHT_RES};
use crate::objects::ObjectInstance;
use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::tile::TerrainTile;

const MAGIC: &[u8; 4] = b"TSTL";
/// Change this when the layout changes, and keep code to read the old versions.
/// Version 1: heights and layers. Version 2: adds objects. Version 3: adds zones.
/// Version 4: adds water. Version 5: adds holes.
pub const VERSION: u32 = 5;

/// What `read_tile` found.
pub struct TileFile {
    pub coord: TileCoord,
    pub tile: TerrainTile,
    /// The file's format version. Version 1 files have no objects.
    pub version: u32,
}

/// Everything that can go wrong when reading a tile file.
#[derive(Debug)]
pub enum TileFileError {
    Io(io::Error),
    NotATileFile,
    UnsupportedVersion(u32),
    WrongSize {
        what: &'static str,
        expected: usize,
        found: usize,
    },
}

impl fmt::Display for TileFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "i/o error: {e}"),
            Self::NotATileFile => write!(f, "not a tile file (bad magic number)"),
            Self::UnsupportedVersion(v) => write!(f, "tile file version {v} is not supported"),
            Self::WrongSize {
                what,
                expected,
                found,
            } => {
                write!(f, "{what}: expected {expected}, found {found}")
            }
        }
    }
}

impl std::error::Error for TileFileError {}

/// Lets `?` turn an `io::Error` into a `TileFileError`.
impl From<io::Error> for TileFileError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

pub fn write_tile(out: &mut impl Write, coord: TileCoord, tile: &TerrainTile) -> io::Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&coord.x.to_le_bytes())?;
    out.write_all(&coord.z.to_le_bytes())?;
    out.write_all(&(tile.heights.size as u32).to_le_bytes())?;
    for h in &tile.heights.heights {
        out.write_all(&h.to_le_bytes())?;
    }
    out.write_all(&(tile.layers.len() as u32).to_le_bytes())?;
    for chunk in &tile.layers {
        out.write_all(&chunk.ids)?;
        for texel in &chunk.weights {
            out.write_all(texel)?;
        }
    }
    out.write_all(&(tile.objects.len() as u32).to_le_bytes())?;
    for object in &tile.objects {
        let name = object.model.as_bytes();
        let len = u16::try_from(name.len()).map_err(|_| io::Error::other("model name too long"))?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(name)?;
        for v in [
            object.position[0],
            object.position[1],
            object.position[2],
            object.yaw,
            object.scale,
        ] {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.write_all(&tile.zones)?;
    for water in &tile.water {
        out.write_all(&[water.is_some() as u8])?;
        out.write_all(&water.unwrap_or(0.0).to_le_bytes())?;
    }
    for holes in &tile.holes {
        out.write_all(&holes.to_le_bytes())?;
    }
    Ok(())
}

pub fn read_tile(input: &mut impl Read) -> Result<TileFile, TileFileError> {
    let mut magic = [0; 4];
    input.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(TileFileError::NotATileFile);
    }
    let version = read_u32(input)?;
    if !(1..=VERSION).contains(&version) {
        return Err(TileFileError::UnsupportedVersion(version));
    }
    let coord = TileCoord {
        x: read_i32(input)?,
        z: read_i32(input)?,
    };

    let size = read_u32(input)? as usize;
    expect_size("vertices per side", TILE_VERTS, size)?;
    let mut bytes = vec![0; size * size * 4];
    input.read_exact(&mut bytes)?;
    // as_chunks views the bytes as an array of [u8; 4] (plus a remainder, here empty).
    let (words, _) = bytes.as_chunks::<4>();
    let heights = words.iter().map(|&b| f32::from_le_bytes(b)).collect();

    let chunk_count = read_u32(input)? as usize;
    expect_size(
        "chunk count",
        CHUNKS_PER_TILE * CHUNKS_PER_TILE,
        chunk_count,
    )?;
    let mut layers = Vec::with_capacity(chunk_count);
    for _ in 0..chunk_count {
        let mut ids = [0; 4];
        input.read_exact(&mut ids)?;
        let mut bytes = vec![0; WEIGHT_RES * WEIGHT_RES * 4];
        input.read_exact(&mut bytes)?;
        let weights = bytes.as_chunks::<4>().0.to_vec();
        layers.push(ChunkLayers { ids, weights });
    }

    // Version 2 added objects. Older files simply have none.
    let mut objects = Vec::new();
    if version >= 2 {
        let count = read_u32(input)? as usize;
        // Do not trust the count for the allocation: a broken file could say "4 billion".
        objects.reserve(count.min(100_000));
        for _ in 0..count {
            let mut len = [0; 2];
            input.read_exact(&mut len)?;
            let mut name = vec![0; u16::from_le_bytes(len) as usize];
            input.read_exact(&mut name)?;
            let model = String::from_utf8(name)
                .map_err(|_| TileFileError::Io(io::Error::other("model name is not UTF-8")))?;
            let mut v = [0.0; 5];
            for value in &mut v {
                *value = f32::from_le_bytes(read_u32(input)?.to_le_bytes());
            }
            objects.push(ObjectInstance {
                model,
                position: [v[0], v[1], v[2]],
                yaw: v[3],
                scale: v[4],
            });
        }
    }

    // Version 3 added a zone id per chunk. Older files are all zone 0.
    let mut zones = vec![0; chunk_count];
    if version >= 3 {
        input.read_exact(&mut zones)?;
    }
    // Version 4 added water. Older files have none.
    let mut water = vec![None; chunk_count];
    if version >= 4 {
        for level in &mut water {
            let mut has = [0; 1];
            input.read_exact(&mut has)?;
            let height = f32::from_le_bytes(read_u32(input)?.to_le_bytes());
            *level = (has[0] != 0).then_some(height);
        }
    }
    // Version 5 added holes. Older files have none.
    let mut holes = vec![0; chunk_count];
    if version >= 5 {
        for mask in &mut holes {
            let mut b = [0; 8];
            input.read_exact(&mut b)?;
            *mask = u64::from_le_bytes(b);
        }
    }

    let heights = Heightmap {
        size,
        spacing: VERTEX_SPACING,
        heights,
    };
    Ok(TileFile {
        coord,
        tile: TerrainTile {
            heights,
            layers,
            objects,
            zones,
            water,
            holes,
        },
        version,
    })
}

fn read_u32(input: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    input.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32(input: &mut impl Read) -> io::Result<i32> {
    Ok(read_u32(input)? as i32)
}

fn expect_size(what: &'static str, expected: usize, found: usize) -> Result<(), TileFileError> {
    if expected == found {
        Ok(())
    } else {
        Err(TileFileError::WrongSize {
            what,
            expected,
            found,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tile() -> TerrainTile {
        let mut tile = TerrainTile::flat();
        tile.heights.set(3, 4, 12.5);
        tile.heights.set(256, 256, -3.0);
        tile.layers[7].ids = [1, 2, 3, 4];
        tile.layers[7].weights[100] = [10, 20, 30, 195];
        tile.zones[40] = 2;
        tile.water[41] = Some(-1.5);
        tile.holes[42] = 0x8000_0000_0000_0001;
        tile.objects.push(ObjectInstance {
            model: "tree_pine".into(),
            position: [1.0, 2.0, 3.0],
            yaw: 0.5,
            scale: 1.25,
        });
        tile
    }

    /// The version 1 layout, as chapter 10 wrote it, to test that old files still load.
    fn write_version_1(tile: &TerrainTile) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: 0, z: 0 }, tile).unwrap();
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        // Version 1 ends after the layers: drop the object and zone blocks.
        let object_bytes = 4 + tile
            .objects
            .iter()
            .map(|o| 2 + o.model.len() + 20)
            .sum::<usize>();
        let later = tile.zones.len() + tile.water.len() * 5 + tile.holes.len() * 8;
        bytes.truncate(bytes.len() - object_bytes - later);
        bytes
    }

    #[test]
    fn round_trip() {
        let tile = sample_tile();
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: -2, z: 5 }, &tile).unwrap();

        let file = read_tile(&mut bytes.as_slice()).unwrap();
        assert_eq!(file.coord, TileCoord { x: -2, z: 5 });
        assert_eq!(file.version, VERSION);
        assert_eq!(file.tile.heights.heights, tile.heights.heights);
        assert_eq!(file.tile.layers, tile.layers);
        assert_eq!(file.tile.objects, tile.objects);
        assert_eq!(file.tile.zones, tile.zones);
        assert_eq!(file.tile.water, tile.water);
        assert_eq!(file.tile.holes, tile.holes);
    }

    #[test]
    fn version_1_files_still_load() {
        let tile = sample_tile();
        let file = read_tile(&mut write_version_1(&tile).as_slice()).unwrap();
        assert_eq!(file.version, 1);
        assert_eq!(file.tile.heights.heights, tile.heights.heights);
        assert!(file.tile.objects.is_empty());
        assert!(file.tile.zones.iter().all(|&z| z == 0));
    }

    #[test]
    fn file_size_matches_the_layout() {
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: 0, z: 0 }, &sample_tile()).unwrap();
        let header = 4 + 4 + 8 + 4;
        let heights = 257 * 257 * 4;
        let chunks = 4 + 256 * (4 + 64 * 64 * 4);
        let objects = 4 + (2 + "tree_pine".len() + 5 * 4);
        let zones = 256;
        let water = 256 * 5;
        let holes = 256 * 8;
        assert_eq!(
            bytes.len(),
            header + heights + chunks + objects + zones + water + holes
        );
    }

    #[test]
    fn rejects_other_files() {
        let Err(err) = read_tile(&mut &b"PNG!and some more bytes"[..]) else {
            panic!("a PNG header must not load");
        };
        assert!(matches!(err, TileFileError::NotATileFile), "{err}");
    }

    #[test]
    fn rejects_unknown_versions() {
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: 0, z: 0 }, &sample_tile()).unwrap();
        bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
        let Err(err) = read_tile(&mut bytes.as_slice()) else {
            panic!("version 99 must not load");
        };
        assert!(
            matches!(err, TileFileError::UnsupportedVersion(99)),
            "{err}"
        );
    }

    #[test]
    fn truncated_file_is_an_io_error() {
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: 0, z: 0 }, &sample_tile()).unwrap();
        bytes.truncate(1000);
        let Err(err) = read_tile(&mut bytes.as_slice()) else {
            panic!("a truncated file must not load");
        };
        assert!(
            matches!(err, TileFileError::Io(ref e) if e.kind() == io::ErrorKind::UnexpectedEof)
        );
    }
}
