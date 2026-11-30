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

use std::fmt;
use std::io::{self, Read, Write};

use super::TileCoord;
use super::consts::{CHUNKS_PER_TILE, TILE_VERTS, VERTEX_SPACING, WEIGHT_RES};
use crate::terrain::heightmap::Heightmap;
use crate::terrain::layers::ChunkLayers;
use crate::terrain::tile::TerrainTile;

const MAGIC: &[u8; 4] = b"TSTL";
/// Change this when the layout changes, and keep code to read the old versions.
pub const VERSION: u32 = 1;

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
    Ok(())
}

pub fn read_tile(input: &mut impl Read) -> Result<(TileCoord, TerrainTile), TileFileError> {
    let mut magic = [0; 4];
    input.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(TileFileError::NotATileFile);
    }
    let version = read_u32(input)?;
    if version != VERSION {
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

    let heights = Heightmap {
        size,
        spacing: VERTEX_SPACING,
        heights,
    };
    Ok((
        coord,
        TerrainTile {
            heights,
            layers,
            objects: Vec::new(),
        },
    ))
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
        tile
    }

    #[test]
    fn round_trip() {
        let tile = sample_tile();
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: -2, z: 5 }, &tile).unwrap();

        let (coord, loaded) = read_tile(&mut bytes.as_slice()).unwrap();
        assert_eq!(coord, TileCoord { x: -2, z: 5 });
        assert_eq!(loaded.heights.heights, tile.heights.heights);
        assert_eq!(loaded.layers, tile.layers);
    }

    #[test]
    fn file_size_matches_the_layout() {
        let mut bytes = Vec::new();
        write_tile(&mut bytes, TileCoord { x: 0, z: 0 }, &sample_tile()).unwrap();
        let header = 4 + 4 + 8 + 4;
        let heights = 257 * 257 * 4;
        let chunks = 4 + 256 * (4 + 64 * 64 * 4);
        assert_eq!(bytes.len(), header + heights + chunks);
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
