//! Level of detail for chunks: fewer triangles far away, and skirts to hide the cracks.

use std::ops::Range;

use super::mesh::TerrainVertex;
use crate::world::consts::{CHUNK_CELLS, CHUNK_VERTS, HOLE_CELLS};

/// LOD 0 uses every vertex; each level after that uses every second one of the level before.
/// Steps 1, 2, 4, 8, 16: a chunk at LOD 4 is two triangles.
pub const LOD_LEVELS: usize = 5;

/// Vertices in a chunk's vertex buffer: the 17 × 17 grid, then 4 × 17 skirt vertices.
pub const GRID_VERTS: u32 = (CHUNK_VERTS * CHUNK_VERTS) as u32;
pub const CHUNK_BUFFER_VERTS: usize = CHUNK_VERTS * CHUNK_VERTS + 4 * CHUNK_VERTS;

/// The chunk's four edges, in the order their skirt vertices are stored.
#[derive(Clone, Copy)]
enum Edge {
    North, // z = 0
    South, // z = last
    West,  // x = 0
    East,  // x = last
}

const EDGES: [Edge; 4] = [Edge::North, Edge::South, Edge::West, Edge::East];

impl Edge {
    /// Grid vertex number `p` (0..=16) along this edge.
    fn grid_vertex(self, p: u32) -> u32 {
        let (n, last) = (CHUNK_VERTS as u32, CHUNK_CELLS as u32);
        match self {
            Edge::North => p,
            Edge::South => last * n + p,
            Edge::West => p * n,
            Edge::East => p * n + last,
        }
    }

    /// Skirt vertex below grid vertex `p` of this edge.
    fn skirt_vertex(self, p: u32) -> u32 {
        GRID_VERTS + self as u32 * CHUNK_VERTS as u32 + p
    }

    /// Whether the triangle order must be swapped so the skirt faces out of the chunk.
    fn flip(self) -> bool {
        matches!(self, Edge::South | Edge::West)
    }
}

/// Add the skirt: a copy of each edge vertex, moved down. Between two chunks at different LODs
/// the surface does not meet exactly; the skirt hangs down into the gap and fills it.
/// `vertices` is the 17 × 17 grid from `mesh::chunk_vertices`.
pub fn add_skirts(vertices: &mut Vec<TerrainVertex>) {
    let (low, high) = vertices.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| {
        (lo.min(v.position[1]), hi.max(v.position[1]))
    });
    // The gap can be up to the chunk's height range; go a little further.
    let depth = 1.0 + (high - low);
    for edge in EDGES {
        for p in 0..CHUNK_VERTS as u32 {
            let mut v = vertices[edge.grid_vertex(p) as usize];
            v.position[1] -= depth;
            vertices.push(v);
        }
    }
}

/// Indices for one LOD level: the grid with `step` spacing, then the skirt quads.
pub fn lod_indices(level: usize) -> Vec<u32> {
    lod_indices_with_holes(level, 0)
}

/// Is there a hole at grid position (x, z) of a chunk (0..16, in vertex units)?
fn hole_at(holes: u64, x: u32, z: u32) -> bool {
    let cell = (CHUNK_CELLS / HOLE_CELLS) as u32; // 2 vertices per hole cell
    let (hx, hz) = (
        (x / cell).min(HOLE_CELLS as u32 - 1),
        (z / cell).min(HOLE_CELLS as u32 - 1),
    );
    holes & (1 << (hz * HOLE_CELLS as u32 + hx)) != 0
}

/// Like `lod_indices`, but leave out the quads over holes. A quad is left out if the hole cell
/// at its centre is a hole: exact at LOD 0 and 1 (quads of 1 and 2 m); at coarser levels, a far
/// hole may come out a little bigger or smaller. Skirt pieces next to a hole are left out too,
/// or you would see a wall inside the hole.
pub fn lod_indices_with_holes(level: usize, holes: u64) -> Vec<u32> {
    let step = 1u32 << level;
    let n = CHUNK_VERTS as u32;
    let last = CHUNK_CELLS as u32;
    let mut out = Vec::new();
    for z in (0..last).step_by(step as usize) {
        for x in (0..last).step_by(step as usize) {
            if hole_at(holes, x + step / 2, z + step / 2) {
                continue;
            }
            let i = z * n + x; // top-left of the cell
            let (right, down) = (i + step, i + step * n);
            out.extend_from_slice(&[i, down, right]);
            out.extend_from_slice(&[right, down, down + step]);
        }
    }
    for edge in EDGES {
        for p in (0..last).step_by(step as usize) {
            // The hole cell just inside the chunk at this piece of edge.
            let mid = p + step / 2;
            let (hx, hz) = match edge {
                Edge::North => (mid, 0),
                Edge::South => (mid, last - 1),
                Edge::West => (0, mid),
                Edge::East => (last - 1, mid),
            };
            if hole_at(holes, hx, hz) {
                continue;
            }
            let (a, b) = (edge.grid_vertex(p), edge.grid_vertex(p + step));
            let (a_low, b_low) = (edge.skirt_vertex(p), edge.skirt_vertex(p + step));
            if edge.flip() {
                out.extend_from_slice(&[a, a_low, b, b, a_low, b_low]);
            } else {
                out.extend_from_slice(&[a, b, a_low, b, b_low, a_low]);
            }
        }
    }
    out
}

/// All LOD levels in one index buffer, and where each level is in it.
pub fn all_lod_indices() -> (Vec<u32>, [Range<u32>; LOD_LEVELS]) {
    all_lod_indices_with_holes(0)
}

/// The same for a chunk with holes.
pub fn all_lod_indices_with_holes(holes: u64) -> (Vec<u32>, [Range<u32>; LOD_LEVELS]) {
    let mut all = Vec::new();
    let ranges = std::array::from_fn(|level| {
        let start = all.len() as u32;
        all.extend(lod_indices_with_holes(level, holes));
        start..all.len() as u32
    });
    (all, ranges)
}

/// Which level to draw a chunk with, from its distance to the camera:
/// under 128 m LOD 0, under 256 m LOD 1, then doubling.
pub fn select_lod(distance: f32) -> usize {
    let level = (distance / 64.0).max(1.0).log2().floor() as usize;
    level.min(LOD_LEVELS - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::heightmap::Heightmap;
    use crate::terrain::mesh::chunk_vertices;
    use glam::Vec3;

    fn chunk() -> Vec<TerrainVertex> {
        // A bumpy chunk, so the skirt has some depth.
        let map = Heightmap::from_fn(CHUNK_VERTS, 1.0, |x, z| (x * 0.7).sin() * 3.0 + z * 0.2);
        let mut v = chunk_vertices(|x, z| map.get(x, z), 1.0, 0, 0);
        add_skirts(&mut v);
        v
    }

    #[test]
    fn triangle_counts_per_level() {
        // Grid: (16 / step)² cells × 2 triangles. Skirts: 4 edges × (16 / step) quads × 2.
        for level in 0..LOD_LEVELS {
            let cells = 16 >> level;
            let triangles = cells * cells * 2 + 4 * cells * 2;
            assert_eq!(lod_indices(level).len(), triangles * 3, "level {level}");
        }
    }

    #[test]
    fn grid_faces_up_and_skirts_face_out() {
        let verts = chunk();
        assert_eq!(verts.len(), CHUNK_BUFFER_VERTS);
        let centre = Vec3::new(8.0, 0.0, 8.0);
        for level in 0..LOD_LEVELS {
            for tri in lod_indices(level).chunks(3) {
                let [a, b, c] =
                    [tri[0], tri[1], tri[2]].map(|i| Vec3::from(verts[i as usize].position));
                let normal = (b - a).cross(c - a);
                if tri.iter().all(|&i| i < GRID_VERTS) {
                    assert!(normal.y > 0.0, "grid triangle faces down at level {level}");
                } else {
                    // Skirt: faces away from the chunk centre, horizontally.
                    let out = ((a + b + c) / 3.0 - centre) * Vec3::new(1.0, 0.0, 1.0);
                    assert!(
                        normal.dot(out) > 0.0,
                        "skirt triangle {tri:?} faces in at level {level}"
                    );
                }
            }
        }
    }

    #[test]
    fn skirts_hang_below_the_edge() {
        let verts = chunk();
        for edge in EDGES {
            for p in 0..CHUNK_VERTS as u32 {
                let top = verts[edge.grid_vertex(p) as usize].position;
                let low = verts[edge.skirt_vertex(p) as usize].position;
                assert_eq!((top[0], top[2]), (low[0], low[2]));
                assert!(low[1] < top[1] - 1.0);
            }
        }
    }

    #[test]
    fn holes_remove_their_quads() {
        // Hole cell (0, 0): the 2 × 2 m in the north-west corner.
        let full = lod_indices(0).len() / 3;
        let holed = lod_indices_with_holes(0, 1).len() / 3;
        // 4 grid quads (8 triangles), and the skirt pieces along both edges at that cell:
        // 2 north + 2 west, 2 triangles each.
        assert_eq!(full - holed, 8 + 8);
        // Every hole: no grid at all, and no skirts.
        assert!(lod_indices_with_holes(0, u64::MAX).is_empty());
    }

    #[test]
    fn lod_by_distance() {
        assert_eq!(select_lod(10.0), 0);
        assert_eq!(select_lod(127.0), 0);
        assert_eq!(select_lod(130.0), 1);
        assert_eq!(select_lod(300.0), 2);
        assert_eq!(select_lod(5000.0), LOD_LEVELS - 1);
    }

    #[test]
    fn ranges_cover_the_whole_buffer() {
        let (all, ranges) = all_lod_indices();
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges[LOD_LEVELS - 1].end as usize, all.len());
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
    }
}
