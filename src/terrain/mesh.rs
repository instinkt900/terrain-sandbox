//! Turn a heightmap into triangles.

use glam::Vec3;

use crate::world::consts::CHUNK_VERTS;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TerrainVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

impl TerrainVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// The vertices of one chunk: `CHUNK_VERTS × CHUNK_VERTS`, starting at height vertex
/// (`x0`, `z0`), in tile space (metres from the tile corner). `height(x, z)` gives the height of
/// any vertex, including one step outside the tile, so normals on tile edges can use the neighbour.
pub fn chunk_vertices(
    height: impl Fn(isize, isize) -> f32,
    spacing: f32,
    x0: usize,
    z0: usize,
) -> Vec<TerrainVertex> {
    let mut out = Vec::with_capacity(CHUNK_VERTS * CHUNK_VERTS);
    for z in z0..z0 + CHUNK_VERTS {
        for x in x0..x0 + CHUNK_VERTS {
            let (xi, zi) = (x as isize, z as isize);
            out.push(TerrainVertex {
                position: [x as f32 * spacing, height(xi, zi), z as f32 * spacing],
                normal: normal(&height, spacing, xi, zi).to_array(),
            });
        }
    }
    out
}

/// Vertices for a whole `size × size` grid, like `chunk_vertices`, for grids that are not
/// chunks (the horizon).
pub fn grid_vertices(
    height: impl Fn(isize, isize) -> f32,
    spacing: f32,
    size: usize,
) -> Vec<TerrainVertex> {
    let mut out = Vec::with_capacity(size * size);
    for z in 0..size as isize {
        for x in 0..size as isize {
            out.push(TerrainVertex {
                position: [x as f32 * spacing, height(x, z), z as f32 * spacing],
                normal: normal(&height, spacing, x, z).to_array(),
            });
        }
    }
    out
}

/// Surface normal at a vertex, from its four neighbours (central differences).
pub fn normal(height: &impl Fn(isize, isize) -> f32, spacing: f32, x: isize, z: isize) -> Vec3 {
    let dx = height(x + 1, z) - height(x - 1, z);
    let dz = height(x, z + 1) - height(x, z - 1);
    Vec3::new(-dx, 2.0 * spacing, -dz).normalize()
}

/// Indices for a grid of `n × n` vertices: two triangles per cell,
/// counter-clockwise when seen from above (+Y), so back-face culling keeps the top side.
pub fn grid_indices(n: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    for z in 0..n - 1 {
        for x in 0..n - 1 {
            let i = z * n + x; // top-left of the cell
            out.extend_from_slice(&[i, i + n, i + 1]);
            out.extend_from_slice(&[i + 1, i + n, i + n + 1]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::heightmap::Heightmap;

    #[test]
    fn index_count() {
        // 4×4 vertices = 3×3 cells = 18 triangles.
        assert_eq!(grid_indices(4).len(), 3 * 3 * 6);
    }

    #[test]
    fn triangles_face_up() {
        let map = Heightmap::flat(CHUNK_VERTS, 2.0);
        let verts = chunk_vertices(|x, z| map.get(x, z), map.spacing, 0, 0);
        for tri in grid_indices(CHUNK_VERTS as u32).chunks(3) {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| Vec3::from(verts[i as usize].position));
            let normal = (b - a).cross(c - a);
            assert!(normal.y > 0.0, "triangle {tri:?} faces down");
        }
    }

    #[test]
    fn chunk_vertices_sit_on_the_grid() {
        let map = Heightmap::from_fn(40, 2.0, |x, z| x + z);
        let verts = chunk_vertices(|x, z| map.get(x, z), map.spacing, 16, 0);
        assert_eq!(verts.len(), CHUNK_VERTS * CHUNK_VERTS);
        // First vertex is height vertex (16, 0); the second row starts at (16, 1).
        assert_eq!(verts[0].position, [32.0, 32.0, 0.0]);
        assert_eq!(verts[CHUNK_VERTS].position, [32.0, 34.0, 2.0]);
    }
}
