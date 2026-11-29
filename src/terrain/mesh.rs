//! Turn a heightmap into triangles.

use super::heightmap::Heightmap;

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

/// One vertex per heightmap sample, at its world position.
pub fn vertices(map: &Heightmap) -> Vec<TerrainVertex> {
    let mut out = Vec::with_capacity(map.size * map.size);
    for z in 0..map.size {
        for x in 0..map.size {
            let (xi, zi) = (x as isize, z as isize);
            out.push(TerrainVertex {
                position: [
                    x as f32 * map.spacing,
                    map.get(xi, zi),
                    z as f32 * map.spacing,
                ],
                normal: map.normal(xi, zi).to_array(),
            });
        }
    }
    out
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
    use glam::Vec3;

    #[test]
    fn index_count() {
        // 4×4 vertices = 3×3 cells = 18 triangles.
        assert_eq!(grid_indices(4).len(), 3 * 3 * 6);
    }

    #[test]
    fn triangles_face_up() {
        let map = Heightmap::flat(4, 2.0);
        let verts = vertices(&map);
        for tri in grid_indices(4).chunks(3) {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| Vec3::from(verts[i as usize].position));
            let normal = (b - a).cross(c - a);
            assert!(normal.y > 0.0, "triangle {tri:?} faces down");
        }
    }

    #[test]
    fn vertices_sit_on_the_grid() {
        let map = Heightmap::from_fn(3, 2.0, |x, z| x + z);
        let verts = vertices(&map);
        assert_eq!(verts.len(), 9);
        assert_eq!(verts[5].position, [4.0, 6.0, 2.0]); // x = 2, z = 1
    }
}
