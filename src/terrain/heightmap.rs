//! A square grid of heights with a fixed spacing.

use glam::Vec3;

#[derive(Clone, Debug)]
pub struct Heightmap {
    /// Vertices per side.
    pub size: usize,
    /// Metres between neighbouring vertices.
    pub spacing: f32,
    /// `size * size` heights, row by row (z rows, x columns).
    pub heights: Vec<f32>,
}

impl Heightmap {
    pub fn flat(size: usize, spacing: f32) -> Self {
        Self {
            size,
            spacing,
            heights: vec![0.0; size * size],
        }
    }

    /// Fill from a function of the world position (x, z) of each vertex.
    pub fn from_fn(size: usize, spacing: f32, f: impl Fn(f32, f32) -> f32) -> Self {
        let mut heights = Vec::with_capacity(size * size);
        for z in 0..size {
            for x in 0..size {
                heights.push(f(x as f32 * spacing, z as f32 * spacing));
            }
        }
        Self {
            size,
            spacing,
            heights,
        }
    }

    /// Height at a vertex. Coordinates outside the grid are clamped to the edge.
    pub fn get(&self, x: isize, z: isize) -> f32 {
        let max = self.size as isize - 1;
        let (x, z) = (x.clamp(0, max) as usize, z.clamp(0, max) as usize);
        self.heights[z * self.size + x]
    }

    pub fn set(&mut self, x: usize, z: usize, height: f32) {
        self.heights[z * self.size + x] = height;
    }

    /// Height between vertices, by bilinear interpolation. `x`, `z` in metres from the grid origin.
    pub fn sample(&self, x: f32, z: f32) -> f32 {
        let (gx, gz) = (x / self.spacing, z / self.spacing);
        let (x0, z0) = (gx.floor(), gz.floor());
        let (tx, tz) = (gx - x0, gz - z0);
        let (ix, iz) = (x0 as isize, z0 as isize);
        let top = lerp(self.get(ix, iz), self.get(ix + 1, iz), tx);
        let bottom = lerp(self.get(ix, iz + 1), self.get(ix + 1, iz + 1), tx);
        lerp(top, bottom, tz)
    }

    /// Surface normal at a vertex, from the slope to its four neighbours (central differences).
    pub fn normal(&self, x: isize, z: isize) -> Vec3 {
        let dx = self.get(x + 1, z) - self.get(x - 1, z);
        let dz = self.get(x, z + 1) - self.get(x, z - 1);
        Vec3::new(-dx, 2.0 * self.spacing, -dz).normalize()
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_ground_points_up() {
        let map = Heightmap::flat(5, 1.0);
        assert_eq!(map.normal(2, 2), Vec3::Y);
    }

    #[test]
    fn a_slope_tilts_the_normal_downhill() {
        // Height rises 1 m per metre along +x: a 45° slope.
        let map = Heightmap::from_fn(5, 1.0, |x, _z| x);
        let n = map.normal(2, 2);
        let expected = Vec3::new(-1.0, 1.0, 0.0).normalize();
        assert!((n - expected).length() < 1e-6, "{n}");
    }

    #[test]
    fn sample_interpolates_between_vertices() {
        let map = Heightmap::from_fn(3, 2.0, |x, z| x + 10.0 * z);
        assert_eq!(map.sample(0.0, 0.0), 0.0);
        assert_eq!(map.sample(2.0, 0.0), 2.0); // exactly on a vertex
        assert_eq!(map.sample(1.0, 0.0), 1.0); // half way
        assert_eq!(map.sample(1.0, 1.0), 11.0); // a plane stays a plane
    }

    #[test]
    fn get_clamps_at_the_edges() {
        let map = Heightmap::from_fn(3, 1.0, |x, _| x);
        assert_eq!(map.get(-5, 0), 0.0);
        assert_eq!(map.get(99, 0), 2.0);
    }
}
