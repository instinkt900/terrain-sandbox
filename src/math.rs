//! Bounding boxes and view frustums.

use glam::{Mat4, Vec3, Vec4};

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
}

/// A half-line: all points `origin + dir * t` with `t >= 0`. `dir` is unit length.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

/// The planes of a view frustum. A point p is inside a plane when dot(plane.xyz, p) + plane.w >= 0.
/// There are five, not six: with an infinite far plane (chapter 3), there is no far plane to test.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [Vec4; 5],
}

impl Frustum {
    /// Read the planes out of a view-projection matrix (Gribb & Hartmann).
    /// wgpu clip space: -w <= x <= w, -w <= y <= w, 0 <= z <= w.
    pub fn from_view_proj(m: Mat4) -> Self {
        let (r0, r1, r2, r3) = (m.row(0), m.row(1), m.row(2), m.row(3));
        // The far plane would be `r2` (z >= 0). With an infinite far plane, row 2 has no
        // x, y or z part, so that plane has no normal (normalising it gives NaN): leave it out.
        let planes = [
            r3 + r0, // left:   x >= -w
            r3 - r0, // right:  x <= w
            r3 + r1, // bottom: y >= -w
            r3 - r1, // top:    y <= w
            r3 - r2, // near:   z <= w (reversed-Z puts the near plane at z = w)
        ];
        Self {
            planes: planes.map(|p| p / p.truncate().length()),
        }
    }

    /// False only if the box is fully outside one plane. Boxes near the corners can give false
    /// positives (drawn but not visible), which is fine for culling.
    pub fn intersects(&self, aabb: &Aabb) -> bool {
        self.planes.iter().all(|plane| {
            let normal = plane.truncate();
            // The box corner furthest along the plane normal.
            let corner = Vec3::select(normal.cmpge(Vec3::ZERO), aabb.max, aabb.min);
            normal.dot(corner) + plane.w >= 0.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    fn test_frustum() -> Frustum {
        // At the origin, looking down -Z, 60° field of view, square image.
        let camera = Camera {
            position: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            ..Default::default()
        };
        Frustum::from_view_proj(camera.view_projection(1.0))
    }

    fn unit_box(center: Vec3) -> Aabb {
        Aabb::new(center - Vec3::splat(0.5), center + Vec3::splat(0.5))
    }

    #[test]
    fn box_in_front_is_visible() {
        assert!(test_frustum().intersects(&unit_box(Vec3::new(0.0, 0.0, -10.0))));
    }

    #[test]
    fn box_behind_is_culled() {
        assert!(!test_frustum().intersects(&unit_box(Vec3::new(0.0, 0.0, 10.0))));
    }

    #[test]
    fn box_far_to_the_side_is_culled() {
        assert!(!test_frustum().intersects(&unit_box(Vec3::new(50.0, 0.0, -10.0))));
    }

    #[test]
    fn very_far_box_is_visible_with_infinite_far_plane() {
        assert!(test_frustum().intersects(&unit_box(Vec3::new(0.0, 0.0, -100_000.0))));
    }

    #[test]
    fn box_crossing_the_edge_is_visible() {
        // tan(30°) * 10 ≈ 5.77: the right edge of the view at 10 m. This box sits across it.
        assert!(test_frustum().intersects(&unit_box(Vec3::new(5.9, 0.0, -10.0))));
    }
}
