//! One shadow map for the sun, covering a square around the camera.

use glam::{Mat4, Vec3};

pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub struct ShadowMap {
    pub view: wgpu::TextureView,
    /// Texels along one side.
    pub size: u32,
    /// Half the side of the covered square, metres.
    pub radius: f32,
}

impl ShadowMap {
    pub fn new(device: &wgpu::Device, size: u32, radius: f32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow map"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            // Written as a depth buffer by the shadow pass, read as a texture by the lighting.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            view: texture.create_view(&Default::default()),
            size,
            radius,
        }
    }

    /// The sun's view-projection, for positions relative to the camera (like everything else).
    pub fn view_projection(&self, camera_pos: Vec3, sun_dir: Vec3) -> Mat4 {
        shadow_view_projection(camera_pos, sun_dir, self.radius, self.size)
    }
}

/// An orthographic projection that looks along the sunlight and covers a square of
/// `2 × radius` around the camera.
///
/// It is *snapped*: as the camera moves, the square moves in whole texels in the world. Without
/// that, every shadow edge falls on a slightly different texel each frame, and the edges crawl.
pub fn shadow_view_projection(camera_pos: Vec3, sun_dir: Vec3, radius: f32, size: u32) -> Mat4 {
    let to_sun = sun_dir.normalize();
    // Up for the light's view: any direction that is not parallel to the sun.
    let up = if to_sun.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let rotation = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, -to_sun, up);

    // Where is the camera in the light's (rotated) space? Keep only whole texels of it.
    let texel = 2.0 * radius / size as f32;
    let camera_in_light = rotation.transform_point3(camera_pos);
    let snapped = (camera_in_light / texel).floor() * texel;
    // Positions arrive relative to the camera: put back the part of the camera position that
    // the snap removed, so the square stays on the world's texel grid.
    let shift = camera_in_light - snapped;
    let shift = Mat4::from_translation(Vec3::new(shift.x, shift.y, 0.0));

    // Depth covers 1 km towards and away from the sun, enough for any hill that casts a shadow.
    let depth = 1000.0;
    let projection = glam::camera::rh::proj::directx::orthographic(
        -radius, radius, -radius, radius, -depth, depth,
    );
    projection * shift * rotation
}

#[cfg(test)]
mod tests {
    use super::*;

    const SUN: Vec3 = Vec3::new(0.4, 0.8, 0.3);

    #[test]
    fn points_near_the_camera_are_inside_the_map() {
        let camera = Vec3::new(5000.0, 80.0, -3000.0);
        let m = shadow_view_projection(camera, SUN, 100.0, 2048);
        for offset in [
            Vec3::ZERO,
            Vec3::new(60.0, -30.0, 40.0),
            Vec3::new(-60.0, 20.0, -50.0),
        ] {
            let p = m.project_point3(offset);
            assert!(p.x.abs() < 1.0 && p.y.abs() < 1.0, "{offset} -> {p}");
            assert!((0.0..1.0).contains(&p.z), "depth {}", p.z);
        }
        assert!(
            m.project_point3(Vec3::new(300.0, 0.0, 0.0)).x.abs() > 1.0,
            "far points are outside"
        );
    }

    #[test]
    fn nearer_the_sun_is_smaller_depth() {
        let m = shadow_view_projection(Vec3::ZERO, SUN, 100.0, 2048);
        let low = m.project_point3(Vec3::ZERO).z;
        let high = m.project_point3(SUN.normalize() * 10.0).z;
        assert!(high < low);
    }

    #[test]
    fn a_fixed_world_point_moves_in_whole_texels() {
        let (radius, size) = (100.0, 2048);
        let texel_ndc = 2.0 / size as f32;
        let world_point = Vec3::new(37.3, 5.0, -12.9);
        let project = |camera: Vec3| {
            shadow_view_projection(camera, SUN, radius, size).project_point3(world_point - camera)
        };
        let a = project(Vec3::new(0.0, 50.0, 0.0));
        let b = project(Vec3::new(0.37, 50.0, 0.21)); // a small, odd camera move
        for d in [(b.x - a.x) / texel_ndc, (b.y - a.y) / texel_ndc] {
            assert!((d - d.round()).abs() < 0.01, "moved {d} texels: not whole");
        }
    }
}
