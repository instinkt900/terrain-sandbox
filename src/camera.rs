//! A free-flying camera and the keyboard/mouse controller that moves it.

use std::collections::HashSet;

use glam::{Mat4, Vec2, Vec3, Vec4};
use winit::keyboard::KeyCode;

use crate::math::Ray;

/// Camera position and orientation. Y is up. Yaw 0 looks down -Z.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: Vec3,
    /// Turn left/right, radians.
    pub yaw: f32,
    /// Look up/down, radians. Kept inside (-90°, 90°).
    pub pitch: f32,
    /// Vertical field of view, radians.
    pub fov_y: f32,
    pub near: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::new(128.0, 90.0, 330.0),
            yaw: 0.0,
            pitch: -20f32.to_radians(),
            fov_y: 60f32.to_radians(),
            near: 0.1,
        }
    }
}

impl Camera {
    /// Unit vector the camera looks along.
    pub fn forward(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch.sin_cos();
        Vec3::new(-sin_yaw * cos_pitch, sin_pitch, -cos_yaw * cos_pitch)
    }

    /// Unit vector to the camera's right, flat on the ground.
    pub fn right(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw.sin_cos();
        Vec3::new(cos_yaw, 0.0, -sin_yaw)
    }

    pub fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_to_mat4(self.position, self.forward(), Vec3::Y)
    }

    /// Reversed-Z, infinite far plane: depth is 1 at the near plane and goes to 0 far away.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective_infinite_reverse(self.fov_y, aspect, self.near)
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection(aspect) * self.view()
    }

    /// Like `view_projection`, but for positions relative to the camera (position - camera):
    /// the view matrix has rotation only. Shaders get this one; see chapter 11.
    pub fn view_projection_relative(&self, aspect: f32) -> Mat4 {
        let rotation = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, self.forward(), Vec3::Y);
        self.projection(aspect) * rotation
    }

    /// The ray through a pixel. `cursor` is in pixels from the top-left corner.
    pub fn screen_ray(&self, cursor: Vec2, screen: Vec2) -> Ray {
        // Pixel to normalised device coordinates: x and y in -1..1, y up.
        let ndc = Vec2::new(
            cursor.x / screen.x * 2.0 - 1.0,
            1.0 - cursor.y / screen.y * 2.0,
        );
        let inverse = self.view_projection(screen.x / screen.y).inverse();
        // Reversed-Z: depth 1 is the near plane, and 0.5 is a bit further along the same ray.
        let unproject = |z: f32| {
            let p = inverse * Vec4::new(ndc.x, ndc.y, z, 1.0);
            p.truncate() / p.w
        };
        let near = unproject(1.0);
        let further = unproject(0.5);
        Ray {
            origin: near,
            dir: (further - near).normalize(),
        }
    }
}

/// Turns input events into camera movement.
/// WASD moves, Space/C go up/down, Shift is fast, hold the right mouse button to look.
pub struct CameraController {
    held: HashSet<KeyCode>,
    pub looking: bool,
    /// Metres per second.
    pub speed: f32,
    /// Radians per pixel of mouse movement.
    pub sensitivity: f32,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            held: HashSet::new(),
            looking: false,
            speed: 10.0,
            sensitivity: 0.003,
        }
    }
}

impl CameraController {
    pub fn key(&mut self, code: KeyCode, pressed: bool) {
        if pressed {
            self.held.insert(code);
        } else {
            self.held.remove(&code);
        }
    }

    pub fn mouse_motion(&self, camera: &mut Camera, dx: f64, dy: f64) {
        if !self.looking {
            return;
        }
        camera.yaw -= dx as f32 * self.sensitivity;
        camera.pitch -= dy as f32 * self.sensitivity;
        let limit = 89f32.to_radians();
        camera.pitch = camera.pitch.clamp(-limit, limit);
    }

    pub fn is_down(&self, key: KeyCode) -> bool {
        self.held.contains(&key)
    }

    /// Walking input: a horizontal velocity (m/s) from WASD, relative to where the camera looks.
    /// Shift runs.
    pub fn walk_velocity(&self, camera: &Camera) -> Vec3 {
        let flat_forward =
            Vec3::new(camera.forward().x, 0.0, camera.forward().z).normalize_or_zero();
        let mut dir = Vec3::ZERO;
        if self.is_down(KeyCode::KeyW) {
            dir += flat_forward;
        }
        if self.is_down(KeyCode::KeyS) {
            dir -= flat_forward;
        }
        if self.is_down(KeyCode::KeyD) {
            dir += camera.right();
        }
        if self.is_down(KeyCode::KeyA) {
            dir -= camera.right();
        }
        let speed = if self.is_down(KeyCode::ShiftLeft) {
            8.0
        } else {
            4.0
        };
        dir.normalize_or_zero() * speed
    }

    /// Move the camera for one frame. `dt` is the frame time in seconds.
    pub fn update(&self, camera: &mut Camera, dt: f32) {
        let mut dir = Vec3::ZERO;
        let down = |k| self.held.contains(&k);
        if down(KeyCode::KeyW) {
            dir += camera.forward();
        }
        if down(KeyCode::KeyS) {
            dir -= camera.forward();
        }
        if down(KeyCode::KeyD) {
            dir += camera.right();
        }
        if down(KeyCode::KeyA) {
            dir -= camera.right();
        }
        if down(KeyCode::Space) {
            dir += Vec3::Y;
        }
        if down(KeyCode::KeyC) {
            dir -= Vec3::Y;
        }

        let boost = if down(KeyCode::ShiftLeft) { 5.0 } else { 1.0 };
        // normalize_or_zero: no NaN when no key is held
        camera.position += dir.normalize_or_zero() * self.speed * boost * dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    fn approx(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-5
    }

    #[test]
    fn default_camera_looks_down_negative_z() {
        let cam = Camera {
            yaw: 0.0,
            pitch: 0.0,
            ..Default::default()
        };
        assert!(approx(cam.forward(), Vec3::NEG_Z));
        assert!(approx(cam.right(), Vec3::X));
    }

    #[test]
    fn positive_yaw_turns_left() {
        let cam = Camera {
            yaw: 90f32.to_radians(),
            pitch: 0.0,
            ..Default::default()
        };
        assert!(approx(cam.forward(), Vec3::NEG_X));
    }

    #[test]
    fn reversed_z_puts_near_things_at_higher_depth() {
        let cam = Camera {
            position: Vec3::ZERO,
            ..Default::default()
        };
        let vp = cam.view_projection(1.0);
        let depth = |z: f32| {
            let clip = vp * Vec4::new(0.0, 0.0, z, 1.0);
            clip.z / clip.w
        };
        let near = depth(-1.0);
        let far = depth(-1000.0);
        assert!(near > far, "near {near} should be > far {far}");
        assert!(far > 0.0 && near <= 1.0);
    }

    #[test]
    fn relative_matrix_matches_the_world_matrix() {
        let cam = Camera {
            position: Vec3::new(5000.0, 80.0, -3000.0),
            yaw: 1.0,
            pitch: -0.3,
            ..Default::default()
        };
        let world_point = Vec3::new(5010.0, 70.0, -3020.0);
        let a = cam.view_projection(1.5) * world_point.extend(1.0);
        let b = cam.view_projection_relative(1.5) * (world_point - cam.position).extend(1.0);
        let (a, b) = (a.truncate() / a.w, b.truncate() / b.w);
        assert!((a - b).length() < 1e-3, "{a} vs {b}");
    }

    #[test]
    fn centre_pixel_ray_goes_forward() {
        let cam = Camera {
            position: Vec3::new(1.0, 2.0, 3.0),
            yaw: 0.3,
            pitch: -0.2,
            ..Default::default()
        };
        let ray = cam.screen_ray(Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0));
        assert!(
            (ray.dir - cam.forward()).length() < 1e-3,
            "{} vs {}",
            ray.dir,
            cam.forward()
        );
        assert!(
            (ray.origin - cam.position).length() < 0.2,
            "starts at the near plane"
        );
    }

    #[test]
    fn top_left_pixel_ray_goes_up_and_left() {
        let cam = Camera {
            position: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            ..Default::default()
        };
        let ray = cam.screen_ray(Vec2::ZERO, Vec2::new(800.0, 600.0));
        assert!(
            ray.dir.x < 0.0 && ray.dir.y > 0.0 && ray.dir.z < 0.0,
            "{}",
            ray.dir
        );
    }

    #[test]
    fn walking_ignores_pitch() {
        let cam = Camera {
            yaw: 0.0,
            pitch: -1.2,
            ..Default::default()
        };
        let mut ctl = CameraController::default();
        ctl.key(KeyCode::KeyW, true);
        let v = ctl.walk_velocity(&cam);
        assert!((v - Vec3::new(0.0, 0.0, -4.0)).length() < 1e-5, "{v}");
    }

    #[test]
    fn controller_moves_forward_at_speed() {
        let mut cam = Camera {
            position: Vec3::ZERO,
            pitch: 0.0,
            ..Default::default()
        };
        let mut ctl = CameraController::default();
        ctl.key(KeyCode::KeyW, true);
        ctl.update(&mut cam, 0.5);
        assert!(approx(cam.position, Vec3::new(0.0, 0.0, -5.0)));
        ctl.key(KeyCode::KeyW, false);
        ctl.update(&mut cam, 0.5);
        assert!(approx(cam.position, Vec3::new(0.0, 0.0, -5.0)));
    }
}
