//! Find where a ray hits the terrain.

use glam::Vec3;

use crate::math::Ray;

/// March along the ray in `step`-metre steps until it goes below the ground, then narrow the
/// crossing down by bisection. `height_at(x, z)` gives the ground height, or `None` where there is
/// no ground (outside the map, or a tile that is not loaded). Returns `None` if the ray misses.
pub fn pick_terrain(
    height_at: impl Fn(f32, f32) -> Option<f32>,
    ray: &Ray,
    max_distance: f32,
    step: f32,
) -> Option<Vec3> {
    // Some(true/false) over ground, None where there is no ground.
    let above = |p: Vec3| height_at(p.x, p.z).map(|h| p.y > h);
    let above_or_air = |p: Vec3| above(p).unwrap_or(true);

    let mut t = 0.0;
    let mut was_above = above_or_air(ray.origin);
    while t < max_distance {
        let next = t + step;
        let p = ray.at(next);
        if let Some(now_above) = above(p) {
            if was_above && !now_above {
                // The surface is between t and next.
                let (mut lo, mut hi) = (t, next);
                for _ in 0..16 {
                    let mid = (lo + hi) * 0.5;
                    if above_or_air(ray.at(mid)) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Some(ray.at(hi));
            }
            was_above = now_above;
        } else {
            was_above = true;
        }
        t = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::heightmap::Heightmap;

    /// Ground from a heightmap at the world origin; none outside it.
    fn pick(map: &Heightmap, ray: &Ray) -> Option<Vec3> {
        let extent = (map.size - 1) as f32 * map.spacing;
        let height_at = |x: f32, z: f32| {
            let inside = (0.0..=extent).contains(&x) && (0.0..=extent).contains(&z);
            inside.then(|| map.sample(x, z))
        };
        pick_terrain(height_at, ray, 1000.0, 0.5)
    }

    #[test]
    fn ray_straight_down_hits_the_ground() {
        let map = Heightmap::from_fn(65, 1.0, |_, _| 10.0);
        let ray = Ray {
            origin: Vec3::new(20.0, 50.0, 30.0),
            dir: Vec3::NEG_Y,
        };
        let hit = pick(&map, &ray).unwrap();
        assert!((hit - Vec3::new(20.0, 10.0, 30.0)).length() < 0.01, "{hit}");
    }

    #[test]
    fn slanted_ray_hits_a_slope() {
        // Ground rises along x: height = x.
        let map = Heightmap::from_fn(65, 1.0, |x, _| x);
        let ray = Ray {
            origin: Vec3::new(0.0, 40.0, 10.0),
            dir: Vec3::new(1.0, -1.0, 0.0).normalize(),
        };
        // y = 40 - s and y = x = s meet at s = 20.
        let hit = pick(&map, &ray).unwrap();
        assert!((hit - Vec3::new(20.0, 20.0, 10.0)).length() < 0.05, "{hit}");
    }

    #[test]
    fn ray_into_the_sky_misses() {
        let map = Heightmap::flat(65, 1.0);
        let ray = Ray {
            origin: Vec3::new(10.0, 5.0, 10.0),
            dir: Vec3::Y,
        };
        assert!(pick(&map, &ray).is_none());
    }

    #[test]
    fn ray_from_outside_the_map_can_hit_it() {
        let map = Heightmap::flat(65, 1.0);
        let ray = Ray {
            origin: Vec3::new(-20.0, 20.0, 10.0),
            dir: Vec3::new(1.0, -0.5, 0.0).normalize(),
        };
        let hit = pick(&map, &ray).unwrap();
        assert!((hit.x - 20.0).abs() < 0.05 && hit.y.abs() < 0.01, "{hit}");
    }
}
