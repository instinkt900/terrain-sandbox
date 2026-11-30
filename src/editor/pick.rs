//! Find where a ray hits the terrain.

use glam::Vec3;

use crate::math::Ray;
use crate::terrain::heightmap::Heightmap;

/// March along the ray in small steps until it goes below the ground, then narrow the crossing
/// down by bisection. Positions are in heightmap space. Returns `None` if the ray misses.
pub fn pick_terrain(map: &Heightmap, ray: &Ray, max_distance: f32) -> Option<Vec3> {
    let extent = (map.size - 1) as f32 * map.spacing;
    let inside = |p: Vec3| p.x >= 0.0 && p.z >= 0.0 && p.x <= extent && p.z <= extent;
    let above = |p: Vec3| p.y > map.sample(p.x, p.z);

    let step = map.spacing * 0.5;
    let mut t = 0.0;
    let mut was_above = !inside(ray.origin) || above(ray.origin);
    while t < max_distance {
        let next = t + step;
        let p = ray.at(next);
        if inside(p) {
            let now_above = above(p);
            if was_above && !now_above {
                // The surface is between t and next.
                let (mut lo, mut hi) = (t, next);
                for _ in 0..16 {
                    let mid = (lo + hi) * 0.5;
                    if above(ray.at(mid)) {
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

    #[test]
    fn ray_straight_down_hits_the_ground() {
        let map = Heightmap::from_fn(65, 1.0, |_, _| 10.0);
        let ray = Ray {
            origin: Vec3::new(20.0, 50.0, 30.0),
            dir: Vec3::NEG_Y,
        };
        let hit = pick_terrain(&map, &ray, 1000.0).unwrap();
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
        let hit = pick_terrain(&map, &ray, 1000.0).unwrap();
        assert!((hit - Vec3::new(20.0, 20.0, 10.0)).length() < 0.05, "{hit}");
    }

    #[test]
    fn ray_into_the_sky_misses() {
        let map = Heightmap::flat(65, 1.0);
        let ray = Ray {
            origin: Vec3::new(10.0, 5.0, 10.0),
            dir: Vec3::Y,
        };
        assert!(pick_terrain(&map, &ray, 1000.0).is_none());
    }

    #[test]
    fn ray_from_outside_the_map_can_hit_it() {
        let map = Heightmap::flat(65, 1.0);
        let ray = Ray {
            origin: Vec3::new(-20.0, 20.0, 10.0),
            dir: Vec3::new(1.0, -0.5, 0.0).normalize(),
        };
        let hit = pick_terrain(&map, &ray, 1000.0).unwrap();
        assert!((hit.x - 20.0).abs() < 0.05 && hit.y.abs() < 0.01, "{hit}");
    }
}
