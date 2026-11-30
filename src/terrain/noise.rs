//! Value noise: a cheap way to make natural-looking terrain from a seed.

/// Hash two integers and a seed to a float in [0, 1). Same inputs, same output.
fn hash(x: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (z as u32).wrapping_mul(0xd816_3841)
        ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// A repeatable random number in [0, 1) for a grid position and a seed.
pub fn random01(x: i32, z: i32, seed: u32) -> f32 {
    hash(x, z, seed)
}

fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Random values on an integer grid, smoothly blended between grid points. Range [0, 1).
pub fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let (x0, z0) = (x.floor(), z.floor());
    let (tx, tz) = (smooth(x - x0), smooth(z - z0));
    let (ix, iz) = (x0 as i32, z0 as i32);
    let a = hash(ix, iz, seed);
    let b = hash(ix + 1, iz, seed);
    let c = hash(ix, iz + 1, seed);
    let d = hash(ix + 1, iz + 1, seed);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * tz
}

/// Value noise that repeats every `period` units in x and z, for seamless textures.
pub fn value_noise_tiled(x: f32, z: f32, seed: u32, period: i32) -> f32 {
    let (x0, z0) = (x.floor(), z.floor());
    let (tx, tz) = (smooth(x - x0), smooth(z - z0));
    let wrap = |v: i32| v.rem_euclid(period);
    let (ix, iz) = (x0 as i32, z0 as i32);
    let a = hash(wrap(ix), wrap(iz), seed);
    let b = hash(wrap(ix + 1), wrap(iz), seed);
    let c = hash(wrap(ix), wrap(iz + 1), seed);
    let d = hash(wrap(ix + 1), wrap(iz + 1), seed);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * tz
}

/// Fractal noise: several octaves of value noise, each one finer and weaker. Range about [-1, 1].
pub fn fbm(x: f32, z: f32, seed: u32, octaves: u32) -> f32 {
    let (mut sum, mut amplitude, mut frequency, mut total) = (0.0, 1.0, 1.0, 0.0);
    for octave in 0..octaves {
        sum += (value_noise(x * frequency, z * frequency, seed + octave) * 2.0 - 1.0) * amplitude;
        total += amplitude;
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    sum / total
}

/// Height in metres at a world position. Rolling hills with some detail.
pub fn terrain_height(x: f32, z: f32, seed: u32) -> f32 {
    let hills = fbm(x / 90.0, z / 90.0, seed, 6) * 30.0;
    let ridges = (1.0 - fbm(x / 250.0, z / 250.0, seed + 100, 3).abs()) * 40.0;
    hills + ridges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_deterministic_and_in_range() {
        for i in 0..1000 {
            let (x, z) = (i as f32 * 0.37, i as f32 * -1.13);
            let v = value_noise(x, z, 7);
            assert_eq!(v, value_noise(x, z, 7));
            assert!((0.0..1.0).contains(&v), "{v}");
            assert!((-1.0..=1.0).contains(&fbm(x, z, 7, 5)));
        }
    }

    #[test]
    fn noise_is_continuous() {
        // A tiny step in position gives a tiny change in value: no seams at grid lines.
        for i in 0..1000 {
            let x = i as f32 * 0.1;
            let step = (value_noise(x, 3.3, 1) - value_noise(x + 0.001, 3.3, 1)).abs();
            assert!(step < 0.01, "jump of {step} at x = {x}");
        }
    }

    #[test]
    fn tiled_noise_repeats() {
        for i in 0..100 {
            let (x, z) = (i as f32 * 0.31, i as f32 * 0.17);
            let a = value_noise_tiled(x, z, 3, 8);
            assert!((a - value_noise_tiled(x + 8.0, z, 3, 8)).abs() < 1e-6);
            assert!((a - value_noise_tiled(x, z - 8.0, 3, 8)).abs() < 1e-6);
        }
    }

    #[test]
    fn different_seeds_differ() {
        assert_ne!(value_noise(1.5, 2.5, 1), value_noise(1.5, 2.5, 2));
    }
}
