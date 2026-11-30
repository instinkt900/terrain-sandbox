//! Light profiles: how the sky, sun, ambient light and fog change over 24 hours.
//! Keyframes at chosen hours, blended between. Saved as RON, so you can edit them by hand.

use std::path::{Path, PathBuf};

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Everything the shaders need about the light at one moment. Colours are linear RGB and may
/// be brighter than 1 (HDR): the tonemap pass maps them to the screen.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightKey {
    /// 0..24.
    pub hour: f32,
    pub sun_color: [f32; 3],
    pub ambient_sky: [f32; 3],
    pub ambient_ground: [f32; 3],
    pub fog_color: [f32; 3],
    /// Fog per metre: at distance d, exp(-density × d) of the scene is left.
    pub fog_density: f32,
    pub sky_top: [f32; 3],
    pub sky_horizon: [f32; 3],
    /// Brightness multiplier before tonemapping. Night needs more than noon.
    pub exposure: f32,
}

impl LightKey {
    /// Blend towards `other`: t = 0 gives self, t = 1 gives other.
    pub fn lerp(&self, other: &LightKey, t: f32) -> LightKey {
        let mix3 = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        LightKey {
            hour: mix(self.hour, other.hour),
            sun_color: mix3(self.sun_color, other.sun_color),
            ambient_sky: mix3(self.ambient_sky, other.ambient_sky),
            ambient_ground: mix3(self.ambient_ground, other.ambient_ground),
            fog_color: mix3(self.fog_color, other.fog_color),
            fog_density: mix(self.fog_density, other.fog_density),
            sky_top: mix3(self.sky_top, other.sky_top),
            sky_horizon: mix3(self.sky_horizon, other.sky_horizon),
            exposure: mix(self.exposure, other.exposure),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightProfile {
    pub name: String,
    /// Sorted by hour.
    pub keys: Vec<LightKey>,
}

impl LightProfile {
    pub fn default_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/light/default.ron")
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let mut profile: Self = ron::from_str(&std::fs::read_to_string(path)?)?;
        profile.keys.sort_by(|a, b| a.hour.total_cmp(&b.hour));
        anyhow::ensure!(!profile.keys.is_empty(), "{}: no keyframes", path.display());
        Ok(profile)
    }

    /// The default profile from `assets/light/default.ron`, or the built-in one if that fails.
    pub fn load_default() -> Self {
        Self::load(&Self::default_path()).unwrap_or_else(|e| {
            log::warn!("light profile: {e:#}; using the built-in one");
            Self::built_in()
        })
    }

    /// The light at `hour` (0..24). Between the last key and the first, it blends across midnight.
    pub fn sample(&self, hour: f32) -> LightKey {
        let hour = hour.rem_euclid(24.0);
        let keys = &self.keys;
        // The first key after `hour`; the one before it is the previous key (wrapping around).
        let next = keys.iter().position(|k| k.hour > hour).unwrap_or(0);
        let prev = (next + keys.len() - 1) % keys.len();
        let (a, b) = (&keys[prev], &keys[next]);
        let span = (b.hour - a.hour).rem_euclid(24.0);
        let into = (hour - a.hour).rem_euclid(24.0);
        let t = if span > 0.0 { into / span } else { 0.0 };
        LightKey {
            hour,
            ..a.lerp(b, t)
        }
    }

    pub fn built_in() -> Self {
        let key =
            |hour, sun, sky, ground, fog: [f32; 3], density, top, horizon, exposure| LightKey {
                hour,
                sun_color: sun,
                ambient_sky: sky,
                ambient_ground: ground,
                fog_color: fog,
                fog_density: density,
                sky_top: top,
                sky_horizon: horizon,
                exposure,
            };
        let night = |hour| {
            key(
                hour,
                [0.0; 3],
                [0.03, 0.04, 0.08],
                [0.01, 0.01, 0.015],
                [0.02, 0.025, 0.05],
                0.0015,
                [0.005, 0.008, 0.02],
                [0.02, 0.025, 0.05],
                2.5,
            )
        };
        let warm = |hour| {
            key(
                hour,
                [1.4, 0.55, 0.25],
                [0.20, 0.18, 0.25],
                [0.06, 0.05, 0.04],
                [0.55, 0.40, 0.34],
                0.0012,
                [0.12, 0.15, 0.30],
                [0.75, 0.45, 0.30],
                1.1,
            )
        };
        let day = |hour, sun| {
            key(
                hour,
                sun,
                [0.33, 0.40, 0.52],
                [0.12, 0.10, 0.08],
                [0.50, 0.62, 0.80],
                0.00045,
                [0.10, 0.25, 0.70],
                [0.55, 0.70, 0.90],
                0.6,
            )
        };
        Self {
            name: "default".into(),
            keys: vec![
                night(3.0),
                warm(6.0),
                day(8.0, [1.7, 1.5, 1.2]),
                day(12.0, [1.9, 1.85, 1.7]),
                day(16.5, [1.8, 1.55, 1.25]),
                warm(18.5),
                night(21.0),
            ],
        }
    }
}

impl LightProfile {
    /// A foggy, cool, grey-green profile: the built-in one, changed.
    pub fn mist() -> Self {
        let mut p = Self::built_in();
        p.name = "mist".into();
        for k in &mut p.keys {
            k.sun_color = k.sun_color.map(|c| c * 0.55);
            k.fog_color = [
                k.fog_color[0] * 0.8,
                k.fog_color[1] * 0.9,
                k.fog_color[2] * 0.85,
            ];
            k.sky_top = k.sky_horizon.map(|c| c * 0.8); // overcast: the whole sky is grey
            k.sky_horizon = k.fog_color;
            k.exposure *= 1.3;
        }
        p
    }

    /// A cold, blue, bright profile for snowy mountains.
    pub fn frost() -> Self {
        let mut p = Self::built_in();
        p.name = "frost".into();
        for k in &mut p.keys {
            k.sun_color = [
                k.sun_color[0] * 0.85,
                k.sun_color[1] * 0.95,
                k.sun_color[2] * 1.1,
            ];
            k.ambient_sky = [
                k.ambient_sky[0] * 0.9,
                k.ambient_sky[1],
                k.ambient_sky[2] * 1.2,
            ];
            k.fog_color = [0.75, 0.80, 0.90].map(|c| c * k.fog_color[2] / 0.82);
            k.sky_horizon = k.fog_color;
        }
        p
    }
}

/// Direction towards the sun at an hour: it rises in the east (+x) at 6:00, is highest at 12:00
/// (towards the south, +z), and sets in the west at 18:00. At night it is below the horizon.
pub fn sun_direction(hour: f32) -> Vec3 {
    let angle = (hour - 6.0) / 12.0 * std::f32::consts::PI;
    Vec3::new(angle.cos(), angle.sin() * 0.85, 0.45).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_hits_keys_exactly_and_blends_between() {
        let profile = LightProfile::built_in();
        let noon = profile.sample(12.0);
        assert_eq!(noon.sun_color, [1.9, 1.85, 1.7]);
        // Half way between 12:00 and 16:30.
        let after = profile.sample(14.25);
        assert!(
            (after.sun_color[0] - 1.85).abs() < 1e-5,
            "{:?}",
            after.sun_color
        );
    }

    #[test]
    fn sample_wraps_across_midnight() {
        let profile = LightProfile::built_in();
        // Night keys at 21:00 and 3:00 are the same, so midnight is the same too.
        assert_eq!(profile.sample(0.0).sky_top, profile.sample(21.0).sky_top);
        assert_eq!(profile.sample(24.5).hour, 0.5);
    }

    #[test]
    fn sun_rises_and_sets() {
        assert!(
            sun_direction(6.0).y.abs() < 1e-5 && sun_direction(6.0).x > 0.0,
            "rises in the east"
        );
        assert!(sun_direction(12.0).y > 0.8);
        assert!(sun_direction(18.0).x < 0.0, "sets in the west");
        assert!(sun_direction(0.0).y < 0.0, "below the horizon at night");
    }

    #[test]
    fn the_shipped_profile_loads_and_matches_the_built_in_one() {
        let loaded = LightProfile::load(&LightProfile::default_path()).unwrap();
        assert_eq!(loaded, LightProfile::built_in());
    }
}
