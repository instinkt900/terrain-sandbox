//! Zones: areas of the world with their own light and weather (WoW's "areas").
//! Every chunk has a zone id. Near zone edges, the light and weather blend.

use std::path::{Path, PathBuf};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::sky::light::{LightKey, LightProfile};
use crate::terrain::tile::TerrainTile;
use crate::world::TileCoord;
use crate::world::consts::CHUNK_SIZE;
use crate::world::tiles::TileMap;

/// The weather of a zone. Chapter 21 draws the rain and snow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Weather {
    /// 0 = dry, 1 = heavy rain.
    pub rain: f32,
    /// 0 = none, 1 = heavy snow.
    pub snow: f32,
    /// 0 = still, 1 = strong wind.
    pub wind: f32,
    /// Multiplies the light profile's fog density: 2 = twice as foggy.
    pub fog_scale: f32,
}

/// One zone, as written in `assets/zones.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneDef {
    pub id: u8,
    pub name: String,
    /// File name in `assets/light/`.
    pub light: String,
    pub weather: Weather,
}

/// All zones and their loaded light profiles.
pub struct ZoneSet {
    pub defs: Vec<ZoneDef>,
    lights: Vec<LightProfile>,
}

/// Chunks within this distance of the camera take part in the blend.
pub const BLEND_RADIUS: f32 = 64.0;

impl ZoneSet {
    pub fn default_path() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/zones.ron")
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let defs: Vec<ZoneDef> = ron::from_str(&std::fs::read_to_string(path)?)?;
        let light_dir = path.parent().unwrap_or(Path::new(".")).join("light");
        let lights = defs
            .iter()
            .map(|d| LightProfile::load(&light_dir.join(&d.light)))
            .collect::<Result<_, _>>()?;
        Ok(Self { defs, lights })
    }

    /// The zones from `assets/zones.ron`, or one default zone if that fails.
    pub fn load_default() -> Self {
        Self::load(&Self::default_path()).unwrap_or_else(|e| {
            log::warn!("zones: {e:#}; using one default zone");
            Self::single()
        })
    }

    /// One zone with the built-in light and clear weather.
    pub fn single() -> Self {
        let def = ZoneDef {
            id: 0,
            name: "default".into(),
            light: "default.ron".into(),
            weather: Weather {
                fog_scale: 1.0,
                ..Default::default()
            },
        };
        Self {
            defs: vec![def],
            lights: vec![LightProfile::built_in()],
        }
    }

    fn index_of(&self, id: u8) -> usize {
        // An unknown id (a zone that was deleted from the file) uses the first zone.
        self.defs.iter().position(|d| d.id == id).unwrap_or(0)
    }

    pub fn name_of(&self, id: u8) -> &str {
        &self.defs[self.index_of(id)].name
    }

    /// How much each zone counts at `position`: the chunks around it, nearer chunks more.
    /// Returns (zone index, weight) with weights that add up to 1.
    pub fn weights_at(&self, tiles: &TileMap, position: Vec3) -> Vec<(usize, f32)> {
        let mut weights = vec![0.0; self.defs.len()];
        let reach = BLEND_RADIUS + CHUNK_SIZE;
        let first = TileCoord::at(position.x - reach, position.z - reach);
        let last = TileCoord::at(position.x + reach, position.z + reach);
        for tz in first.z..=last.z {
            for tx in first.x..=last.x {
                let coord = TileCoord { x: tx, z: tz };
                let Some(tile) = tiles.get(coord) else {
                    continue;
                };
                let (ox, oz) = coord.origin();
                for (index, &zone) in tile.zones.iter().enumerate() {
                    let (cx, cz) = TerrainTile::chunk_coords(index);
                    let centre_x = ox + (cx as f32 + 0.5) * CHUNK_SIZE;
                    let centre_z = oz + (cz as f32 + 0.5) * CHUNK_SIZE;
                    let distance =
                        ((centre_x - position.x).powi(2) + (centre_z - position.z).powi(2)).sqrt();
                    let t = (1.0 - distance / BLEND_RADIUS).clamp(0.0, 1.0);
                    weights[self.index_of(zone)] += t * t; // smooth: near chunks count much more
                }
            }
        }
        let total: f32 = weights.iter().sum();
        if total <= 0.0 {
            return vec![(0, 1.0)]; // nothing loaded nearby
        }
        weights
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > 0.0)
            .map(|(i, w)| (i, w / total))
            .collect()
    }

    /// The light and weather at `position` and `hour`, blended over nearby zones.
    pub fn blend_at(&self, tiles: &TileMap, position: Vec3, hour: f32) -> (LightKey, Weather) {
        let weights = self.weights_at(tiles, position);
        // A weighted average, built from lerps: after each zone, `light` is the average of the
        // zones so far. (Adding w × key for each zone would also work, but needs an "add" for keys.)
        let (first, w0) = weights[0];
        let mut light = self.lights[first].sample(hour);
        let mut weather = self.defs[first].weather;
        let mut so_far = w0;
        for &(index, w) in &weights[1..] {
            so_far += w;
            let t = w / so_far;
            light = light.lerp(&self.lights[index].sample(hour), t);
            weather = weather.lerp(&self.defs[index].weather, t);
        }
        (light, weather)
    }
}

impl Weather {
    pub fn lerp(&self, other: &Weather, t: f32) -> Weather {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Weather {
            rain: mix(self.rain, other.rain),
            snow: mix(self.snow, other.snow),
            wind: mix(self.wind, other.wind),
            fog_scale: mix(self.fog_scale, other.fog_scale),
        }
    }
}

/// The zone set that `write_light` saves, with three zones to start from.
pub fn example_zones() -> Vec<ZoneDef> {
    vec![
        ZoneDef {
            id: 0,
            name: "Meadow".into(),
            light: "default.ron".into(),
            weather: Weather {
                rain: 0.0,
                snow: 0.0,
                wind: 0.4,
                fog_scale: 1.0,
            },
        },
        ZoneDef {
            id: 1,
            name: "Misty Vale".into(),
            light: "mist.ron".into(),
            weather: Weather {
                rain: 0.6,
                snow: 0.0,
                wind: 0.2,
                fog_scale: 4.0,
            },
        },
        ZoneDef {
            id: 2,
            name: "Frost Peaks".into(),
            light: "frost.ron".into(),
            weather: Weather {
                rain: 0.0,
                snow: 0.8,
                wind: 0.9,
                fog_scale: 2.0,
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn three_zones() -> ZoneSet {
        let lights = vec![
            LightProfile::built_in(),
            LightProfile::mist(),
            LightProfile::frost(),
        ];
        ZoneSet {
            defs: example_zones(),
            lights,
        }
    }

    fn tiles_with_zones(zone_of: impl Fn(usize, usize) -> u8) -> TileMap {
        let mut tile = TerrainTile::flat();
        for (index, zone) in tile.zones.iter_mut().enumerate() {
            let (cx, cz) = TerrainTile::chunk_coords(index);
            *zone = zone_of(cx, cz);
        }
        let mut tiles = TileMap::default();
        tiles.insert(TileCoord { x: 0, z: 0 }, tile);
        tiles
    }

    #[test]
    fn inside_one_zone_you_get_that_zone() {
        let zones = three_zones();
        let tiles = tiles_with_zones(|_, _| 1);
        let (light, weather) = zones.blend_at(&tiles, Vec3::new(128.0, 0.0, 128.0), 12.0);
        assert_eq!(light, LightProfile::mist().sample(12.0));
        assert_eq!(weather, example_zones()[1].weather);
    }

    #[test]
    fn on_a_zone_edge_you_get_half_of_each() {
        let zones = three_zones();
        // West half zone 0, east half zone 2.
        let tiles = tiles_with_zones(|cx, _| if cx < 8 { 0 } else { 2 });
        let weights = zones.weights_at(&tiles, Vec3::new(128.0, 0.0, 128.0));
        assert_eq!(weights.len(), 2);
        assert!((weights[0].1 - 0.5).abs() < 1e-4, "{weights:?}");
        let (_, weather) = zones.blend_at(&tiles, Vec3::new(128.0, 0.0, 128.0), 12.0);
        assert!((weather.snow - 0.4).abs() < 1e-4, "{weather:?}");
        // Deep inside the east half, almost all zone 2.
        let east = zones.weights_at(&tiles, Vec3::new(240.0, 0.0, 128.0));
        assert_eq!(east, vec![(2, 1.0)]);
    }
}
