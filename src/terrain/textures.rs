//! Ground textures: a texture array with one layer per ground type.

use std::path::Path;

use image::{RgbaImage, imageops};

use super::noise;
use crate::gpu::Gpu;

/// Every texture layer has this size (before mipmaps).
pub const TEXTURE_SIZE: u32 = 256;

/// The ground types, in texture-array order. The index is the layer id stored in chunks.
pub const GROUND_TYPES: [GroundType; 6] = [
    GroundType {
        name: "grass",
        base: [0.20, 0.36, 0.10],
        dark: [0.10, 0.22, 0.05],
        grain: 6.0,
    },
    GroundType {
        name: "dirt",
        base: [0.36, 0.26, 0.16],
        dark: [0.22, 0.15, 0.09],
        grain: 10.0,
    },
    GroundType {
        name: "rock",
        base: [0.45, 0.43, 0.40],
        dark: [0.22, 0.21, 0.20],
        grain: 3.0,
    },
    GroundType {
        name: "sand",
        base: [0.76, 0.68, 0.48],
        dark: [0.60, 0.52, 0.36],
        grain: 16.0,
    },
    GroundType {
        name: "snow",
        base: [0.92, 0.94, 0.98],
        dark: [0.75, 0.80, 0.88],
        grain: 4.0,
    },
    GroundType {
        name: "cobble",
        base: [0.42, 0.40, 0.38],
        dark: [0.15, 0.14, 0.13],
        grain: 2.0,
    },
];

/// Layer ids, for code that refers to a ground type by name.
pub const GRASS: u8 = 0;
pub const DIRT: u8 = 1;
pub const ROCK: u8 = 2;
pub const SAND: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub struct GroundType {
    pub name: &'static str,
    /// Linear RGB colours that the noise blends between.
    pub base: [f32; 3],
    pub dark: [f32; 3],
    /// Noise cells across the texture: higher is a finer pattern.
    pub grain: f32,
}

impl GroundType {
    /// Make a seamless texture from noise. Colours are written as sRGB bytes.
    pub fn generate(&self, seed: u32) -> RgbaImage {
        let period = self.grain as i32;
        RgbaImage::from_fn(TEXTURE_SIZE, TEXTURE_SIZE, |x, y| {
            let (u, v) = (
                x as f32 / TEXTURE_SIZE as f32,
                y as f32 / TEXTURE_SIZE as f32,
            );
            // Two octaves, both repeating at the texture edge.
            let coarse = noise::value_noise_tiled(u * self.grain, v * self.grain, seed, period);
            let fine = noise::value_noise_tiled(
                u * self.grain * 4.0,
                v * self.grain * 4.0,
                seed + 1,
                period * 4,
            );
            let t = (coarse * 0.7 + fine * 0.3).clamp(0.0, 1.0);
            let c: [f32; 3] =
                std::array::from_fn(|i| self.dark[i] + (self.base[i] - self.dark[i]) * t);
            image::Rgba([to_srgb_u8(c[0]), to_srgb_u8(c[1]), to_srgb_u8(c[2]), 255])
        })
    }
}

fn to_srgb_u8(linear: f32) -> u8 {
    let s = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Use `assets/ground/<name>.png` if it exists, else make the texture from noise.
pub fn load_or_generate(ground: &GroundType, seed: u32) -> RgbaImage {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/ground")
        .join(format!("{}.png", ground.name));
    match image::open(&path) {
        Ok(img) => {
            log::info!("ground texture {}", path.display());
            imageops::resize(
                &img.to_rgba8(),
                TEXTURE_SIZE,
                TEXTURE_SIZE,
                imageops::FilterType::Triangle,
            )
        }
        Err(_) => ground.generate(seed),
    }
}

/// The mip chain: the image, then each half-size copy down to 1×1.
pub fn mip_chain(image: &RgbaImage) -> Vec<RgbaImage> {
    let mut levels = vec![image.clone()];
    while levels.last().unwrap().width() > 1 {
        let prev = levels.last().unwrap();
        let (w, h) = ((prev.width() / 2).max(1), (prev.height() / 2).max(1));
        levels.push(imageops::resize(prev, w, h, imageops::FilterType::Triangle));
    }
    levels
}

/// Upload all ground types into one 2D texture array, with mipmaps.
pub fn create_ground_array(gpu: &Gpu) -> wgpu::TextureView {
    let mip_count = TEXTURE_SIZE.ilog2() + 1;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ground textures"),
        size: wgpu::Extent3d {
            width: TEXTURE_SIZE,
            height: TEXTURE_SIZE,
            depth_or_array_layers: GROUND_TYPES.len() as u32,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, ground) in GROUND_TYPES.iter().enumerate() {
        let image = load_or_generate(ground, 100 + layer as u32);
        for (level, mip) in mip_chain(&image).iter().enumerate() {
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                mip,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * mip.width()),
                    rows_per_image: Some(mip.height()),
                },
                wgpu::Extent3d {
                    width: mip.width(),
                    height: mip.height(),
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_chain_goes_down_to_one_pixel() {
        let levels = mip_chain(&RgbaImage::new(256, 256));
        assert_eq!(levels.len(), 9); // 256, 128, ..., 1
        assert_eq!(levels.last().unwrap().dimensions(), (1, 1));
    }

    #[test]
    fn generated_textures_are_seamless() {
        // The left column must continue the right column: compare their difference with the
        // difference between two neighbouring columns inside the texture.
        let img = GROUND_TYPES[0].generate(1);
        let n = TEXTURE_SIZE - 1;
        let column_diff = |a: u32, b: u32| -> u32 {
            (0..TEXTURE_SIZE)
                .map(|y| {
                    (img.get_pixel(a, y)[1] as i32 - img.get_pixel(b, y)[1] as i32).unsigned_abs()
                })
                .sum()
        };
        let wrap = column_diff(n, 0);
        let inside = column_diff(100, 101);
        assert!(
            wrap < inside * 3 + TEXTURE_SIZE,
            "seam: wrap {wrap} vs inside {inside}"
        );
    }

    #[test]
    fn srgb_conversion_end_points() {
        assert_eq!(to_srgb_u8(0.0), 0);
        assert_eq!(to_srgb_u8(1.0), 255);
        // Linear 0.214 is about sRGB 0.5: half way in bytes.
        assert!((to_srgb_u8(0.214) as i32 - 128).abs() <= 1);
    }
}
