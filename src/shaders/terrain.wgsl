#include "common.wgsl"

// Bind group 1: the terrain material.
@group(1) @binding(0) var ground_textures: texture_2d_array<f32>;
@group(1) @binding(1) var ground_sampler: sampler;
@group(1) @binding(2) var weight_atlas: texture_2d<f32>;
@group(1) @binding(3) var weight_sampler: sampler;
// Ground texture ids of each chunk's four layers.
@group(1) @binding(4) var<uniform> chunk_layers: array<vec4<u32>, 256>;

struct Tile {
    // xyz = tile corner minus camera position.
    offset: vec4<f32>,
    // xz = tile corner in world space.
    origin: vec4<f32>,
    // Zone id of each chunk, one byte each, four per u32.
    zones: array<vec4<u32>, 16>,
};
@group(1) @binding(5) var<uniform> tile: Tile;

const CHUNKS_PER_TILE: u32 = 16u;
const CHUNK_SIZE: f32 = 16.0;
const WEIGHT_RES: f32 = 64.0;
// Metres covered by one repeat of a ground texture.
const TEXTURE_SCALE: f32 = 4.0;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    // Position inside the tile (metres from its corner).
    @location(0) local_pos: vec3<f32>,
    // Position relative to the camera, for fog.
    @location(3) relative: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // The same for every vertex of a draw, so do not interpolate it.
    @location(2) @interpolate(flat) chunk: u32,
};

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) chunk: u32) -> VertexOut {
    var out: VertexOut;
    // Relative to the camera: small numbers, so no float jitter far from the world origin.
    let relative = in.position + tile.offset.xyz;
    out.clip_position = globals.view_proj * vec4<f32>(relative, 1.0);
    out.local_pos = in.position;
    out.relative = relative;
    out.normal = in.normal;
    out.chunk = chunk;
    return out;
}

// Where to read this chunk's weights in the atlas.
fn weight_uv(chunk: u32, pos: vec2<f32>) -> vec2<f32> {
    let cell = vec2<f32>(f32(chunk % CHUNKS_PER_TILE), f32(chunk / CHUNKS_PER_TILE));
    // 0..1 across this chunk.
    let local = pos / CHUNK_SIZE - cell;
    // Stay half a texel inside the chunk, so filtering never reads the neighbour's weights:
    // the neighbour may use different textures for its four layers.
    let half_texel = 0.5 / WEIGHT_RES;
    let inside = clamp(local, vec2<f32>(half_texel), vec2<f32>(1.0 - half_texel));
    return (cell + inside) / f32(CHUNKS_PER_TILE);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal); // interpolation shortens normals

    var w = textureSample(weight_atlas, weight_sampler, weight_uv(in.chunk, in.local_pos.xz));
    w = w / max(dot(w, vec4<f32>(1.0)), 0.0001);
    let ids = chunk_layers[in.chunk];

    // A tile is 256 m and a texture repeats every 4 m, so tile space gives the same pattern
    // as world space, with smaller numbers.
    let uv = in.local_pos.xz / TEXTURE_SCALE;
    let albedo = textureSample(ground_textures, ground_sampler, uv, ids.x).rgb * w.x
        + textureSample(ground_textures, ground_sampler, uv, ids.y).rgb * w.y
        + textureSample(ground_textures, ground_sampler, uv, ids.z).rgb * w.z
        + textureSample(ground_textures, ground_sampler, uv, ids.w).rgb * w.w;

    let lit = apply_fog(shade(weathered(albedo, n), n, in.relative), in.relative);
    let world_xz = tile.origin.xz + in.local_pos.xz;
    var color = mix(lit, vec3<f32>(1.0, 0.85, 0.2), brush_ring(world_xz));
    if globals.editor_view.x > 0.5 {
        color = mix(color, zone_color(zone_of(in.chunk)), 0.45);
    }
    return vec4<f32>(color, 1.0);
}

fn zone_of(chunk: u32) -> u32 {
    let word = tile.zones[chunk / 16u][(chunk / 4u) % 4u];
    return (word >> ((chunk % 4u) * 8u)) & 0xffu;
}

// A different, bright colour for each zone id.
fn zone_color(zone: u32) -> vec3<f32> {
    let hue = fract(f32(zone) * 0.618034);
    let k = fract(vec3<f32>(hue) + vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0;
    return clamp(abs(k - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)) * 0.8;
}

// 1 on the brush ring's line, 0 elsewhere. The line is about 2 pixels wide at any distance.
fn brush_ring(pos: vec2<f32>) -> f32 {
    let d = distance(pos, globals.brush.xy);
    let width = fwidth(d) * 1.5; // metres per pixel here, times 1.5
    let ring = 1.0 - smoothstep(0.0, width, abs(d - globals.brush.z));
    return ring * globals.brush.w;
}

// Shadow pass: position only, from the sun's point of view. No fragment shader: depth only.
@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    let relative = in.position + tile.offset.xyz;
    return globals.shadow_view_proj * vec4<f32>(relative, 1.0);
}
