// Shared by every shader: `#include "common.wgsl"` at the top.
// The globals, the lighting, the fog and the sky colour, all in one place.

struct Globals {
    // Camera-relative: transforms (world position - camera position) to clip space.
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    // xyz = direction towards the sun.
    sun_dir: vec4<f32>,
    // Editor brush ring: xy = centre (world x, z), z = radius, w = 1 when shown.
    brush: vec4<f32>,
    // x = time in seconds, y = wind strength, zw = wind direction (x, z).
    time_wind: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    // rgb = fog colour, w = density per metre.
    fog: vec4<f32>,
    sky_top: vec4<f32>,
    sky_horizon: vec4<f32>,
    // x = exposure.
    exposure: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;

// Sun (Lambert) plus a sky/ground ambient term, for a surface with normal `n`.
fn shade(albedo: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let sun = max(dot(n, globals.sun_dir.xyz), 0.0) * globals.sun_color.rgb;
    let ambient = mix(globals.ambient_ground.rgb, globals.ambient_sky.rgb, n.y * 0.5 + 0.5);
    return albedo * (sun + ambient);
}

// Distance fog: the further away, the more of the fog colour. `relative` = position - camera.
fn apply_fog(color: vec3<f32>, relative: vec3<f32>) -> vec3<f32> {
    let amount = 1.0 - exp(-globals.fog.w * length(relative));
    return mix(color, globals.fog.rgb, amount);
}

// The sky in direction `dir` (unit length): a gradient from the horizon up, the sun and its glow.
fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    let up = max(dir.y, 0.0);
    var color = mix(globals.sky_horizon.rgb, globals.sky_top.rgb, pow(up, 0.5));
    // Below the horizon (you see it only from high up): fade to the fog colour.
    color = mix(color, globals.fog.rgb, smoothstep(0.0, -0.1, dir.y));
    let to_sun = max(dot(dir, globals.sun_dir.xyz), 0.0);
    color += globals.sun_color.rgb * (pow(to_sun, 64.0) * 0.4 + smoothstep(0.9993, 0.9996, to_sun) * 15.0);
    return color;
}
