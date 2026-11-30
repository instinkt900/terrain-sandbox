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
    // The sun's view-projection, for positions relative to the camera.
    shadow_view_proj: mat4x4<f32>,
    // x = one shadow-map texel in UV, y = normal offset (metres), w = 1 if shadows are on.
    shadow_params: vec4<f32>,
    // x = 1: tint the terrain by zone (editor).
    editor_view: vec4<f32>,
    // x = rain, y = snow, z = ground wetness, w = snow cover (all 0..1).
    weather: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;
// Not available in the shadow pass itself (it writes the map): only fragment shaders use them.
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

// How much sunlight reaches a point: 1 = full sun, 0 = in shadow.
// `relative` = position - camera, `n` = surface normal.
fn sun_visibility(relative: vec3<f32>, n: vec3<f32>) -> f32 {
    if globals.shadow_params.w < 0.5 {
        return 1.0;
    }
    // Move the point a little along its normal before the lookup: this stops a surface from
    // shadowing itself ("shadow acne").
    let p = globals.shadow_view_proj * vec4<f32>(relative + n * globals.shadow_params.y, 1.0);
    let ndc = p.xyz / p.w;
    if abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0; // outside the map: no shadow information, so lit
    }
    // Clip space y is up, texture v is down.
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + 0.5;
    // 3 × 3 samples, each one already filtered: soft edges ("percentage-closer filtering").
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let offset = vec2<f32>(f32(x), f32(y)) * globals.shadow_params.x;
            lit += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + offset, ndc.z);
        }
    }
    lit /= 9.0;
    // Fade the shadows out towards the edge of the map, so there is no hard line.
    let edge = max(abs(ndc.x), abs(ndc.y));
    return mix(lit, 1.0, smoothstep(0.8, 1.0, edge));
}

// Sun (Lambert, with shadows) plus a sky/ground ambient term, for a surface with normal `n`
// at `relative` = position - camera.
fn shade(albedo: vec3<f32>, n: vec3<f32>, relative: vec3<f32>) -> vec3<f32> {
    let facing = max(dot(n, globals.sun_dir.xyz), 0.0);
    let sun = facing * sun_visibility(relative, n) * globals.sun_color.rgb;
    let ambient = mix(globals.ambient_ground.rgb, globals.ambient_sky.rgb, n.y * 0.5 + 0.5);
    return albedo * (sun + ambient);
}

// Weather on a surface: wet ground is darker; snow settles on surfaces that face up.
fn weathered(albedo: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let wet = albedo * mix(1.0, 0.55, globals.weather.z);
    let snow_here = globals.weather.w * smoothstep(0.55, 0.85, n.y);
    return mix(wet, vec3<f32>(0.85, 0.88, 0.92), snow_here);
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
