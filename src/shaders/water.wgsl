// Water: depth tint, small moving waves, sky reflection and a sun highlight.
#include "common.wgsl"

struct VertexIn {
    @location(0) position: vec3<f32>, // relative to the camera
    @location(1) depth: f32,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) relative: vec3<f32>,
    @location(1) depth: f32,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_position = globals.view_proj * vec4<f32>(in.position, 1.0);
    out.relative = in.position;
    out.depth = in.depth;
    return out;
}

// The slope of a few sine waves at a world position: gives the surface normal.
fn wave_normal(xz: vec2<f32>, time: f32) -> vec3<f32> {
    var slope = vec2<f32>(0.0);
    // (direction x and z, wavelength in metres, height)
    let waves = array<vec4<f32>, 3>(
        vec4<f32>(1.0, 0.3, 7.0, 0.05),
        vec4<f32>(-0.4, 1.0, 3.1, 0.03),
        vec4<f32>(0.7, -0.8, 1.7, 0.015),
    );
    for (var i = 0; i < 3; i++) {
        let w = waves[i];
        let dir = normalize(w.xy);
        let k = 6.2832 / w.z; // wavenumber: radians per metre
        let phase = dot(dir, xz) * k + time * sqrt(9.8 * k); // deep water: angular frequency sqrt(g k)
        slope += dir * cos(phase) * k * w.w;
    }
    return normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let world_xz = in.relative.xz + globals.camera_pos.xz;
    let n = wave_normal(world_xz, globals.time_wind.x);
    let view = normalize(in.relative); // from the eye to the point
    let reflected = reflect(view, n);

    // Fresnel (Schlick): water reflects a little looking down, almost everything at a grazing angle.
    let facing = clamp(dot(-view, n), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - facing, 5.0);

    // The water itself: clear and green-blue where shallow, dark blue where deep.
    let depth = max(in.depth, 0.0);
    let body = mix(vec3<f32>(0.10, 0.30, 0.28), vec3<f32>(0.01, 0.04, 0.09), smoothstep(0.0, 4.0, depth));
    let lit_body = shade(body, vec3<f32>(0.0, 1.0, 0.0), in.relative);
    var color = mix(lit_body, sky_color(reflected), fresnel);
    // The sun's glint on the waves.
    color += globals.sun_color.rgb * pow(max(dot(reflected, globals.sun_dir.xyz), 0.0), 300.0) * 4.0;

    // See-through near the shore, more solid when deep; reflections are never see-through.
    let alpha = max(smoothstep(0.0, 2.5, in.depth) * 0.8, fresnel);
    return vec4<f32>(apply_fog(color, in.relative), alpha * smoothstep(-0.05, 0.1, in.depth));
}
