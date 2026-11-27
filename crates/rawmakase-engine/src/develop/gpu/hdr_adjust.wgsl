// `model::hdr::HdrAdjust::apply` on the GPU: the HDR master's own adjustments of its
// brightest light, applied last, before the limit. Shared by the preview
// (`present_hdr.wgsl`) and the export (`export_finish.wgsl`), which prepend this
// source to theirs; the CPU version is the reference. Its constants are
// `model::hdr`'s, in stops beyond the start: Intensity's knee of 0.25 stop,
// Contrast's pivot one stop beyond it at half strength, Fill's lift `u²(1 − u)³`
// (1 at u = 0.4) of a quarter of the range from the start to the limit, colour
// fading in over the first stop beyond the start, Temp and Tint of 0.5 stop a
// channel. Callers apply it only when an adjustment is set, as the CPU returns the
// pixel as it is at the defaults.
struct HdrAdjustment {
    start: f32, fill: f32, intensity: f32, contrast: f32,
    saturation: f32, temperature: f32, tint: f32,
    // The HDR limit's peak, over graphics white: Fill's top.
    peak: f32,
};

// `OutputSpace::ProPhoto`'s luminance, which the colour changes keep.
fn hdr_adjust_luminance(v: vec3<f32>) -> f32 {
    return 0.28807113 * v.r + 0.7118432 * v.g + 0.000085654 * v.b;
}

fn adjust_hdr(c: vec3<f32>, a: HdrAdjustment) -> vec3<f32> {
    let m = max(c.r, max(c.g, c.b));
    if !(m > 0.0) || m > 3.0e38 {
        return c;
    }
    let s = log2(m) - a.start;
    // The softplus split as `max(s, 0) + knee`, so Intensity −1 cancels exactly.
    let knee = 0.25 * log(1.0 + exp(-abs(s / 0.25)));
    var t = s + a.intensity * max(s, 0.0) + a.intensity * knee;
    if t > 0.0 {
        t += 0.5 * a.contrast * (t - 1.0) * smoothstep(0.0, 1.0, t);
    }
    if a.fill != 0.0 {
        let top = log2(a.peak) - a.start;
        let u = t / top;
        if u > 0.0 && u < 1.0 {
            let lift = u * u * (1.0 - u) * (1.0 - u) * (1.0 - u) / 0.03456;
            t += top * 0.25 * a.fill * lift;
        }
    }
    var q = c * exp2(t - s);
    let w = smoothstep(0.0, 1.0, t);
    if w == 0.0 {
        return q;
    }
    let y = hdr_adjust_luminance(q);
    if a.temperature != 0.0 || a.tint != 0.0 {
        let warm = 0.5 * a.temperature * w;
        let magenta = 0.5 * a.tint * w;
        let tinted = q * vec3(exp2(warm), exp2(-magenta), exp2(-warm));
        let yt = hdr_adjust_luminance(tinted);
        if yt > 0.0 {
            q = tinted * (y / yt);
        }
    }
    if a.saturation != 0.0 {
        q = max(vec3(y) + (q - vec3(y)) * (1.0 + a.saturation * w), vec3(0.0));
    }
    return q;
}
