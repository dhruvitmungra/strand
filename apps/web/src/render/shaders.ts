import { IN_CHANNELS } from '../strand/model';

/** Builds the network's input: crops, hides the hair and packs the 3D guide. */
export const prepareShader = /* wgsl */ `
struct Params {
  rowU: vec4f,    // crop -> frame, first row
  rowV: vec4f,    // crop -> frame, second row
  colour: vec4f,  // target hair colour
  size: vec4u,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var frameTex: texture_2d<f32>;
@group(0) @binding(2) var hairTex: texture_2d<f32>;
@group(0) @binding(3) var guideTex: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var<storage, read_write> net: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = p.size.x;
  if (id.x >= n || id.y >= n) { return; }
  let c = vec3f((vec2f(id.xy) + 0.5) / f32(n), 1.0);
  let uv = vec2f(dot(p.rowU.xyz, c), dot(p.rowV.xyz, c));

  let rgb = textureSampleLevel(frameTex, samp, uv, 0.0).rgb;
  let guide = textureSampleLevel(guideTex, samp, uv, 0.0);

  // Widen the hair mask a little so no stray strands leak into the input.
  let e = 3.0 / 256.0;
  var hair = textureSampleLevel(hairTex, samp, uv, 0.0).r;
  hair = max(hair, textureSampleLevel(hairTex, samp, uv + vec2f(e, 0.0), 0.0).r);
  hair = max(hair, textureSampleLevel(hairTex, samp, uv - vec2f(e, 0.0), 0.0).r);
  hair = max(hair, textureSampleLevel(hairTex, samp, uv + vec2f(0.0, e), 0.0).r);
  hair = max(hair, textureSampleLevel(hairTex, samp, uv - vec2f(0.0, e), 0.0).r);
  let outside = any(uv < vec2f(0.0)) || any(uv > vec2f(1.0));
  let hidden = select(max(smoothstep(0.25, 0.6, hair), guide.a), 1.0, outside);

  let seen = (rgb * 2.0 - 1.0) * (1.0 - hidden);
  let tint = p.colour.rgb * guide.a;
  let strand = (guide.rg * 2.0 - 1.0) * guide.a;
  let values = array<f32, ${IN_CHANNELS}>(
    seen.r, seen.g, seen.b, hidden,
    tint.r, tint.g, tint.b, guide.b * guide.a, strand.x, strand.y,
  );
  let plane = n * n;
  let at = id.y * n + id.x;
  for (var i = 0u; i < ${IN_CHANNELS}u; i++) { net[i * plane + at] = values[i]; }
}
`;

/** Draws the final picture: camera, then 3D guide or model output on top. */
export const composeShader = /* wgsl */ `
struct Params {
  rowU: vec4f,    // frame -> crop, first row
  rowV: vec4f,    // frame -> crop, second row
  colour: vec4f,  // rgb, and 1 when a face is present
  view: vec4f,    // guide, hair mask, model output, network size
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var frameTex: texture_2d<f32>;
@group(0) @binding(2) var hairTex: texture_2d<f32>;
@group(0) @binding(3) var guideTex: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var<storage, read> net: array<f32>;

struct Varying { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Varying {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Varying(vec4f(xy * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), xy);
}

fn texel(q: vec2i, n: i32) -> vec4f {
  let c = clamp(q, vec2i(0), vec2i(n - 1));
  let plane = u32(n * n);
  let at = u32(c.y * n + c.x);
  return vec4f(net[at], net[plane + at], net[2u * plane + at], net[3u * plane + at]);
}

fn painted(c: vec2f, n: i32) -> vec4f {
  let q = c * f32(n) - 0.5;
  let b = vec2i(floor(q));
  let f = fract(q);
  return mix(
    mix(texel(b, n), texel(b + vec2i(1, 0), n), f.x),
    mix(texel(b + vec2i(0, 1), n), texel(b + vec2i(1, 1), n), f.x),
    f.y,
  );
}

@fragment
fn fs(v: Varying) -> @location(0) vec4f {
  var rgb = textureSampleLevel(frameTex, samp, v.uv, 0.0).rgb;
  let guide = textureSampleLevel(guideTex, samp, v.uv, 0.0);
  let hair = textureSampleLevel(hairTex, samp, v.uv, 0.0).r;
  if (p.colour.a < 0.5) { return vec4f(rgb, 1.0); }

  rgb = mix(rgb, vec3f(0.95, 0.35, 0.25), p.view.y * smoothstep(0.25, 0.75, hair) * 0.65);

  let light = 0.35 + 1.1 * guide.b * guide.b;
  rgb = mix(rgb, p.colour.rgb * light, p.view.x * guide.a * 0.9);

  let c = vec2f(dot(p.rowU.xyz, vec3f(v.uv, 1.0)), dot(p.rowV.xyz, vec3f(v.uv, 1.0)));
  let edge = min(min(c.x, c.y), min(1.0 - c.x, 1.0 - c.y));
  if (edge > 0.0) {
    let out = painted(c, i32(p.view.w));
    rgb = mix(rgb, out.rgb, p.view.z * smoothstep(0.0, 0.04, edge));
  }
  return vec4f(rgb, 1.0);
}
`;

