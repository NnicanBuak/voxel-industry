struct Projection { center: vec4f, right: vec4f, up: vec4f, direction: vec4f };
struct Material { base: vec4f, emission: vec4f, factors: vec4f, flags: vec4f, textures: array<vec4u,5>, wraps: array<vec4u,5> };
@group(0) @binding(0) var<uniform> projection: Projection;
@group(0) @binding(1) var<storage,read> materials: array<Material>;
@group(0) @binding(2) var<storage,read> pixels: array<vec4f>;
struct Input { @location(0) position: vec3f, @location(1) normal: vec3f, @location(2) uv0: vec2f, @location(3) uv1: vec2f, @location(4) color: vec4f, @location(5) tangent: vec4f, @location(6) material: u32 };
struct Vertex { @builtin(position) position: vec4f, @location(0) local: vec3f, @location(1) normal: vec3f, @location(2) uv0: vec2f, @location(3) uv1: vec2f, @location(4) color: vec4f, @location(5) tangent: vec4f, @location(6) @interpolate(flat) material: u32 };
@vertex fn vs_bake(v: Input) -> Vertex {
    var o: Vertex; let p=v.position-projection.center.xyz;
    o.position=vec4f(dot(p,projection.right.xyz)/projection.right.w,dot(p,projection.up.xyz)/projection.up.w,0.5-dot(p,projection.direction.xyz)/(2.0*projection.center.w),1.0);
    o.local=v.position;o.normal=v.normal;o.uv0=v.uv0;o.uv1=v.uv1;o.color=v.color;o.tangent=v.tangent;o.material=v.material;return o;
}
fn wrapped(i:i32,n:i32,mode:u32)->u32 {
    if mode==1u {return u32(clamp(i,0,n-1));}
    let period=select(n,n*2,mode==2u);let p=((i%period)+period)%period;
    return u32(select(p,2*n-1-p,mode==2u && p>=n));
}
fn texel(t:vec4u,w:vec4u,p:vec2i)->vec4f {return pixels[t.x+wrapped(p.y,i32(t.z),w.y)*t.y+wrapped(p.x,i32(t.y),w.x)];}
fn sample_map(m:Material,map:u32,v:Vertex)->vec4f {
    let t=m.textures[map];let w=m.wraps[map];let uv=select(v.uv0,v.uv1,t.w==1u)*vec2f(t.yz)-0.5;
    if w.z!=0u {return texel(t,w,vec2i(floor(uv+0.5)));}
    let p=vec2i(floor(uv));let f=fract(uv);
    return mix(mix(texel(t,w,p),texel(t,w,p+vec2i(1,0)),f.x),mix(texel(t,w,p+vec2i(0,1)),texel(t,w,p+vec2i(1,1)),f.x),f.y);
}
struct Output { @location(0) base:vec4f, @location(1) normal_depth:vec4f, @location(2) material:vec4f, @location(3) emission:vec4f };
@fragment fn fs_bake(v:Vertex,@builtin(front_facing) front:bool)->Output {
    let m=materials[v.material];let base=sample_map(m,0u,v)*m.base*v.color;
    let mr=sample_map(m,1u,v);let ao=sample_map(m,3u,v).x;
    var n=normalize(v.normal)*select(-1.0,1.0,front);
    let dp1=dpdx(v.local);let dp2=dpdy(v.local);let uv=select(v.uv0,v.uv1,m.textures[2].w==1u);let du1=dpdx(uv);let du2=dpdy(uv);let det=du1.x*du2.y-du1.y*du2.x;
    var raw=v.tangent.xyz;var hand=sign(v.tangent.w);
    if abs(v.tangent.w)<0.5 && abs(det)>1e-10 {raw=(dp1*du2.y-dp2*du1.y)/det;let t=normalize(raw-n*dot(n,raw));let raw_b=(-dp1*du2.x+dp2*du1.x)/det;hand=select(-1.0,1.0,dot(cross(n,t),raw_b)>=0.0);}
    let tangent=raw-n*dot(n,raw);var nm=sample_map(m,2u,v).xyz*2.0-1.0;nm=vec3f(nm.xy*m.factors.w,nm.z);
    if m.wraps[2].w!=0u && dot(tangent,tangent)>1e-10 {let t=normalize(tangent);n=normalize(t*nm.x+cross(n,t)*hand*nm.y+n*nm.z);}
    if !front && m.flags.z<0.5 {discard;}
    if m.flags.y>0.5 && base.a<m.flags.x {discard;}
    var o:Output;o.base=vec4f(base.rgb,1.0);o.normal_depth=vec4f(n,dot(v.local-projection.center.xyz,projection.direction.xyz));
    o.material=vec4f(clamp(mr.g*m.factors.x,0.045,1.0),clamp(mr.b*m.factors.y,0.0,1.0),mix(1.0,ao,m.factors.z),m.emission.w);
    o.emission=vec4f(sample_map(m,4u,v).rgb*m.emission.rgb*m.flags.w,0.0);return o;
}
