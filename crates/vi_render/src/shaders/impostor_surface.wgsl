override QUALITY:u32=2u;
override PLANES:u32=1u;
struct ImpostorView {right:vec4f,up:vec4f,direction:vec4f,rect:vec4f};
struct ImpostorData {minimum:vec4f,maximum:vec4f,views:array<ImpostorView,6>,settings:ModelMaterial};
struct CardInstance {model:mat4x4f,inverse:mat4x4f,normal:mat4x4f,lod:vec4f};
@group(1) @binding(0) var<uniform> impostor:ImpostorData;
@group(1) @binding(1) var atlas:texture_2d_array<f32>;
@group(1) @binding(2) var<storage,read> card_instances:array<CardInstance>;
struct Surface {base:vec4f,normal_depth:vec4f,material:vec4f,emission:vec4f,t:f32,valid:bool};
// Explicit bilinear/trilinear filtering works on unfilterable rgba32float.
// Views occupy separate array layers, so even the 1x1 mip cannot read a neighbour.
fn view_surface(uv:vec2f,view:u32,mip:i32)->Surface {
    let size=vec2i(textureDimensions(atlas,mip));let p=uv*vec2f(size)-0.5;
    let q=vec2i(floor(p));let f=fract(p);var s:Surface;s.base=vec4f(0.0);s.material=vec4f(0.0);s.emission=vec4f(0.0);
    var front=-1e30;
    for(var y=0;y<2;y++){for(var x=0;x<2;x++){
        let at=clamp(q+vec2i(x,y),vec2i(0),size-1);
        let w=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
        let base=textureLoad(atlas,at,i32(view*4u),mip);let a=base.a*w;
        s.base+=vec4f(base.rgb*a,a);
        s.material+=textureLoad(atlas,at,i32(view*4u+2u),mip)*a;
        s.emission+=textureLoad(atlas,at,i32(view*4u+3u),mip)*a;
        if a>0.0 {let nd=textureLoad(atlas,at,i32(view*4u+1u),mip);if nd.w>front {front=nd.w;s.normal_depth=nd;}}
    }}
    if s.base.a>0.0 {s.base=vec4f(s.base.rgb/s.base.a,s.base.a);s.material/=s.base.a;s.emission/=s.base.a;}
    s.valid=s.base.a>=0.25;return s;
}
fn atlas_surface(p:vec3f,view:u32,mip:f32)->Surface {
    let v=impostor.views[view];let center=(impostor.minimum.xyz+impostor.maximum.xyz)*0.5;let d=p-center;
    let uv=vec2f(dot(d,v.right.xyz)/v.right.w,-dot(d,v.up.xyz)/v.up.w)*0.5+0.5;
    var s:Surface;s.valid=false;if any(uv<vec2f(0.0))||any(uv>vec2f(1.0)){return s;}
    let lo=i32(floor(mip));let hi=min(lo+1,i32(impostor.maximum.w)-1);let blend=fract(mip);
    let a=view_surface(uv,view,lo);let b=view_surface(uv,view,hi);
    let wa=(1.0-blend)*a.base.a;let wb=blend*b.base.a;let coverage=wa+wb;let inv=1.0/max(coverage,1e-20);
    s.base=vec4f((a.base.rgb*wa+b.base.rgb*wb)*inv,coverage);s.material=(a.material*wa+b.material*wb)*inv;s.emission=(a.emission*wa+b.emission*wb)*inv;
    // Never interpolate depth across mip levels: they describe different foreground surfaces.
    s.normal_depth=select(a.normal_depth,b.normal_depth,blend>=0.5);
    s.valid=s.base.a>=0.25 && select(a.base.a,b.base.a,blend>=0.5)>0.0;return s;
}
fn intersect_box(ro:vec3f,rd:vec3f)->vec2f {
    let safe=select(vec3f(1e-9),rd,abs(rd)>vec3f(1e-9));
    let a=(impostor.minimum.xyz-ro)/safe;let b=(impostor.maximum.xyz-ro)/safe;
    let lo=min(a,b);let hi=max(a,b);return vec2f(max(max(lo.x,lo.y),lo.z),min(min(hi.x,hi.y),hi.z));
}
fn trace_view(ro:vec3f,rd:vec3f,interval:vec2f,view:u32,mip:f32)->Surface {
    let v=impostor.views[view];let center=(impostor.minimum.xyz+impostor.maximum.xyz)*0.5;
    let denom=dot(rd,v.direction.xyz);var result:Surface;result.valid=false;if abs(denom)<1e-5 {return result;}
    // Complex assets use a bounded front-to-back scan. Fixed-point jumps can
    // oscillate between disconnected parts of a rocket or a thin platform.
    let dense=u32(v.direction.w);
    if dense>0u {
        let begin=max(interval.x,0.0);
        let step=(interval.y-begin)/f32(dense);
        let tolerance=max(length(impostor.maximum.xyz-impostor.minimum.xyz)/impostor.minimum.w*exp2(mip)*2.0,1e-5);
        for(var i=0u;i<=dense;i++) {
            let t=begin+f32(i)*step;
            let p=ro+rd*t;
            let s=atlas_surface(p,view,mip);
            if !s.valid {continue;}
            let hit=t+(s.normal_depth.w-dot(p-center,v.direction.xyz))/denom;
            if hit<begin || hit>interval.y || abs(hit-t)>step+tolerance/abs(denom) {continue;}
            let refined=atlas_surface(ro+rd*hit,view,mip);
            if refined.valid && abs(refined.normal_depth.w-dot(ro+rd*hit-center,v.direction.xyz))<=tolerance {
                result=refined;result.t=hit;return result;
            }
            // A thin surface may lie between scan samples. Keep its covered
            // source texel only within one scan footprint instead of dropping it.
            if abs(hit-t)<=step {
                result=s;result.t=hit;return result;
            }
        }
        return result;
    }
    var t=max(interval.x,0.0);let steps=select(select(12u,6u,QUALITY==2u),2u,QUALITY==1u);
    let tolerance=max(length(impostor.maximum.xyz-impostor.minimum.xyz)/impostor.minimum.w*exp2(f32(mip))*3.0,1e-5);
    for(var i=0u;i<steps;i++) {
        let p=ro+rd*t;let s=atlas_surface(p,view,mip);
        if !s.valid {
            // Advance through uncovered texels rather than treating the proxy box as solid.
            t+=max((interval.y-max(interval.x,0.0))/f32(steps),tolerance);if t>interval.y {return result;}continue;
        }
        let delta=(s.normal_depth.w-dot(p-center,v.direction.xyz))/denom;
        if abs(delta)*abs(denom)<=tolerance {result=s;result.t=t;return result;}
        t=clamp(t+delta,max(interval.x,0.0),interval.y);
    }
    let p=ro+rd*t;result=atlas_surface(p,view,mip);result.t=t;
    result.valid=result.valid && abs(result.normal_depth.w-dot(p-center,v.direction.xyz))<=tolerance && t>=max(interval.x,0.0) && t<=interval.y;
    return result;
}
fn trace_impostor(ro:vec3f,rd:vec3f,mip:f32)->Surface {
    let interval=intersect_box(ro,rd);var best:Surface;best.valid=false;if interval.y<max(interval.x,0.0){return best;}
    let dir=-normalize(rd);let w=abs(dir);var axes=array<u32,3>(0u,1u,2u);
    if w[axes[1]]>w[axes[0]] {let t=axes[0];axes[0]=axes[1];axes[1]=t;}
    if w[axes[2]]>w[axes[1]] {let t=axes[1];axes[1]=axes[2];axes[2]=t;}
    if w[axes[1]]>w[axes[0]] {let t=axes[0];axes[0]=axes[1];axes[1]=t;}
    let count=select(min(QUALITY,3u),3u,impostor.views[0].direction.w>0.0);var total=0.0;
    for(var i=0u;i<count;i++) {
        let axis=axes[i];let index=axis*2u+select(1u,0u,dir[axis]>=0.0);let weight=w[axis];if weight<0.001 {continue;}
        let s=trace_view(ro,rd,interval,index,mip);if !s.valid {continue;}
        if !best.valid {best=s;total=weight;continue;}
        // Blend only nearby reconstructions of the same surface, preserving holes and silhouettes.
        let tolerance=length(impostor.maximum.xyz-impostor.minimum.xyz)*0.04;
        if abs(best.t-s.t)*length(rd)<tolerance {
            let blend=weight/(total+weight);best.base=mix(best.base,s.base,blend);best.normal_depth=mix(best.normal_depth,s.normal_depth,blend);best.material=mix(best.material,s.material,blend);best.emission=mix(best.emission,s.emission,blend);best.t=mix(best.t,s.t,blend);total+=weight;
        } else if s.t<best.t {best=s;total=weight;}
    }
    return best;
}
fn card_corner(vertex:u32)->vec2f {
    let corners=array<vec2f,6>(vec2f(-1.0,-1.0),vec2f(1.0,-1.0),vec2f(-1.0,1.0),vec2f(-1.0,1.0),vec2f(1.0,-1.0),vec2f(1.0,1.0));return corners[vertex%6u];
}
