struct ShadowProjection {matrix:mat4x4f,origin:vec4f,params:vec4f};
@group(0) @binding(0) var<uniform> shadow_projection:ShadowProjection;
struct ShadowCardOut {@builtin(position) position:vec4f,@location(0) world:vec3f,@location(1) @interpolate(flat) instance:u32};
fn sun_direction()->vec3f {let m=shadow_projection.matrix;return -normalize(vec3f(m[0].z,m[1].z,m[2].z));}
@vertex fn vs_shadow_card(@builtin(vertex_index) vertex:u32,@builtin(instance_index) index:u32)->ShadowCardOut {
    let instance=card_instances[index];let center=(impostor.minimum.xyz+impostor.maximum.xyz)*0.5;let half=(impostor.maximum.xyz-impostor.minimum.xyz)*0.5;
    let radius=length(abs(instance.model[0].xyz)*half.x+abs(instance.model[1].xyz)*half.y+abs(instance.model[2].xyz)*half.z);
    let m=shadow_projection.matrix;let right=normalize(vec3f(m[0].x,m[1].x,m[2].x));let up=normalize(vec3f(m[0].y,m[1].y,m[2].y));let corner=card_corner(vertex);
    let world=(instance.model*vec4f(center,1.0)).xyz+(right*corner.x+up*corner.y)*radius;
    var o:ShadowCardOut;o.position=m*vec4f(world-shadow_projection.origin.xyz,1.0);o.world=world;o.instance=index;return o;
}
@fragment fn fs_shadow_card(v:ShadowCardOut)->@builtin(frag_depth) f32 {
    let instance=card_instances[v.instance];if impostor_dither(v.position.xy,instance.lod.y)>=instance.lod.x {discard;}
    let sun=sun_direction();let half=(impostor.maximum.xyz-impostor.minimum.xyz)*0.5;
    let radius=length(abs(instance.model[0].xyz)*half.x+abs(instance.model[1].xyz)*half.y+abs(instance.model[2].xyz)*half.z);
    let ro=(instance.inverse*vec4f(v.world+sun*radius*2.0,1.0)).xyz;let rd=(instance.inverse*vec4f(-sun,0.0)).xyz;
    // Light-space footprint is independent of camera LOD, so camera motion cannot dissolve shadows.
    let local_per_shadow_pixel=length((instance.inverse*vec4f(sun,0.0)).xyz)*2.0/(shadow_projection.params.y*length(vec3f(shadow_projection.matrix[0].x,shadow_projection.matrix[1].x,shadow_projection.matrix[2].x)));
    let texels_per_unit=impostor.minimum.w/max(length(impostor.maximum.xyz-impostor.minimum.xyz),1e-6);
    let mip=clamp(log2(max(local_per_shadow_pixel*texels_per_unit,1.0)),0.0,impostor.maximum.w-1.0);
    let s=trace_impostor(ro,rd,mip);if !s.valid {discard;}
    let world=(instance.model*vec4f(ro+rd*s.t,1.0)).xyz;let clip=shadow_projection.matrix*vec4f(world-shadow_projection.origin.xyz,1.0);
    return clamp(clip.z/clip.w,0.0,1.0);
}
