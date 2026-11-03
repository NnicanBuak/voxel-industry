struct CardOut {@builtin(position) position:vec4f,@location(0) world:vec3f,@location(1) @interpolate(flat) instance:u32};
@vertex fn vs_card(@builtin(vertex_index) vertex:u32,@builtin(instance_index) index:u32)->CardOut {
    let instance=card_instances[index];let center=(impostor.minimum.xyz+impostor.maximum.xyz)*0.5;let half=(impostor.maximum.xyz-impostor.minimum.xyz)*0.5;
    let corner=card_corner(vertex);var world:vec3f;
    if PLANES==1u {
        let r=length(abs(instance.model[0].xyz)*half.x+abs(instance.model[1].xyz)*half.y+abs(instance.model[2].xyz)*half.z);
        world=(instance.model*vec4f(center,1.0)).xyz+(normalize(frame.cam_right.xyz)*corner.x+normalize(frame.cam_up.xyz)*corner.y)*r;
    } else if PLANES==2u {
        // Exactly two perpendicular vertical planes, fitted to the source bounds.
        var p=center;p.y+=corner.y*half.y;
        if vertex/6u==0u {p.x+=corner.x*half.x;} else {p.z+=corner.x*half.z;}
        world=(instance.model*vec4f(p,1.0)).xyz;
    } else {
        let axis=vertex/6u;let a=(axis+1u)%3u;let b=(axis+2u)%3u;var p=center;let radius=length(half)*2.0;p[a]+=corner.x*radius;p[b]+=corner.y*radius;world=(instance.model*vec4f(p,1.0)).xyz;
    }
    var o:CardOut;o.world=world;o.position=frame.view_proj*vec4f(world-frame.cam_pos.xyz,1.0);o.instance=index;return o;
}
struct CardFragment {@location(0) color:vec4f,@builtin(frag_depth) depth:f32};
@fragment fn fs_card(v:CardOut)->CardFragment {
    let instance=card_instances[v.instance];if instance.lod.w>0.5 {discard;}
    if impostor_dither(v.position.xy,instance.lod.y)>=instance.lod.x {discard;}
    let world_rd=normalize(v.world-frame.cam_pos.xyz);let ro=(instance.inverse*vec4f(frame.cam_pos.xyz,1.0)).xyz;let rd=(instance.inverse*vec4f(world_rd,0.0)).xyz;
    var surface:Surface;
    if PLANES==2u {
        let p=(instance.inverse*vec4f(v.world,1.0)).xyz;
        let center=(impostor.minimum.xyz+impostor.maximum.xyz)*0.5;
        // Each card uses its matching baked orthographic view, including alpha.
        let on_z=abs(p.z-center.z)<abs(p.x-center.x);
        let axis=select(0u,2u,on_z);
        let index=axis*2u+select(1u,0u,ro[axis]>=center[axis]);
        surface=atlas_surface(p,index,instance.lod.z);
        surface.t=length(v.world-frame.cam_pos.xyz);
    } else {surface=trace_impostor(ro,rd,instance.lod.z);}
    if !surface.valid {discard;}
    let local=ro+rd*surface.t;let world=(instance.model*vec4f(local,1.0)).xyz;
    let clip=frame.view_proj*vec4f(world-frame.cam_pos.xyz,1.0);if clip.w<=0.0||clip.z/clip.w>1.0||clip.z/clip.w<0.0 {discard;}
    let normal=normalize((instance.normal*vec4f(normalize(surface.normal_depth.xyz),0.0)).xyz);
    var settings=impostor.settings;settings.emission.w=surface.material.w;
    let metallic=select(surface.material.y,settings.controls.x,settings.controls.x>=0.0);let roughness=select(surface.material.x,settings.controls.y,settings.controls.y>=0.0);
    var o:CardFragment;o.depth=clip.z/clip.w;o.color=shade_model_surface(surface.base,1.0,normal,normal,metallic,roughness,surface.material.z,surface.emission.rgb*settings.controls.w,world,settings);
    if impostor.settings.switches.w!=0u && !normals_debug() {let hue=instance.lod.z/ max(impostor.maximum.w-1.0,1.0);o.color=vec4f(hue,1.0-hue,0.25+0.5*fract(instance.lod.z),1.0);}
    return o;
}
