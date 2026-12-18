@group(3) @binding(0) var<storage, read> old_gi: array<vec4f>;
@group(3) @binding(1) var<storage, read_write> new_gi: array<vec4f>;
fn gi_random(v: u32) -> f32 {
    var x=v; x=(x^(x>>16u))*0x7feb352du; x=(x^(x>>15u))*0x846ca68bu;
    return f32(x^(x>>16u))/4294967296.0;
}
@fragment
fn fs_cached_gi(in: FullscreenOut) -> @location(0) vec4f {
    let p=vec2u(in.pos.xy); let i=cache_index(p); let r=new_hits[i];
    if (!cached_surface(r)) { new_gi[i]=vec4f(0.0); return vec4f(0.0); }
    // Far surfaces keep the plain ambient: no bounce rays for detail the LOD cells hide.
    if (is_far(distance(r.point_age.xyz, frame.cam_pos.xyz))) { new_gi[i]=vec4f(0.0); return vec4f(0.0); }
    let owner=atomicLoad(&cache_work[16u+cache_pixels()+i]);
    var history=vec4f(0.0);
    if (owner!=0xffffffffu && cache.budget.z>0.0) {
        let old=old_hits[owner];
        if (cached_surface(old) && dot(old.normal_lod.xyz,r.normal_lod.xyz)>0.9
            && length(old.point_age.xyz-r.point_age.xyz)<max(0.5,distance(r.point_age.xyz,frame.cam_pos.xyz)*pixel_angle()*2.0)) {
            history=old_gi[owner];
        }
    }
    if ((cache.state.w & 1u)!=0u && (dirty_tiles[cache_tile(p)]!=0u ||
        (history.w>0.0 && cache.state.x-u32(history.w)>4u))) {history=vec4f(0.0);}
    let seed=i*747796405u+cache.state.x*2891336453u;
    if (gi_random(seed)<cache.budget.y) {
        let n=normalize(r.normal_lod.xyz);
        let axis=select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(n.y)>0.9);
        let x=normalize(cross(n,axis)); let y=cross(n,x);
        let radius=sqrt(gi_random(seed+1u)); let angle=6.2831853*gi_random(seed+2u);
        var direction=normalize(x*(radius*cos(angle))+y*(radius*sin(angle))+n*sqrt(1.0-radius*radius));
        let geometric=cached_geometric_normal(r);
        let below=dot(direction,geometric);
        if (below<0.05) { direction=normalize(direction+geometric*(0.05-below)); }
        let origin=r.point_age.xyz+geometric*0.35;
        let hit=trace(origin,direction, min(frame.lod_distances.w,320.0),SHADOW_STEPS,
            distance(origin,frame.cam_pos.xyz),false,false);
        var incoming=vec3f(0.0);
        if (hit.hit) {
            let q=origin+direction*hit.t;
            var normal=normalize(q-frame.world.xyz);
            if (hit.axis>=0) { normal=vec3f(axis_vec(hit.axis))*select(1.0,-1.0,direction[hit.axis]>0.0); }
            let mat=materials[hit.mat];
            let geometric_hit=normal;
            normal=hit_shading_normal(hit,q,normal,distance(q,frame.cam_pos.xyz)*pixel_angle(),mat.w < -0.5);
            let visibility=sun_shadow(q+geometric_hit*0.35,distance(q,frame.cam_pos.xyz));
            incoming=mat.rgb*(vec3f(0.025)*gi_sky_visibility(q+geometric_hit*0.35)+frame.sun_dir.w*max(dot(normal,frame.sun_dir.xyz),0.0)*visibility);
            if (mat.w>0.5 && mat.w<1.5) { incoming+=mat.rgb*0.8; }
        } else {
            incoming=sky(direction)*0.12*gi_sky_visibility(origin);
        }
        let weight=select(1.0,0.125,history.w>0.0);
        history=vec4f(mix(history.rgb,clamp(incoming,vec3f(0.0),vec3f(4.0)),weight),f32(cache.state.x));
        atomicAdd(&cache_work[4],1u);
    }
    if (history.w>0.0) { atomicMax(&cache_work[6],cache.state.x-u32(history.w)); }
    new_gi[i]=history;
    // Filter only irradiance, never depth, material or primary geometry. Read the
    // previous buffer so fragment ordering cannot introduce feedback or races.
    var sum=history.rgb*select(0.0,1.0,history.w>0.0);
    var weights=select(0.0,1.0,history.w>0.0);
    if (cache.budget.z>0.0) {
        for (var j=0u;j<12u;j++) {
            let angle=f32(j)*2.3999632;
            let offset=vec2i(vec2f(cos(angle),sin(angle))*(2.0+f32(j)*0.75));
            let q=vec2i(p)+offset;
            if (any(q<vec2i(0)) || any(q>=vec2i(cache.size.xy))) {continue;}
            let neighbour=atomicLoad(&cache_work[16u+cache_pixels()+cache_index(vec2u(q))]);
            if (neighbour==0xffffffffu) {continue;}
            let surface=old_hits[neighbour]; let light=old_gi[neighbour];
            if (!cached_surface(surface) || light.w<=0.0 || cache.state.x-u32(light.w)>32u) {continue;}
            let agreement=dot(surface.normal_lod.xyz,r.normal_lod.xyz);
            let delta=surface.point_age.xyz-r.point_age.xyz;
            let footprint=max(0.25,distance(r.point_age.xyz,frame.cam_pos.xyz)*pixel_angle());
            if (agreement<0.95 || abs(dot(delta,r.normal_lod.xyz))>footprint*1.5
                || length(delta)>footprint*16.0) {continue;}
            if ((cache.state.w & 1u)!=0u && dirty_tiles[cache_tile(vec2u(q))]!=0u) {continue;}
            let weight=pow(agreement,16.0)/(1.0+dot(vec2f(offset),vec2f(offset))*0.1);
            sum+=light.rgb*weight; weights+=weight;
        }
    }
    // Only indirect diffuse light is added; direct light and primary intersections are shared.
    let albedo=materials[cached_tags(r)&255u].rgb;
    return vec4f(sum/max(weights,1e-5)*albedo*0.35,0.0);
}
