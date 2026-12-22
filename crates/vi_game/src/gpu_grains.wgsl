// Independent grain sweeps against exact terrain occupancy (27 x 8³ storage bricks).
// No global writes or atomics. All material placement is committed in CPU input order.
struct Query {
    position: vec4f,       // xyz, delta time
    velocity: vec4f,
    velocity_delta: vec4f, // xyz, world extent
    tile: vec4i,          // xyz, index
}
struct Answer { position: vec4f, velocity: vec4f }
@group(0) @binding(0) var<storage,read> queries: array<Query>;
@group(0) @binding(1) var<storage,read> occupancy: array<u32>;
@group(0) @binding(2) var<storage,read_write> answers: array<Answer>;

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) gid: vec3u) {
    let i=gid.x;
    if i>=arrayLength(&queries) {return;}
    let q=queries[i];
    var p=q.position.xyz;
    let v=q.velocity.xyz+q.velocity_delta.xyz;
    let travel=v*q.position.w;
    let steps=max(1u,u32(ceil(length(travel)/0.5)));
    // Unexpected or overlong paths are always sent back to CPU.
    var fate=3.0;
    if steps<=16u {
        let sub=travel/f32(steps);
        fate=0.0;
        for(var n=0u;n<steps;n=n+1u){
            let next=p+sub;
            let cell=vec3i(floor(next));
            if any(cell<vec3i(0)) || any(cell>=vec3i(i32(q.velocity_delta.w))) {fate=2.0;break;}
            let rel=cell-q.tile.xyz;
            if any(rel<vec3i(0)) || any(rel>=vec3i(24)) || q.tile.w<0 {fate=3.0;break;}
            let brick=rel/8;
            let inside_brick=rel%8;
            let brick_id=brick.x+brick.y*3+brick.z*9;
            let bit=inside_brick.x+inside_brick.y*8+inside_brick.z*64;
            let word=u32(q.tile.w)*432u+u32(brick_id)*16u+u32(bit)/32u;
            if word>=arrayLength(&occupancy){fate=3.0;break;}
            if (occupancy[word] & (1u << (u32(bit)%32u)))!=0u {fate=1.0;break;}
            p=next;
        }
    }
    answers[i]=Answer(vec4f(p,fate),vec4f(v,0.0));
}
