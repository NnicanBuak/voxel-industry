"""Generate small, dependency-free glTF/GLB regression assets (not Blockbench exports)."""
import base64
import json
from pathlib import Path
import struct
import zlib

ROOT = Path(__file__).resolve().parents[1] / 'assets/models'
ROOT.mkdir(parents=True, exist_ok=True)
data = bytearray()
views, accessors = [], []


def accessor(values, components, kind='f', bounds=False):
    while len(data) % 4:
        data.append(0)
    start = len(data)
    flat = [c for value in values for c in value] if components > 1 else values
    data.extend(struct.pack('<' + kind * len(flat), *flat))
    views.append(dict(buffer=0, byteOffset=start, byteLength=len(data)-start))
    item = dict(bufferView=len(views)-1, componentType={'f': 5126, 'H': 5123}[kind],
                count=len(values), type={1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}[components])
    if bounds:
        rows = values if components > 1 else [[v] for v in values]
        item.update(min=[min(v[i] for v in rows) for i in range(components)],
                    max=[max(v[i] for v in rows) for i in range(components)])
    accessors.append(item)
    return len(accessors)-1


positions, normals, uvs, indices = [], [], [], []
for normal, corners in [
    ([0, 0, 1], [(-.5, 0, .5), (.5, 0, .5), (.5, 1, .5), (-.5, 1, .5)]),
    ([0, 0, -1], [(.5, 0, -.5), (-.5, 0, -.5), (-.5, 1, -.5), (.5, 1, -.5)]),
    ([1, 0, 0], [(.5, 0, .5), (.5, 0, -.5), (.5, 1, -.5), (.5, 1, .5)]),
    ([-1, 0, 0], [(-.5, 0, -.5), (-.5, 0, .5), (-.5, 1, .5), (-.5, 1, -.5)]),
    ([0, 1, 0], [(-.5, 1, .5), (.5, 1, .5), (.5, 1, -.5), (-.5, 1, -.5)]),
    ([0, -1, 0], [(-.5, 0, -.5), (.5, 0, -.5), (.5, 0, .5), (-.5, 0, .5)]),
]:
    offset = len(positions)
    positions.extend(corners)
    normals.extend([normal]*4)
    uvs.extend([(0, 1), (1, 1), (1, 0), (0, 0)])
    indices.extend(offset+i for i in [0, 1, 2, 0, 2, 3])

attributes = dict(POSITION=accessor(positions, 3, bounds=True), NORMAL=accessor(normals, 3), TEXCOORD_0=accessor(uvs, 2))
index = accessor(indices, 1, 'H')
times = accessor([0, 1, 2], 1, bounds=True)
translations = accessor([(0, 0, 0), (1, 0, 0), (0, 0, 0)], 3)
rotations = accessor([(0, 0, 0, 1), (0, 2**-.5, 0, 2**-.5), (0, 0, 0, 1)], 4)
scales = accessor([(1, 1, 1), (1, 1.5, 1), (1, 1, 1)], 3)


def png(pixels):
    def chunk(name, content):
        return struct.pack('>I', len(content)) + name + content + struct.pack('>I', zlib.crc32(name+content))
    raw = b''.join(b'\0' + bytes(pixels[row*8:row*8+8]) for row in range(2))
    content = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
    return dict(uri='data:image/png;base64,' + base64.b64encode(content).decode())


images = [png([230, 60, 20, 255, 20, 100, 230, 255]*2),
          png([255, 100, 220, 255]*4), png([150, 128, 250, 255]*4),
          png([190, 190, 190, 255]*4), png([30, 10, 0, 255]*4)]
model = dict(asset=dict(version='2.0', generator='Voxel Industry regression fixture'),
             scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name='pivot', translation=[.25, 0, 0], children=[1]), dict(name='animated_cube', mesh=0)],
             meshes=[dict(primitives=[dict(attributes=attributes, indices=index, material=0)])],
             materials=[dict(name='PBR checker', pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicRoughnessTexture=dict(index=1), metallicFactor=.8, roughnessFactor=.7),
                             normalTexture=dict(index=2, scale=.5), occlusionTexture=dict(index=3, strength=.7), emissiveTexture=dict(index=4), emissiveFactor=[.1, .1, .1])],
             textures=[dict(source=i, sampler=0) for i in range(5)], samplers=[dict(magFilter=9728, minFilter=9728)], images=images,
             animations=[dict(name='demo', samplers=[dict(input=times, output=out, interpolation='LINEAR') for out in [translations, rotations, scales]],
                              channels=[dict(sampler=i, target=dict(node=1, path=prop)) for i, prop in enumerate(['translation', 'rotation', 'scale'])])],
             bufferViews=views, accessors=accessors)
model['buffers'] = [dict(byteLength=len(data), uri='data:application/octet-stream;base64,' + base64.b64encode(data).decode())]
(ROOT / 'animated_cube.gltf').write_text(json.dumps(model, indent=2)+'\n', encoding='utf-8')
model['buffers'] = [dict(byteLength=len(data))]
json_bytes = json.dumps(model, separators=(',', ':')).encode()
json_bytes += b' ' * (-len(json_bytes) % 4)
bin_bytes = bytes(data) + b'\0' * (-len(data) % 4)
glb = struct.pack('<III', 0x46546C67, 2, 12+8+len(json_bytes)+8+len(bin_bytes))
glb += struct.pack('<II', len(json_bytes), 0x4E4F534A) + json_bytes + struct.pack('<II', len(bin_bytes), 0x004E4942) + bin_bytes
(ROOT / 'animated_cube.glb').write_bytes(glb)
print(f'Wrote {ROOT}/animated_cube.gltf and .glb')

# Same mesh with two bones, to exercise the complete loader/CPU-skin/render path.
skin_model = json.loads(json.dumps(model))
joints = accessor([(1, 0, 0, 0) if p[1] > .5 else (0, 0, 0, 0) for p in positions], 4, 'H')
weights = accessor([(1, 0, 0, 0)] * len(positions), 4)
identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
inverse_tip = identity.copy()
inverse_tip[13] = -.5
bind = accessor([identity, inverse_tip], 16)
tip_translation = accessor([(0, .5, 0), (.3, .7, 0), (0, .5, 0)], 3)
tip_rotation = accessor([(0, 0, 0, 1), (0, 0, .38268343, .92387953), (0, 0, 0, 1)], 4)
skin_model['nodes'] = [dict(name='root', children=[1, 2]), dict(name='skinned_cube', mesh=0, skin=0),
                       dict(name='base_bone', children=[3]), dict(name='tip_bone', translation=[0, .5, 0])]
skin_model['skins'] = [dict(joints=[2, 3], inverseBindMatrices=bind)]
skin_model['meshes'][0]['primitives'][0]['attributes'].update(JOINTS_0=joints, WEIGHTS_0=weights)
skin_model['animations'] = [dict(name='bend', samplers=[dict(input=times, output=tip_translation), dict(input=times, output=tip_rotation)],
                                 channels=[dict(sampler=0, target=dict(node=3, path='translation')), dict(sampler=1, target=dict(node=3, path='rotation'))])]
skin_model.update(bufferViews=views, accessors=accessors, buffers=[dict(byteLength=len(data), uri='data:application/octet-stream;base64,' + base64.b64encode(data).decode())])
(ROOT / 'skinned_cube.gltf').write_text(json.dumps(skin_model, indent=2)+'\n', encoding='utf-8')
