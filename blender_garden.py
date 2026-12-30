#!/usr/bin/env python3
"""Build a portable Blender project from the Garden glTF files, or re-open and test it.
Works with 'python blender_garden.py ...' (bpy installed) or
'blender -b --python blender_garden.py -- ...'.
"""
import argparse
import json
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Matrix,Vector


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,help='Garden asset folder')
    p.add_argument('--poses',type=Path,help='Output of rebuild.py containing transform and cameras')
    p.add_argument('--check',action='store_true',help='Open the saved .blend and render lighting checks')
    p.add_argument('--samples',type=int,default=32)
    p.add_argument('--width',type=int,default=1456)
    argv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
    a=p.parse_args(argv)
    a.folder=a.folder.resolve()
    if not a.poses:a.poses=a.folder/'Quality'
    return a


def group(name,scene):
    c=bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


def load(path):
    previous=set(bpy.data.objects)
    status=bpy.ops.import_scene.gltf(filepath=str(path),merge_vertices=True,import_pack_images=True)
    if 'FINISHED' not in status:raise ValueError(path)
    return sorted(set(bpy.data.objects)-previous,key=lambda o:o.name)


def move(o,c):
    for col in list(o.users_collection):col.objects.unlink(o)
    c.objects.link(o)


def apply_frame(scene,camset,folder):
    # glTF Y-up to Blender Z-up. Dataset cameras use +Z forward, +Y down.
    frame=json.loads((folder/'transform.json').read_text())
    views=json.loads((folder/'cameras.json').read_text())
    R=np.array([[1,0,0],[0,0,-1],[0,1,0]])@np.array(frame['rotation'])
    O=np.array(frame['origin'])
    for k,title in [(55,'01  Table'),(0,'02  Reverse'),(159,'03  Elevated'),(35,'04  Side')]:
        v=views[k]
        d=bpy.data.cameras.new(title)
        o=bpy.data.objects.new(title,d)
        camset.objects.link(o)
        d.lens=float(v['K'][0][0])*36./v['width']
        d.sensor_fit='HORIZONTAL'
        d.sensor_width=36.
        d.clip_start=.025
        d.clip_end=200.
        d.display_size=.12
        d.passepartout_alpha=1.
        o['Source photo']=v['name']
        m=np.eye(4)
        m[:3,:3]=R@np.array(v['R']).T@np.diag([1.,-1.,-1.])
        m[:3,3]=R@(np.array(v['C'])-O)*frame['meters_per_unit']
        o.matrix_world=Matrix(m.tolist())
        if k==55:scene.camera=o


def light_study(s,lighting):
    s.world=bpy.data.worlds.new('Sky')
    s.world.use_nodes=True
    sky=s.world.node_tree.nodes.get('Background')
    d=bpy.data.lights.new('Sun','SUN')
    d.angle=.09
    pivot=bpy.data.objects.new('Adjust sun direction',None)
    pivot.empty_display_type='ARROWS'
    pivot.empty_display_size=.28
    lighting.objects.link(pivot)
    o=bpy.data.objects.new('Sun',d)
    o.parent=pivot
    lighting.objects.link(o)
    s.frame_start=1
    s.frame_end=4
    for k,(name,sign,alt,key,power,ambient) in enumerate([
        ('Light from left',-1,.85,(1.,.905,.78),3.5,(.35,.40,.5)),
        ('Light from right',1,.85,(1.,.905,.78),3.5,(.35,.40,.5)),
        ('Golden hour',-1,.43,(1.,.58,.27),5.2,(.18,.23,.32)),
        ('Overcast',1,.85,(1.,.905,.78),0.,(.92,.95,1.0))],1):
        light=s.camera.matrix_world.to_3x3().col[0]*sign
        light.z=alt
        o.rotation_euler=(-light).to_track_quat('-Z','Y').to_euler()
        o.location=light.normalized()*3+Vector((0.,0.,1.))
        o.keyframe_insert('rotation_euler',frame=k)
        o.keyframe_insert('location',frame=k)
        d.color=key;d.energy=power
        d.keyframe_insert('color',frame=k)
        d.keyframe_insert('energy',frame=k)
        sky.inputs['Color'].default_value=(*ambient,1.)
        sky.inputs['Color'].keyframe_insert('default_value',frame=k)
        s.timeline_markers.new(name,frame=k)
    s.frame_set(1)


def configure(s,a):
    s.render.engine='CYCLES'
    s.cycles.samples=a.samples
    s.cycles.use_denoising=True
    s.cycles.max_bounces=3
    s.cycles.sample_clamp_indirect=6
    s.cycles.seed=42
    s.render.resolution_x=a.width
    s.render.resolution_y=round(a.width*840/1297)
    s.render.resolution_percentage=100
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.compression=25
    s.render.film_transparent=False
    s.render.filepath='//Render/Garden_'
    s.unit_settings.system='METRIC'
    s.unit_settings.scale_length=1.
    s.view_settings.view_transform='Standard'
    s.view_settings.look='None'


def add_backdrop(folder,scene):
    # The file by itself is an unlit display cylinder. Use a diffuse
    # camera-only material in Cycles, so the optional fill follows the sky
    # and cannot shadow, reflect in, or indirectly illuminate the scan.
    path=folder/'Backdrop.glb'
    if not path.exists():return
    collection=group('06  Optional distant backdrop',scene)
    for o in load(path):
        move(o,collection)
        o.visible_shadow=o.visible_glossy=o.visible_diffuse=False
        o.visible_transmission=o.visible_volume_scatter=False
        o['Display only']='Photographic cylinder behind missing rays. Hide this collection to see mesh coverage.'
        mat=o.data.materials[0]
        nodes=mat.node_tree.nodes
        links=mat.node_tree.links
        tex=next(n for n in nodes if n.type=='TEX_IMAGE')
        output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL')
        for n in list(nodes):
            if n not in (tex,output):nodes.remove(n)
        diffuse=nodes.new('ShaderNodeBsdfDiffuse')
        tex.location=(-400,0)
        diffuse.location=(-50,0)
        output.location=(220,0)
        links.new(tex.outputs['Color'],diffuse.inputs['Color'])
        links.new(diffuse.outputs[0],output.inputs['Surface'])


def build(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.name='Garden'
    configure(s,a)
    props=group('01  Table and props',s)
    surround=group('02  Courtyard',s)
    lighting=group('03  Lighting',s)
    cameras=group('04  Cameras',s)
    proxy=group('05  Collision proxies',s)
    things=load(a.folder/'Garden_Relight.glb')
    for o in things:
        move(o,surround if o.name in ('Patio','Garden') else props)
        if o.type=='MESH':
            if len(o.data.uv_layers)!=1:raise ValueError(f'Missing UV map on {o.name}')
            mat=o.data.materials[0]
            nodes=mat.node_tree.nodes
            if not any(n.type=='BSDF_PRINCIPLED' for n in nodes):raise ValueError('Expected PBR')
            if any(n.type=='EMISSION' for n in nodes):raise ValueError('Unexpected emission')
            o['Reflectance']='Estimated from photos under one lighting condition'
    for o in load(a.folder/'Collision.glb'):
        move(o,proxy)
        o.display_type='WIRE'
        o.color=(.08,.62,.4,1.)
        o.hide_render=True
    proxy.hide_render=True
    proxy.hide_viewport=True
    add_backdrop(a.folder,s)
    apply_frame(s,cameras,a.poses)
    light_study(s,lighting)
    bpy.ops.object.select_all(action='DESELECT')
    vase=bpy.data.objects.get('Vase and flowers')
    if vase:
        bpy.context.view_layer.objects.active=vase
        vase.select_set(True)
    for ws in bpy.data.screens:
        for area in ws.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active
                space.overlay.show_overlays=False
                space.shading.type='MATERIAL'
                space.shading.use_scene_lights=True
                space.shading.use_scene_world=True
                space.region_3d.view_perspective='CAMERA'
                space.region_3d.view_camera_zoom=2
                space.region_3d.view_distance=2.5
                space.region_3d.view_location=(0.,0.,.7)
                space.clip_start=.01
    notes=bpy.data.texts.new('Garden | Read me')
    notes.write("""GARDEN    /    185 photographs
F12 renders the current frame. Frames 1 and 2 move the same directional
light from left to right. Frame 3 is warm low sun. Frame 4 is sky alone.
Rotate Adjust sun direction to offset all presets, or add your own lights.
Sun energy is keyed. Zero energy on frame 4 leaves the sky alone.
The presets animate Sun and the World color. Remove those keyframes
before editing across several frames. Shift+Alt+Z or the overlays icon toggles overlays.
Switch cameras using the 04 Cameras collection, then Ctrl+Numpad 0.

The estimated Base Color and Roughness textures are packed. These are
approximations. No measured material properties are available. Some lighting is retained.
Use Garden.glb for the original capture appearance. Open gaps can remain
behind objects and at the edge of the photographic coverage.
Collection 06, when present, is a removable camera-only photographic
backdrop. Disable it to see the mesh alone.
The table height is assumed to be 0.75 m. The mesh named Leg extensions
is an optional fitted repair. Collision proxies are hidden, approximate
and have no rigid-body behavior assigned.

素材来源为 Mip-NeRF 360 的 Garden。按 F12 渲染。帧 1、2 切换左右光，
帧 3 是低角度暖光，帧 4 只有环境光。灯光和世界背景使用关键帧。
旋转 Adjust sun direction 可统一调整入射方向。06 集合是可关闭的远景。
物体可分别选择。贴图已经打包。桌高假定为 75 厘米。桌腿拟合件可单独隐藏。
""")
    if any(im.source=='FILE' and not im.packed_file for im in bpy.data.images):
        bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(a.folder/'Garden.blend'),compress=True,relative_remap=False)


def check(a):
    bpy.ops.wm.open_mainfile(filepath=str(a.folder/'Garden.blend'),load_ui=False)
    s=bpy.context.scene
    files=[im for im in bpy.data.images if im.source=='FILE']
    if not files or not all(im.packed_file for im in files):raise RuntimeError('Missing packed image')
    meshes=[o for o in s.objects if o.type=='MESH' and not o.hide_render]
    cams=[o for o in s.objects if o.type=='CAMERA']
    assert len(cams)==4 and s.camera.name=='01  Table'
    layers=[o for o in meshes if o.name.startswith('Backdrop')]
    assert len(files)==2*len(meshes)-len(layers)
    assert all(not (o.visible_shadow or o.visible_diffuse or o.visible_glossy) for o in layers)
    report=dict(blender=bpy.app.version_string,packed_images=len(files),
                backdrop_layers=len(layers),objects=[dict(name=o.name,vertices=len(o.data.vertices),faces=len(o.data.polygons),
                              uv_layers=len(o.data.uv_layers)) for o in meshes],
                camera=s.camera.name,lights=[])
    out=a.folder/'Previews';out.mkdir(exist_ok=True)
    configure(s,a)
    s.render.use_persistent_data=True
    s.render.threads_mode='FIXED'
    s.render.threads=32
    for k,name in enumerate(['Light_Left','Light_Right','Golden','Overcast'],1):
        s.frame_set(k)
        sun=bpy.data.objects['Sun']
        ray=sun.matrix_world.to_quaternion()@Vector((0.,0.,-1.))
        report['lights'].append(dict(file=name+'.png',frame=k,ray=list(ray),intensity=float(sun.data.energy)))
        s.render.filepath=str(out/(name+'.png'))
        bpy.ops.render.render(write_still=True)
    x,y=report['lights'][:2]
    assert np.dot(x['ray'],y['ray'])<.2 and x['intensity']==y['intensity']
    (a.folder/'blender_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified',report)


if __name__=='__main__':
    args=options()
    (check if args.check else build)(args)
