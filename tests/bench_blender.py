import math
import os
import time
import bpy

# Clear default scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Configure Cycles OptiX GPU with identical parameters:
# 2560x1440, 16 spp, 4 max bounces, OptiX AI Denoiser
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
optix_devs = [d for d in prefs.devices if d.type == "OPTIX"]
for d in prefs.devices:
    d.use = (d.type == "OPTIX")

scene.cycles.device = "GPU"
scene.cycles.samples = 16
scene.cycles.use_adaptive_sampling = False
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 4
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPTIX"
scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

scene.render.resolution_x = 2560
scene.render.resolution_y = 1440
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = "/tmp/blender_bench_out.png"

# World: Nishita Sky
world = bpy.data.worlds.new("SkyWorld")
scene.world = world
world.use_nodes = True
wnodes = world.node_tree.nodes
wlinks = world.node_tree.links
wnodes.clear()
wout = wnodes.new("ShaderNodeOutputWorld")
wbg = wnodes.new("ShaderNodeBackground")
wsky = wnodes.new("ShaderNodeTexSky")
wsky.sky_type = "MULTIPLE_SCATTERING"
wsky.sun_elevation = math.radians(28.0)
wsky.sun_rotation = math.radians(-38.0)
wlinks.new(wsky.outputs["Color"], wbg.inputs["Color"])
wlinks.new(wbg.outputs["Background"], wout.inputs["Surface"])

# Camera
cam_data = bpy.data.cameras.new("Cam")
cam_data.lens_unit = "FOV"
cam_data.angle = math.radians(38.0)
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = (0.0, 4.2, 0.85)  # Blender Z-up
direction = (-cam_obj.location.x, -cam_obj.location.y, -0.05 - cam_obj.location.z)
from mathutils import Vector
rot_quat = Vector(direction).to_track_quat("-Z", "Y")
cam_obj.rotation_euler = rot_quat.to_euler()
scene.camera = cam_obj

tex_dir = os.path.abspath("assets/textures")

def make_pbr_mat(name, diff_file, nor_file, rough_file, metal=0.0, coat=0.0, uv_scale=(2.0, 1.0)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metal
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
    links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    def load_img(fname, colorspace):
        img = bpy.data.images.load(os.path.join(tex_dir, fname))
        img.colorspace_settings.name = colorspace
        n = nodes.new("ShaderNodeTexImage")
        n.image = img
        links.new(mapping.outputs["Vector"], n.inputs["Vector"])
        return n

    tdiff = load_img(diff_file, "sRGB")
    trough = load_img(rough_file, "Non-Color")
    tnor = load_img(nor_file, "Non-Color")
    nmap = nodes.new("ShaderNodeNormalMap")

    links.new(tdiff.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(trough.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(tnor.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

m_rust = make_pbr_mat("Rust", "rusty_metal_diff.jpg", "rusty_metal_nor.jpg", "rusty_metal_rough.jpg", metal=0.78, uv_scale=(2.0, 1.0))
m_wood = make_pbr_mat("Wood", "wood_diff.jpg", "wood_nor.jpg", "wood_rough.jpg", coat=0.45, uv_scale=(2.0, 1.0))
m_leather = make_pbr_mat("Leather", "leather_diff.jpg", "leather_nor.jpg", "leather_rough.jpg", uv_scale=(2.0, 2.0))
m_cobble = make_pbr_mat("Cobble", "cobble_diff.jpg", "cobble_nor.jpg", "cobble_rough.jpg", uv_scale=(6.0, 6.0))

for x, mat in [(-1.75, m_rust), (0.0, m_wood), (1.75, m_leather)]:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=0.75, location=(x, 0.0, 0.0))
    obj = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat)

bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0.0, 0.0, -0.75))
floor = bpy.context.active_object
floor.data.materials.append(m_cobble)

print(f"Blender {bpy.app.version_string} OptiX devices: {[d.name for d in optix_devs if d.use]}")

times_ms = []
FRAMES = 20
for f in range(FRAMES):
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    t1 = time.perf_counter()
    ms = (t1 - t0) * 1000.0
    times_ms.append(ms)
    print(f"Blender frame {f}: {ms:.2f} ms")

warm = times_ms[1:]
print(
    f"Blender Cycles OptiX 2K (2560x1440, 16 spp, 4 bounces, OptiX Denoiser): "
    f"cold={times_ms[0]:.2f} ms, warm_avg(1..19)={sum(warm)/len(warm):.2f} ms, "
    f"last5_avg={sum(times_ms[-5:])/5.0:.2f} ms, min={min(warm):.2f} ms"
)
