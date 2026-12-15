import math
import os
import time
import bpy
from mathutils import Vector

ASSETS = [
    ("DamagedHelmet", "assets/gltf/DamagedHelmet.glb", "output/blender_DamagedHelmet.png", True),
    ("CesiumMilkTruck", "assets/gltf/CesiumMilkTruck.glb", "output/blender_CesiumMilkTruck.png", False),
    ("MosquitoInAmber", "assets/gltf/MosquitoInAmber.glb", "output/blender_MosquitoInAmber.png", True),
    ("ToyCar", "assets/gltf/ToyCar.glb", "output/blender_ToyCar.png", True),
    ("ABeautifulGame", "assets/gltf/ABeautifulGame.glb", "output/blender_ABeautifulGame.png", True),
    ("DragonAttenuation", "assets/gltf/DragonAttenuation.glb", "output/blender_DragonAttenuation.png", True),
    ("AntiqueCamera", "assets/gltf/AntiqueCamera.glb", "output/blender_AntiqueCamera.png", True),
]


def setup_cycles_device(require_gpu=False):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_found = False
            for d in prefs.devices:
                if d.type == backend:
                    d.use = True
                    gpu_found = True
                else:
                    d.use = False
            if gpu_found:
                scene.cycles.device = "GPU"
                print(f"[Blender] Using Cycles backend: {backend}")
                return
        except Exception:
            pass
    if require_gpu:
        raise RuntimeError("Controlled comparison requires an NVIDIA GPU for Cycles")
    scene.cycles.device = "CPU"
    print("[Blender] Using Cycles backend: CPU")


def compute_scene_bounds():
    bmin = Vector((1e30, 1e30, 1e30))
    bmax = Vector((-1e30, -1e30, -1e30))
    found = False
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            for corner in obj.bound_box:
                wc = obj.matrix_world @ Vector(corner)
                bmin.x = min(bmin.x, wc.x)
                bmin.y = min(bmin.y, wc.y)
                bmin.z = min(bmin.z, wc.z)
                bmax.x = max(bmax.x, wc.x)
                bmax.y = max(bmax.y, wc.y)
                bmax.z = max(bmax.z, wc.z)
                found = True
    if not found:
        return Vector((0, 0, 0)), 1.0
    center = 0.5 * (bmin + bmax)
    ext = bmax - bmin
    radius = max(0.5 * ext.length, 1e-3)
    return center, radius


def write_vortex_display_png(exr_path, png_path):
    """Apply device/postprocess.cu's RGBA8 mapping to a scene-linear EXR."""
    import struct
    import zlib

    import numpy as np

    image = bpy.data.images.load(exr_path, check_existing=False)
    try:
        width, height = image.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    r, g, b = np.moveaxis(np.maximum(pixels.reshape(height, width, 4)[..., :3], 0), -1, 0)
    v = np.stack((0.84247906*r + 0.07843360*g + 0.07922375*b,
                  0.04232824*r + 0.87846864*g + 0.07916613*b,
                  0.04237565*r + 0.07843360*g + 0.87914297*b))
    x = np.clip((np.log2(np.maximum(v, 1e-10)) + 12.47393) / 16.5, 0, 1)
    x2 = x*x
    x4 = x2*x2
    r, g, b = 15.5*x4*x2 - 40.14*x4*x + 31.96*x4 - 6.868*x2*x + 0.4298*x2 + 0.1191*x - 0.00232
    rgb = np.clip(np.stack((1.19687901*r - 0.09802088*g - 0.09902974*b,
                            -0.05289685*r + 1.15190313*g - 0.09896118*b,
                            -0.05297164*r - 0.09804345*g + 1.15107367*b)), 0, 1)
    luma = 0.2126*rgb[0] + 0.7152*rgb[1] + 0.0722*rgb[2]
    rgb = np.clip(luma + (rgb-luma)*1.14, 0, 1)
    rgb = np.power(np.power(rgb, 2.65), 1.0/2.2)
    rgba = np.empty((height, width, 4), np.uint8)
    rgba[..., :3] = np.moveaxis((rgb*255 + 0.5).astype(np.uint8), 0, -1)
    rgba[..., 3] = 255

    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    # Blender image buffers are bottom-up. Write raw bytes to avoid a second display conversion.
    scanlines = b"".join(b"\0" + row.tobytes() for row in rgba[::-1])
    with open(png_path, "wb") as output:
        output.write(b"\x89PNG\r\n\x1a\n")
        output.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)))
        output.write(chunk(b"IDAT", zlib.compress(scanlines)))
        output.write(chunk(b"IEND", b""))


def render_glb(name, path, out_path, add_fill_light, controlled=False, material_probe=None,
               shared_sky=False, direct=False, first_surface=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles_device(require_gpu=controlled)

    bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
    scene = bpy.context.scene
    scene.frame_set(0)
    if material_probe is not None:
        material_probe()

    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 512 if shared_sky else 64 if controlled else 32
    scene.cycles.max_bounces = 0 if first_surface else 6
    scene.cycles.use_denoising = not controlled
    if controlled:
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.diffuse_bounces = 6
        scene.cycles.glossy_bounces = 6
        scene.cycles.transmission_bounces = 6
    scene.view_settings.view_transform = "AgX"

    # Physical sky matching Vortex PhysicalSky
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    if controlled:
        bg.inputs["Strength"].default_value = 1.0
        bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
        if shared_sky:
            sky = nt.nodes.new("ShaderNodeTexEnvironment")
            sky.image = bpy.data.images.load(os.path.abspath("output/cycles_sky_vortex_uv.exr"))
            sky.interpolation = "Linear"
            # Cycles' longitude convention matches the bake after (x, -z, y).
            nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
            scene.cycles.sample_clamp_indirect = 0.0
        for obj in tuple(scene.objects):
            if obj.type == "LIGHT":
                bpy.data.objects.remove(obj, do_unlink=True)
    else:
        bg.inputs["Strength"].default_value = 0.85
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_elevation = math.radians(35.0)
        sky.sun_rotation = math.radians(-35.0)
        sky.sun_intensity = 0.6
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    center, radius = compute_scene_bounds()
    # Blender is Z-up while glTF importer converts Y-up -> Z-up; match 3/4 view
    cam_pos = Vector((center.x + radius * 1.1, center.y - radius * 2.1, center.z + radius * 0.55))
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(40.0 * (960.0 / 540.0))
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(40.0) if hasattr(cam_data, "angle_y") else cam_data.angle
    if controlled:
        # Vortex uses a vertical 40° FOV; Y-up glTF -> Blender (x, -z, y).
        cam_data.lens = cam_data.sensor_height / (2.0 * math.tan(math.radians(20.0)))
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = cam_pos
    direction = (center - cam_pos).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    if direct:
        scene.cycles.samples = 128
        scene.cycles.max_bounces = 0
        bg.inputs["Color"].default_value = (0, 0, 0, 1)
        lamp = bpy.data.lights.new("Direct probe", type="SUN")
        lamp.energy = 1.0
        lamp.angle = 0.0
        obj = bpy.data.objects.new("Direct probe", lamp)
        scene.collection.objects.link(obj)
        obj.rotation_euler = Vector((0, 0.8, -0.6)).to_track_quat("-Z", "Y").to_euler()

    if add_fill_light:
        ldata = bpy.data.lights.new("Fill", type="POINT")
        ldata.energy = 180.0
        ldata.color = (1.0, 0.96, 0.90)
        ldata.shadow_soft_size = 0.4
        lobj = bpy.data.objects.new("Fill", ldata)
        scene.collection.objects.link(lobj)
        lobj.location = Vector((cam_pos.x + 1.2, cam_pos.y - 0.5, cam_pos.z + 1.0))

    if controlled:
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.filepath = os.path.abspath(os.path.splitext(out_path)[0] + ".exr")
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = os.path.abspath(out_path)

    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    ms = (time.perf_counter() - t0) * 1000.0
    if controlled:
        write_vortex_display_png(scene.render.filepath, out_path)
    print(f"[Blender Cycles] {name} (960x540, {scene.cycles.samples} spp): {ms:.2f} ms -> {out_path}")


if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    if os.environ.get("VORTEX_SOFA_COMPARE") == "1":
        name = "SheenWoodLeatherSofa"
        shared_sky = os.environ.get("VORTEX_SOFA_SHARED_SKY") == "1"
        suffix = "_shared_sky" if shared_sky else ""
        first_surface = shared_sky and os.environ.get("VORTEX_SOFA_HDRI_FIRST_SURFACE") == "1"
        if first_surface:
            suffix += "_first_surface"
        direct = os.environ.get("VORTEX_SOFA_DIRECT") == "1"
        if direct and shared_sky:
            raise ValueError("Direct and shared-sky probes are mutually exclusive")
        if direct:
            suffix += "_direct"
        mode = os.environ.get("VORTEX_HELMET_ABLATION", "")

        def disable_material_input():
            for material in bpy.data.materials:
                if material.node_tree is None:
                    continue
                for node in material.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        socket = node.inputs["Sheen Weight" if mode == "sheen" else "Normal"]
                        for link in list(socket.links):
                            material.node_tree.links.remove(link)
                        if mode == "sheen":
                            socket.default_value = 0.0

        ablate = mode in ("sheen", "normal")
        if ablate:
            suffix += "_" + mode
        render_glb(name, f"assets/gltf/{name}.glb", f"output/blender_{name}_controlled{suffix}.png",
                   False, controlled=True, shared_sky=shared_sky, direct=direct,
                   first_surface=first_surface,
                   material_probe=disable_material_input if ablate else None)
    elif os.environ.get("VORTEX_AMBER_COMPARE") == "1":
        name, path, _, _ = ASSETS[2]
        render_glb(name, path, "output/blender_MosquitoInAmber_controlled.png", False, controlled=True)
    elif os.environ.get("VORTEX_HELMET_COMPARE") == "1":
        name, path, _, _ = ASSETS[0]
        render_glb(name, path, "output/blender_DamagedHelmet_controlled.png", False, controlled=True)
    else:
        for item in ASSETS:
            render_glb(*item)
