"""Render the 10,000-light city scene in Blender Cycles (OPTIX GPU) for Light Tree comparison."""

import math
import struct
import time
from pathlib import Path

import bpy
from mathutils import Vector


def yup_to_zup(x: float, y: float, z: float) -> tuple[float, float, float]:
    return (x, -z, y)


def main():
    bin_path = Path("output/city10k_scene.bin")
    if not bin_path.exists():
        raise FileNotFoundError(f"Missing {bin_path}")

    data = bin_path.read_bytes()
    offset = 0

    (num_boxes,) = struct.unpack_from("<I", data, offset)
    offset += 4
    boxes = [struct.unpack_from("<10f", data, offset + i * 40) for i in range(num_boxes)]
    offset += num_boxes * 40

    (num_lights,) = struct.unpack_from("<I", data, offset)
    offset += 4
    lights = [struct.unpack_from("<8f", data, offset + i * 32) for i in range(num_lights)]
    offset += num_lights * 32

    cam_pos_y, cam_tgt_y, cam_fov = (
        struct.unpack_from("<3f", data, offset),
        struct.unpack_from("<3f", data, offset + 12),
        struct.unpack_from("<f", data, offset + 24)[0],
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("OptiX GPU required")

    scene.cycles.device = "GPU"
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.use_light_tree = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"

    # World background
    world = bpy.data.worlds.new("NightCity")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.015, 0.02, 0.035, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    # Create unit cube mesh shared across boxes
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    proto_obj = bpy.context.active_object
    base_mesh = proto_obj.data
    bpy.data.objects.remove(proto_obj, do_unlink=True)

    collection = bpy.context.collection
    for idx, (cx, cy, cz, sx, sy, sz, r, g, b, rough) in enumerate(boxes):
        mat = bpy.data.materials.new(name=f"BoxMat_{idx}")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
            bsdf.inputs["Roughness"].default_value = rough
        mesh_copy = base_mesh.copy()
        mesh_copy.materials.append(mat)
        obj = bpy.data.objects.new(f"Box_{idx}", mesh_copy)
        obj.location = yup_to_zup(cx, cy, cz)
        obj.scale = (sx, sz, sy)
        collection.objects.link(obj)

    # Create 10,000 point lights
    four_pi = 4.0 * math.pi
    for li, (lx, ly, lz, r, g, b, inten, radius) in enumerate(lights):
        ldata = bpy.data.lights.new(name=f"CityLight_{li}", type="POINT")
        ldata.color = (r, g, b)
        ldata.energy = inten * four_pi
        ldata.shadow_soft_size = radius
        lobj = bpy.data.objects.new(f"CityLight_{li}", ldata)
        lobj.location = yup_to_zup(lx, ly, lz)
        collection.objects.link(lobj)

    # Camera (match vertical FOV)
    cam_data = bpy.data.cameras.new("CityCam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(cam_fov)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 2000.0
    cam_obj = bpy.data.objects.new("CityCam", cam_data)
    cam_loc = Vector(yup_to_zup(*cam_pos_y))
    cam_tgt = Vector(yup_to_zup(*cam_tgt_y))
    cam_obj.location = cam_loc
    cam_obj.rotation_euler = (cam_tgt - cam_loc).to_track_quat("-Z", "Y").to_euler()
    collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.filepath = str(Path("output/cycles_city10k.png").resolve())
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[City10K Cycles] LightTree=ON (10,000 lights, 1920x1080, 64 spp): {dt_ms:.2f} ms")


if __name__ == "__main__":
    main()
