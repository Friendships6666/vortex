"""Bake comparison sky: blender -b -t 4 --python-exit-code 1 --python tests/bake_cycles_sky.py."""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=4096)
    args, _ = parser.parse_known_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    width = args.width
    if width < 64 or width % 2:
        raise ValueError("width must be even and at least 64")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(device.use for device in prefs.devices):
        raise RuntimeError("An OptiX GPU is required")
    scene.cycles.device = "GPU"
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"

    camera = bpy.data.cameras.new("Sky panorama")
    camera.type = "PANO"
    camera.panorama_type = "EQUIRECTANGULAR"
    obj = bpy.data.objects.new("Sky panorama", camera)
    scene.collection.objects.link(obj)
    scene.camera = obj
    # Blender camera axes: right = -Y, up = +Z, forward = +X.
    obj.rotation_euler = Matrix(((0, 0, -1), (-1, 0, 0), (0, 1, 0))).to_euler()

    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    background = tree.nodes.get("Background")
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    encode = tree.nodes.new("ShaderNodeVectorMath")
    encode.operation = "MULTIPLY_ADD"
    encode.inputs[1].default_value = (-0.5, -0.5, -0.5)
    encode.inputs[2].default_value = (0.5, 0.5, 0.5)
    tree.links.new(geometry.outputs["Incoming"], encode.inputs[0])
    tree.links.new(encode.outputs["Vector"], background.inputs["Color"])

    output = Path("output").resolve()
    output.mkdir(exist_ok=True)

    def render(name, size, spp):
        scene.render.resolution_x = size
        scene.render.resolution_y = size // 2
        scene.cycles.samples = spp
        path = output / name
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path), check_existing=False)
        w, h = image.size
        pixels = np.empty(w * h * 4, np.float32)
        image.pixels.foreach_get(pixels)
        bpy.data.images.remove(image)
        return pixels.reshape(h, w, 4)[::-1].copy()

    probe = render("cycles_sky_direction_probe.exr", 64, 16)
    h, w = probe.shape[:2]
    phi = ((np.arange(w) + 0.5) / w - 0.5) * math.tau
    theta = (np.arange(h) + 0.5) / h * math.pi
    # Vortex direction (x, y, z) expressed in Blender space is (x, -z, y).
    expected = 0.5 + 0.5 * np.stack((np.outer(np.sin(theta), np.cos(phi)),
                                     np.outer(np.sin(theta), -np.sin(phi)),
                                     np.broadcast_to(np.cos(theta)[:, None], (h, w))), axis=-1)
    error = np.max(np.abs(probe[..., :3] - expected))
    if error > 0.04:
        raise RuntimeError(f"Unexpected panorama orientation; max direction probe error {error:.4f}")
    print(f"Vortex orientation verified; max direction probe error {error:.4f}", flush=True)

    sky = tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(35.0)
    sky.sun_rotation = math.radians(-35.0)
    sky.sun_intensity = 0.6
    background.inputs["Strength"].default_value = 0.85
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    pixels = render("cycles_sky_vortex_uv.exr", width, 16)
    pixels[..., 3] = 1.0
    pixels.astype("<f4", copy=False).tofile(output / "cycles_sky_vortex_uv.rgba32f")
    print(f"Top-down RGBA32F: {width}x{width // 2}; peak RGB {pixels[..., :3].max():.4f}", flush=True)


if __name__ == "__main__":
    main()
