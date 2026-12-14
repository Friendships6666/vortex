"""GPU ablations for the red DamagedHelmet decal; run from the repository root."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_gltf_compare import ASSETS, render_glb


def material_probe(mode):
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        tree = material.node_tree
        for shader in list(tree.nodes):
            if shader.type != 'BSDF_PRINCIPLED':
                continue
            def unlink(name):
                socket = shader.inputs[name]
                for link in list(socket.links):
                    tree.links.remove(link)
                return socket

            if mode in ('world_normal', 'world_normal_flat'):
                # Encode in Vortex's Y-up basis: Blender (X,Y,Z) -> (X,Z,-Y).
                normal = shader.inputs['Normal']
                source = normal.links[0].from_socket if normal.is_linked and mode == 'world_normal' else tree.nodes.new('ShaderNodeNewGeometry').outputs['Normal']
                split = tree.nodes.new('ShaderNodeSeparateXYZ')
                combined = tree.nodes.new('ShaderNodeCombineXYZ')
                tree.links.new(source, split.inputs[0])
                for index, (component, scale) in enumerate((('X', 0.5), ('Z', 0.5), ('Y', -0.5))):
                    encode = tree.nodes.new('ShaderNodeMath')
                    encode.operation = 'MULTIPLY_ADD'
                    tree.links.new(split.outputs[component], encode.inputs[0])
                    encode.inputs[1].default_value = scale
                    encode.inputs[2].default_value = 0.5
                    tree.links.new(encode.outputs[0], combined.inputs[index])
                emission = tree.nodes.new('ShaderNodeEmission')
                tree.links.new(combined.outputs[0], emission.inputs['Color'])
                for link in list(shader.outputs[0].links):
                    tree.links.new(emission.outputs[0], link.to_socket)
            elif mode == 'no_normal':
                unlink('Normal')
            elif mode == 'no_emission':
                unlink('Emission Strength').default_value = 0.0
            elif mode == 'diffuse_only':
                unlink('Metallic').default_value = 0.0
                unlink('Specular IOR Level').default_value = 0.0
            elif mode == 'base_color':
                color = shader.inputs['Base Color']
                emission = tree.nodes.new('ShaderNodeEmission')
                if color.is_linked:
                    tree.links.new(color.links[0].from_socket, emission.inputs['Color'])
                else:
                    emission.inputs['Color'].default_value = color.default_value
                for link in list(shader.outputs[0].links):
                    tree.links.new(emission.outputs[0], link.to_socket)


if __name__ == '__main__':
    Path('output').mkdir(exist_ok=True)
    name, path, _, _ = ASSETS[0]
    for mode in ('no_normal', 'no_emission', 'diffuse_only', 'base_color'):
        render_glb(f'{name}/{mode}', path, f'output/blender_DamagedHelmet_probe_{mode}.png',
                   False, controlled=True, material_probe=lambda: material_probe(mode))
