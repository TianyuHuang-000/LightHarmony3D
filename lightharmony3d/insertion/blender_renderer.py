"""
Blender (bpy) renderer for glTF / GLB objects and a reconstructed scene mesh under an HDR environment map.

Each public render_* method builds a fresh Blender scene; eval_session.EvalPassSession subclasses this class
and reuses its setup helpers inside one persistent session.
"""

import logging
import sys

import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


class BlenderRenderer:
    """Renderer using Blender for GLB objects and scene mesh."""

    def __init__(self, config=None, quiet=False):
        """Initialize Blender renderer. config: optional RenderConfig for camera_convention (opengl | blender). quiet: suppress log output."""
        self.bpy = None
        self._config = config
        self.quiet = quiet

    def _ensure_bpy(self):
        """Ensure bpy is imported with Vulkan preloading."""
        if self.bpy is not None:
            return

        # CRITICAL: Preload bpy's bundled Vulkan library BEFORE importing bpy
        import os
        import sys
        import ctypes

        try:
            import importlib.util
            bpy_spec = importlib.util.find_spec('bpy')
            if bpy_spec and bpy_spec.origin:
                bpy_dir = os.path.dirname(bpy_spec.origin)
                vulkan_lib = os.path.join(bpy_dir, 'lib', 'libvulkan.so.1')

                if os.path.exists(vulkan_lib):
                    if not self.quiet:
                        logger.info("Preloading Vulkan library: %s", vulkan_lib)
                    ctypes.CDLL(vulkan_lib, mode=ctypes.RTLD_GLOBAL)
        except Exception as e:
            if not self.quiet:
                logger.warning("Could not preload Vulkan library: %s", e)

        import bpy
        self.bpy = bpy

    def render_objects_with_hdr(self, camera_state, width, height, hdr_config,
                                 objects_data, output_path):
        """
        Render objects only with HDR lighting (no scene mesh).

        Args:
            camera_state: CameraState object
            width: Image width
            height: Image height
            hdr_config: Dictionary with HDR settings
            objects_data: List of object dictionaries with transform and file_path
            output_path: Output file path
        """
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING OBJECTS WITH HDR (NO SCENE)")
        logger.info("=" * 70)

        # Clear scene
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # Setup render engine
        render_engine = self._setup_render_engine(scene, hdr_config.get('render_engine', 'CYCLES'))
        self._setup_gpu_rendering(scene, render_engine)

        # Load GLB objects
        logger.info("Loading %d GLB object(s)...", len(objects_data))
        for i, obj_data in enumerate(objects_data):
            self._load_glb_object(scene, obj_data, i)

        # Setup HDR environment
        logger.info("Setting up HDR environment...")
        self._setup_hdr_environment(
            scene,
            hdr_config['hdr_path'],
            hdr_config.get('strength', 3.3),
            hdr_config.get('rotation', 0.0),
            hdr_config.get('colorspace', 'Linear Rec.709'),
            hdr_config.get('alpha_mode', 'STRAIGHT')
        )

        # Setup camera
        logger.info("Setting up camera...")
        self._setup_camera(scene, camera_state, width, height)

        # Configure render settings
        self._setup_render_settings(
            scene, width, height, output_path,
            hdr_config.get('samples', 128),
            render_engine
        )

        # Render
        logger.info("Rendering...")
        bpy.ops.render.render(write_still=True)
        logger.info("Render saved to: %s", output_path)

    def render_scene_with_hdr(self, camera_state, width, height, hdr_config,
                              mesh_path, output_path, use_sdf_shader=False):
        """
        Render scene mesh only with HDR lighting (no shadow catcher, direct render).

        Args:
            camera_state: CameraState object
            width: Image width
            height: Image height
            hdr_config: Dictionary with HDR settings
            mesh_path: Path to scene mesh OBJ file
            output_path: Output file path
        """
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING SCENE WITH HDR (NO OBJECTS, NO SHADOW CATCHER)")
        logger.info("=" * 70)

        # Clear scene
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # Setup render engine
        render_engine = self._setup_render_engine(scene, hdr_config.get('render_engine', 'CYCLES'))
        self._setup_gpu_rendering(scene, render_engine)

        # Load scene mesh (without shadow catcher)
        logger.info("Loading scene mesh: %s", mesh_path)
        self._load_scene_mesh(
            scene,
            mesh_path,
            enable_shadow_catcher=False,
            use_sdf_shader=use_sdf_shader,
        )

        # Setup HDR environment
        logger.info("Setting up HDR environment...")
        self._setup_hdr_environment(
            scene,
            hdr_config['hdr_path'],
            hdr_config.get('strength', 3.3),
            hdr_config.get('rotation', 0.0),
            hdr_config.get('colorspace', 'Linear Rec.709'),
            hdr_config.get('alpha_mode', 'STRAIGHT')
        )

        # Setup camera
        logger.info("Setting up camera...")
        self._setup_camera(scene, camera_state, width, height)

        # Configure render settings
        self._setup_render_settings(
            scene, width, height, output_path,
            hdr_config.get('samples', 128),
            render_engine
        )

        # Render
        logger.info("Rendering...")
        bpy.ops.render.render(write_still=True)
        logger.info("Render saved to: %s", output_path)

    def render_composite(self, camera_state, width, height, hdr_config,
                        objects_data, mesh_path, output_path):
        """
        Render full composite: objects + scene mesh with shadow catcher.

        Args:
            camera_state: CameraState object
            width: Image width
            height: Image height
            hdr_config: Dictionary with HDR settings
            objects_data: List of object dictionaries
            mesh_path: Path to scene mesh OBJ file
            output_path: Output file path
        """
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING COMPOSITE (OBJECTS + SCENE WITH SHADOW CATCHER)")
        logger.info("=" * 70)

        # Clear scene
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # Setup render engine
        render_engine = self._setup_render_engine(scene, hdr_config.get('render_engine', 'CYCLES'))
        self._setup_gpu_rendering(scene, render_engine)

        # Load scene mesh with shadow catcher
        logger.info("Loading scene mesh with shadow catcher: %s", mesh_path)
        self._load_scene_mesh(scene, mesh_path, enable_shadow_catcher=True)

        # Load GLB objects
        logger.info("Loading %d GLB object(s)...", len(objects_data))
        for i, obj_data in enumerate(objects_data):
            self._load_glb_object(scene, obj_data, i)

        # Setup HDR environment
        logger.info("Setting up HDR environment...")
        self._setup_hdr_environment(
            scene,
            hdr_config['hdr_path'],
            hdr_config.get('strength', 3.3),
            hdr_config.get('rotation', 0.0),
            hdr_config.get('colorspace', 'Linear Rec.709'),
            hdr_config.get('alpha_mode', 'STRAIGHT')
        )

        # Setup camera
        logger.info("Setting up camera...")
        self._setup_camera(scene, camera_state, width, height)

        # Configure render settings
        self._setup_render_settings(
            scene, width, height, output_path,
            hdr_config.get('samples', 128),
            render_engine
        )

        # Render
        logger.info("Rendering...")
        bpy.ops.render.render(write_still=True)
        logger.info("Render saved to: %s", output_path)

    def render_composite_sdf(self, camera_state, width, height, hdr_config,
                             objects_data, mesh_path, output_path):
        """Same as render_composite, but the scene mesh uses the light-path shader of _setup_sdf_lightpath_material."""
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING COMPOSITE SDF (OBJECTS + SCENE WITH LIGHT PATH SHADER)")
        logger.info("=" * 70)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        render_engine = self._setup_render_engine(scene, hdr_config.get('render_engine', 'CYCLES'))
        self._setup_gpu_rendering(scene, render_engine)
        logger.info("Loading scene mesh with SDF shader: %s", mesh_path)
        self._load_scene_mesh(scene, mesh_path, enable_shadow_catcher=True, use_sdf_shader=True)
        logger.info("Loading %d GLB object(s)...", len(objects_data))
        for i, obj_data in enumerate(objects_data):
            self._load_glb_object(scene, obj_data, i)
        logger.info("Setting up HDR environment...")
        self._setup_hdr_environment(scene, hdr_config['hdr_path'], hdr_config.get('strength', 3.3),
            hdr_config.get('rotation', 0.0), hdr_config.get('colorspace', 'Linear Rec.709'),
            hdr_config.get('alpha_mode', 'STRAIGHT'))
        logger.info("Setting up camera...")
        self._setup_camera(scene, camera_state, width, height)
        self._setup_render_settings(scene, width, height, output_path,
            hdr_config.get('samples', 128), render_engine)
        logger.info("Rendering...")
        bpy.ops.render.render(write_still=True)
        logger.info("Render saved to: %s", output_path)

    def render_object_visible_mask(self, camera_state, width, height,
                                   objects_data, mesh_path, output_path,
                                   samples=8):
        """Render occlusion-aware visible mask.

        Same scene setup as objects_scene_hdr but with emission materials:
        - Scene mesh -> black emission (occluder)
        - Object GLB -> white emission (visible)
        - Black world, Raw view transform, no HDR

        The result is a mask where white = visible object, black = occluded/background.
        """
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING VISIBLE MASK (emission)")

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # Cycles with minimal settings
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = False
        scene.render.film_transparent = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.resolution_percentage = 100
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.view_settings.view_transform = "Raw"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0

        # GPU
        self._setup_gpu_rendering(scene, "CYCLES")

        # Black world
        scene.world = bpy.data.worlds.new("MaskWorld")
        scene.world.use_nodes = True
        nodes = scene.world.node_tree.nodes
        links = scene.world.node_tree.links
        nodes.clear()
        bg = nodes.new(type="ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0, 0, 0, 1)
        bg.inputs["Strength"].default_value = 1.0
        out = nodes.new(type="ShaderNodeOutputWorld")
        links.new(bg.outputs["Background"], out.inputs["Surface"])

        # Load scene mesh
        self._load_scene_mesh(scene, mesh_path, enable_shadow_catcher=False, use_sdf_shader=False)

        # Assign BLACK emission to all scene meshes
        scene_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        self._assign_emission_material(scene_meshes, (0, 0, 0), "BlackEmit")

        # Load GLB objects
        for i, obj_data in enumerate(objects_data):
            self._load_glb_object(scene, obj_data, i)

        # Assign WHITE emission to object meshes (loaded after scene mesh)
        obj_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o not in scene_meshes]
        self._assign_emission_material(obj_meshes, (1, 1, 1), "WhiteEmit")

        # Camera
        self._setup_camera(scene, camera_state, width, height)

        # Render
        scene.render.filepath = str(output_path)
        bpy.ops.render.render(write_still=True)
        logger.info("Visible mask saved: %s", output_path)

    def _assign_emission_material(self, objs, color, name):
        """Assign emission material to mesh objects."""
        bpy = self.bpy
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        mat.node_tree.nodes.clear()
        emis = mat.node_tree.nodes.new(type="ShaderNodeEmission")
        emis.inputs["Color"].default_value = (*color, 1.0)
        emis.inputs["Strength"].default_value = 10.0
        out = mat.node_tree.nodes.new(type="ShaderNodeOutputMaterial")
        mat.node_tree.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        for o in objs:
            if o.type != "MESH":
                continue
            o.data.materials.clear()
            o.data.materials.append(mat)

    def render_objects_scene_hdr(self, camera_state, width, height, hdr_config,
                                  objects_data, mesh_path, output_path, use_sdf_shader=False):
        """
        Render objects + scene mesh with HDR, but WITHOUT shadow catcher.

        Args:
            camera_state: CameraState object
            width: Image width
            height: Image height
            hdr_config: Dictionary with HDR settings
            objects_data: List of object dictionaries
            mesh_path: Path to scene mesh OBJ file
            output_path: Output file path
        """
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING OBJECTS + SCENE WITH HDR (NO SHADOW CATCHER)")
        logger.info("=" * 70)

        # Clear scene
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # Setup render engine
        render_engine = self._setup_render_engine(scene, hdr_config.get('render_engine', 'CYCLES'))
        self._setup_gpu_rendering(scene, render_engine)

        # Load scene mesh WITHOUT shadow catcher
        logger.info("Loading scene mesh (no shadow catcher): %s", mesh_path)
        self._load_scene_mesh(
            scene,
            mesh_path,
            enable_shadow_catcher=False,
            use_sdf_shader=use_sdf_shader,
        )

        # Load GLB objects
        logger.info("Loading %d GLB object(s)...", len(objects_data))
        for i, obj_data in enumerate(objects_data):
            self._load_glb_object(scene, obj_data, i)

        # Setup HDR environment
        logger.info("Setting up HDR environment...")
        self._setup_hdr_environment(
            scene,
            hdr_config['hdr_path'],
            hdr_config.get('strength', 3.3),
            hdr_config.get('rotation', 0.0),
            hdr_config.get('colorspace', 'Linear Rec.709'),
            hdr_config.get('alpha_mode', 'STRAIGHT')
        )

        # Setup camera
        logger.info("Setting up camera...")
        self._setup_camera(scene, camera_state, width, height)

        # Configure render settings
        self._setup_render_settings(
            scene, width, height, output_path,
            hdr_config.get('samples', 128),
            render_engine
        )

        # Render
        logger.info("Rendering...")
        bpy.ops.render.render(write_still=True)
        logger.info("Render saved to: %s", output_path)

    def render_object_mask(self, camera_state, width, height, objects_data, output_path):
        """
        Render object mask (white objects on black background).

        Args:
            camera_state: CameraState object
            width: Image width
            height: Image height
            objects_data: List of object dictionaries
            output_path: Output file path
        """
        self._ensure_bpy()
        bpy = self.bpy
        logger.info("RENDERING OBJECT MASK")
        logger.info("=" * 70)

        # Clear scene
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # Setup render engine (use CYCLES for better compatibility)
        render_engine = self._setup_render_engine(scene, 'CYCLES')
        self._setup_gpu_rendering(scene, render_engine)

        # Load GLB objects
        logger.info("Loading %d GLB object(s)...", len(objects_data))
        for i, obj_data in enumerate(objects_data):
            self._load_glb_object(scene, obj_data, i)

        # Override all object materials to pure white emission
        logger.info("Setting up mask materials (white on black)...")
        for obj in bpy.data.objects:
            if obj.type == 'MESH':
                # Create white emission material
                mat = bpy.data.materials.new(name="MaskMaterial")
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                links = mat.node_tree.links

                nodes.clear()

                # Emission shader (pure white)
                emission = nodes.new(type='ShaderNodeEmission')
                emission.inputs['Color'].default_value = (1, 1, 1, 1)  # White
                emission.inputs['Strength'].default_value = 1.0

                output = nodes.new(type='ShaderNodeOutputMaterial')
                links.new(emission.outputs['Emission'], output.inputs['Surface'])

                # Assign material
                obj.data.materials.clear()
                obj.data.materials.append(mat)

        # Setup camera
        logger.info("Setting up camera...")
        self._setup_camera(scene, camera_state, width, height)

        # Configure render settings for mask
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.filepath = str(output_path)
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'BW'  # Black and white
        scene.render.film_transparent = False  # We'll use black background instead

        # Set black background
        if scene.world is None:
            scene.world = bpy.data.worlds.new("World")
        scene.world.use_nodes = True
        world_nodes = scene.world.node_tree.nodes
        world_nodes.clear()
        bg = world_nodes.new(type='ShaderNodeBackground')
        bg.inputs['Color'].default_value = (0, 0, 0, 1)  # Black
        bg.inputs['Strength'].default_value = 1.0
        output = world_nodes.new(type='ShaderNodeOutputWorld')
        scene.world.node_tree.links.new(bg.outputs['Background'], output.inputs['Surface'])

        # Set samples for Cycles
        scene.cycles.samples = 1  # Just 1 sample needed for mask

        # Render
        logger.info("Rendering mask...")
        bpy.ops.render.render(write_still=True)
        logger.info("Mask saved to: %s", output_path)

    def _setup_render_engine(self, scene, render_engine):
        """Setup and auto-detect render engine."""
        bpy = self.bpy

        if render_engine in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
            try:
                scene.render.engine = 'BLENDER_EEVEE_NEXT'
                render_engine = 'BLENDER_EEVEE_NEXT'
                logger.info("Using render engine: BLENDER_EEVEE_NEXT (Blender 4.2+)")
            except TypeError:
                try:
                    scene.render.engine = 'BLENDER_EEVEE'
                    render_engine = 'BLENDER_EEVEE'
                    logger.info("Using render engine: BLENDER_EEVEE (Blender 2.8-4.1)")
                except TypeError as e:
                    logger.error("Neither EEVEE variant is available: %s", e)
                    raise
        else:
            scene.render.engine = render_engine
            logger.info("Using render engine: %s", render_engine)

        return render_engine

    def _setup_gpu_rendering(self, scene, render_engine):
        """Setup GPU rendering for Cycles or configure EEVEE."""
        bpy = self.bpy

        if render_engine == 'CYCLES':
            prefs = bpy.context.preferences
            cprefs = prefs.addons['cycles'].preferences

            gpu_devices = []
            # On Linux prefer CUDA over OPTIX to avoid segfault (OptiX can core dump e.g. when libnvidia-gl is missing or in headless)
            device_order = ['CUDA', 'OPTIX', 'METAL', 'HIP'] if sys.platform == 'linux' else ['OPTIX', 'CUDA', 'METAL', 'HIP']
            for device_type in device_order:
                try:
                    cprefs.compute_device_type = device_type
                    cprefs.get_devices()

                    for device in cprefs.devices:
                        if device.type == device_type:
                            device.use = True
                            gpu_devices.append((device.name, device.type))

                    if gpu_devices:
                        logger.info("Using %s GPU rendering", device_type)
                        break

                except Exception:
                    continue

            if gpu_devices:
                scene.cycles.device = 'GPU'
            else:
                scene.cycles.device = 'CPU'
                logger.warning("No GPU found, using CPU")

        elif render_engine in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE'):
            logger.info("EEVEE configured - requires OpenGL context")

    def _load_scene_mesh(self, scene, mesh_path, enable_shadow_catcher=True, use_sdf_shader=False):
        """Load the scene mesh (OBJ / PLY) and optionally apply the ray-type dependent light-path shader (use_sdf_shader)."""
        bpy = self.bpy
        try:
            mesh_path = Path(mesh_path)
            suffix = mesh_path.suffix.lower()
            if suffix == ".ply":
                # Blender 4+/5 uses wm.ply_import, older versions may provide import_mesh.ply
                try:
                    bpy.ops.wm.ply_import(filepath=str(mesh_path))
                except Exception:
                    bpy.ops.import_mesh.ply(filepath=str(mesh_path))
            else:
                try:
                    bpy.ops.import_scene.obj(filepath=str(mesh_path))
                except AttributeError:
                    bpy.ops.wm.obj_import(filepath=str(mesh_path))
            mesh_obj = None
            for obj in bpy.context.selected_objects:
                if obj.type == 'MESH':
                    mesh_obj = obj
                    break
            if mesh_obj is None:
                for obj in bpy.data.objects:
                    if obj.type == 'MESH' and obj.name != 'Camera':
                        mesh_obj = obj
                        break
            if mesh_obj:
                logger.info("Mesh loaded: %s", mesh_obj.name)
                rot_deg = [np.degrees(r) for r in mesh_obj.rotation_euler]
                if any(abs(r - 90) < 1 or abs(r + 90) < 1 for r in rot_deg):
                    mesh_obj.rotation_euler = (0, 0, 0)
                if use_sdf_shader:
                    self._setup_sdf_lightpath_material(mesh_obj)
                    logger.info("SDF Light Path shader applied on: %s", mesh_obj.name)
                    # Respect caller mode:
                    # - scene_hdr / objects_scene_hdr should stay non-shadow-catcher
                    # - composite paths enable shadow catcher explicitly
                    if enable_shadow_catcher:
                        mesh_obj.is_shadow_catcher = True
                        logger.info("Shadow Catcher enabled on SDF mesh: %s", mesh_obj.name)
                    else:
                        mesh_obj.is_shadow_catcher = False
                        logger.info("Shadow Catcher disabled on SDF mesh: %s", mesh_obj.name)
                else:
                    if enable_shadow_catcher:
                        mesh_obj.is_shadow_catcher = True
                        logger.info("Shadow Catcher enabled on: %s", mesh_obj.name)
                    self._setup_vertex_color_material(mesh_obj)
                mesh_obj.visible_shadow = True
        except Exception as e:
            logger.error("Mesh loading failed: %s", e)
            import traceback
            traceback.print_exc()

    def _load_glb_object(self, scene, obj_data, index):
        """Load GLB object."""
        bpy = self.bpy

        glb_path = obj_data['file_path']
        bpy.ops.import_scene.gltf(filepath=str(glb_path))

        glb_obj = None
        for obj in bpy.context.selected_objects:
            if obj.type == 'MESH' or obj.type == 'EMPTY':
                glb_obj = obj
                break

        if glb_obj is None:
            logger.warning("Failed to import GLB: %s", glb_path)
            return

        logger.info("GLB imported: %s", glb_obj.name)

        # Clear the 90 deg X-axis rotation added by Blender's glTF importer
        glb_obj.rotation_mode = 'QUATERNION'
        glb_obj.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)

        # Apply transform
        position = obj_data['position']
        rotation = obj_data['rotation']
        scale = obj_data['scale']

        glb_obj.location = tuple(position)
        glb_obj.rotation_mode = 'QUATERNION'
        glb_obj.rotation_quaternion = tuple(rotation)
        glb_obj.scale = (scale, scale, scale)

        # Fix materials and enable shadows
        mesh_objects = []
        if glb_obj.type == 'MESH':
            mesh_objects.append(glb_obj)
        for child in glb_obj.children:
            if child.type == 'MESH':
                mesh_objects.append(child)

        for mesh_obj in mesh_objects:
            self._fix_material_alpha(mesh_obj)
            mesh_obj.visible_shadow = True

    def _setup_vertex_color_material(self, mesh_obj):
        """Setup material for mesh using vertex colors."""
        bpy = self.bpy
        mesh = mesh_obj.data

        # Find color attribute
        vertex_color_attr = None
        if hasattr(mesh, 'color_attributes'):
            for attr in mesh.color_attributes:
                if vertex_color_attr is None and attr.domain == 'POINT':
                    vertex_color_attr = attr.name
                elif vertex_color_attr is None:
                    vertex_color_attr = attr.name

        if not vertex_color_attr:
            logger.warning("No vertex colors found, using default gray material")
            return

        # Create material with vertex color nodes
        mesh.materials.clear()
        material = bpy.data.materials.new(name=f"{mesh_obj.name}_VertexColor")
        material.use_nodes = True
        mesh.materials.append(material)

        nodes = material.node_tree.nodes
        links = material.node_tree.links
        nodes.clear()

        # Create shader nodes
        attribute_node = nodes.new(type='ShaderNodeAttribute')
        attribute_node.location = (-400, 100)
        attribute_node.attribute_name = vertex_color_attr

        principled = nodes.new(type='ShaderNodeBsdfPrincipled')
        principled.location = (0, 100)
        principled.inputs['Roughness'].default_value = 0.5
        principled.inputs['Metallic'].default_value = 0.0

        output = nodes.new(type='ShaderNodeOutputMaterial')
        output.location = (300, 100)

        # Connect nodes
        links.new(attribute_node.outputs['Color'], principled.inputs['Base Color'])
        links.new(principled.outputs['BSDF'], output.inputs['Surface'])

        material.blend_method = 'HASHED'

    def _setup_sdf_lightpath_material(self, mesh_obj, vertex_color_attr=None):
        """Ray-type dependent scene-mesh material: vertex colour -> Principled BSDF, mixed with a Transparent BSDF by the factor
        (Is Shadow Ray + Is Diffuse Ray).  Camera and glossy rays see the vertex-coloured surface; shadow and diffuse rays pass
        through it, so the mesh receives the inserted object's shadow without blocking the environment map that already contains
        the surrounding scene."""
        bpy = self.bpy
        mesh = mesh_obj.data
        if vertex_color_attr is None:
            vertex_color_attr = mesh.color_attributes[0].name if (hasattr(mesh, 'color_attributes') and mesh.color_attributes) else "Col"
        mesh.materials.clear()
        mat = bpy.data.materials.new(name=f"{mesh_obj.name}_SDFLightPath")
        mat.use_nodes = True
        mesh.materials.append(mat)
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        principled = nodes.new(type='ShaderNodeBsdfPrincipled')
        principled.location = (-240, 0)
        principled.inputs['Roughness'].default_value = 0.5
        principled.inputs['Metallic'].default_value = 0.0
        attr = nodes.new(type='ShaderNodeAttribute')
        attr.location = (-460, -220)
        attr.attribute_name = vertex_color_attr
        links.new(attr.outputs['Color'], principled.inputs['Base Color'])
        transparent = nodes.new(type='ShaderNodeBsdfTransparent')
        transparent.location = (-80, 100)
        mix = nodes.new(type='ShaderNodeMixShader')
        mix.location = (130, 180)
        light_path = nodes.new(type='ShaderNodeLightPath')
        light_path.location = (-410, 120)
        math_add = nodes.new(type='ShaderNodeMath')
        math_add.location = (-230, 176)
        math_add.operation = 'ADD'
        math_add.inputs[0].default_value = 0.5
        math_add.inputs[1].default_value = 0.5
        links.new(light_path.outputs['Is Shadow Ray'], math_add.inputs[0])
        links.new(light_path.outputs['Is Diffuse Ray'], math_add.inputs[1])
        links.new(math_add.outputs['Value'], mix.inputs['Factor'])
        links.new(principled.outputs['BSDF'], mix.inputs[1])
        links.new(transparent.outputs['BSDF'], mix.inputs[2])
        out = nodes.new(type='ShaderNodeOutputMaterial')
        out.location = (320, 200)
        links.new(mix.outputs['Shader'], out.inputs['Surface'])
        mat.blend_method = 'HASHED'
        mesh_obj.visible_shadow = True

    def _fix_material_alpha(self, mesh_obj):
        """Fix material alpha channel."""
        bpy = self.bpy

        if not mesh_obj.data.materials:
            return

        for mat in mesh_obj.data.materials:
            if not mat or not mat.use_nodes:
                continue

            nodes = mat.node_tree.nodes

            output_node = None
            for node in nodes:
                if node.type == 'OUTPUT_MATERIAL':
                    output_node = node
                    break

            if output_node is None:
                continue

            surface_input = output_node.inputs['Surface']
            if not surface_input.is_linked:
                continue

            shader_node = surface_input.links[0].from_node

            if shader_node.type == 'BSDF_PRINCIPLED':
                if 'Alpha' in shader_node.inputs:
                    alpha_input = shader_node.inputs['Alpha']
                    if not alpha_input.is_linked:
                        alpha_input.default_value = 1.0

            mat.blend_method = 'HASHED'

    def _setup_hdr_environment(self, scene, hdr_path, strength, rotation_z,
                              colorspace, alpha_mode):
        """Setup HDR environment map. If hdr_path is empty, leave world without HDRI."""
        bpy = self.bpy
        import math

        if not hdr_path or not str(hdr_path).strip():
            # No path: use a constant grey world so that renders without an HDRI are not black
            world = scene.world
            if world is None:
                world = bpy.data.worlds.new("World")
                scene.world = world
            world.use_nodes = True
            nodes = world.node_tree.nodes
            links = world.node_tree.links
            nodes.clear()
            bg = nodes.new(type='ShaderNodeBackground')
            bg.location = (0, 300)
            bg.inputs['Color'].default_value = (0.2, 0.2, 0.22, 1.0)
            bg.inputs['Strength'].default_value = float(strength) if strength else 0.4
            out = nodes.new(type='ShaderNodeOutputWorld')
            out.location = (200, 300)
            links.new(bg.outputs['Background'], out.inputs['Surface'])
            return

        world = scene.world
        if world is None:
            world = bpy.data.worlds.new("World")
            scene.world = world

        world.use_nodes = True
        nodes = world.node_tree.nodes
        links = world.node_tree.links

        nodes.clear()

        # Add nodes
        tex_coord = nodes.new(type='ShaderNodeTexCoord')
        tex_coord.location = (-600, 300)

        mapping = nodes.new(type='ShaderNodeMapping')
        mapping.location = (-400, 300)
        mapping.inputs['Rotation'].default_value[2] = math.radians(rotation_z)

        env_tex = nodes.new(type='ShaderNodeTexEnvironment')
        env_tex.location = (-200, 300)
        env_tex.image = bpy.data.images.load(str(hdr_path))
        # Blender 5.x removed the colour space name "Linear"; Linear Rec.709 is the equivalent
        cs = colorspace if colorspace != "Linear" else "Linear Rec.709"
        env_tex.image.colorspace_settings.name = cs
        env_tex.image.alpha_mode = alpha_mode

        background = nodes.new(type='ShaderNodeBackground')
        background.location = (0, 300)
        background.inputs['Strength'].default_value = strength

        output = nodes.new(type='ShaderNodeOutputWorld')
        output.location = (200, 300)

        # Connect nodes
        links.new(tex_coord.outputs['Generated'], mapping.inputs['Vector'])
        links.new(mapping.outputs['Vector'], env_tex.inputs['Vector'])
        links.new(env_tex.outputs['Color'], background.inputs['Color'])
        links.new(background.outputs['Background'], output.inputs['Surface'])

    def _setup_camera(self, scene, camera_state, width, height):
        """Setup camera from camera state."""
        bpy = self.bpy
        import mathutils

        camera_data = bpy.data.cameras.new(name="Camera")
        camera_obj = bpy.data.objects.new("Camera", camera_data)
        scene.collection.objects.link(camera_obj)
        scene.camera = camera_obj

        c2w = np.array(camera_state.c2w, dtype=np.float64)

        # When camera_convention is "blender", c2w is already in Blender space (no correction).
        # Otherwise (opengl): apply OpenGL -> Blender conversion.
        convention = "opengl"
        if self._config is not None and getattr(self._config, "config", None):
            convention = self._config.config.get("scene", {}).get("camera_convention", "opengl")
        if convention == "blender":
            c2w_blender = c2w
        else:
            camera_correction = np.array([
                [1.0,  0.0,  0.0,  0.0],
                [0.0, -1.0,  0.0,  0.0],
                [0.0,  0.0, -1.0,  0.0],
                [0.0,  0.0,  0.0,  1.0]
            ], dtype=np.float64)
            c2w_blender = c2w @ camera_correction

        # Set matrix_world
        camera_obj.matrix_world = mathutils.Matrix([
            [c2w_blender[0, 0], c2w_blender[0, 1], c2w_blender[0, 2], c2w_blender[0, 3]],
            [c2w_blender[1, 0], c2w_blender[1, 1], c2w_blender[1, 2], c2w_blender[1, 3]],
            [c2w_blender[2, 0], c2w_blender[2, 1], c2w_blender[2, 2], c2w_blender[2, 3]],
            [c2w_blender[3, 0], c2w_blender[3, 1], c2w_blender[3, 2], c2w_blender[3, 3]],
        ])

        # Set FOV (vertical)
        camera_data.sensor_fit = 'VERTICAL'
        camera_data.angle = camera_state.fov

        # Set clip planes
        camera_data.clip_start = 0.01
        camera_data.clip_end = 1000.0

        logger.info("Camera FOV: %.2f°", np.degrees(camera_state.fov))
        logger.info("Camera position: %s", camera_obj.location)

    def _setup_render_settings(self, scene, width, height, output_path, samples, engine):
        """Configure render settings."""
        bpy = self.bpy

        scene.render.engine = engine

        if engine == 'CYCLES':
            scene.cycles.samples = samples

            # Adaptive sampling: most pixels stop early, which shortens render time considerably
            scene.cycles.use_adaptive_sampling = True
            scene.cycles.adaptive_threshold = 0.01
            scene.cycles.adaptive_min_samples = 16

            # Denoiser: OptiX if available, otherwise OpenImageDenoise
            scene.cycles.use_denoising = True
            try:
                scene.cycles.denoiser = 'OPTIX'
                scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
            except Exception:
                if hasattr(scene.cycles, 'denoiser'):
                    scene.cycles.denoiser = 'OPENIMAGEDENOISE'

            # Light-path bounce limits (chosen for indoor scenes)
            scene.cycles.max_bounces = 8
            scene.cycles.diffuse_bounces = 4
            scene.cycles.glossy_bounces = 4
            scene.cycles.transmission_bounces = 8
            scene.cycles.volume_bounces = 0
            scene.cycles.transparent_max_bounces = 8

            # Persistent data: keep the BVH between renders of the same session
            scene.render.use_persistent_data = True

        elif engine in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE'):
            if hasattr(scene, 'eevee'):
                if hasattr(scene.eevee, 'taa_render_samples'):
                    scene.eevee.taa_render_samples = samples
                elif hasattr(scene.eevee, 'render_samples'):
                    scene.eevee.render_samples = samples

        # Transparent background
        scene.render.film_transparent = True

        # RGBA output
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA'
        scene.render.image_settings.color_depth = '8'
        scene.render.filepath = str(output_path)

        # Resolution
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.resolution_percentage = 100

        # Color management
        scene.view_settings.view_transform = 'AgX'
        scene.view_settings.look = 'None'
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.display_settings.display_device = 'sRGB'
