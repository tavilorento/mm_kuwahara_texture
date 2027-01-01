# Material Maker anisotropic Kuwahara: experimental Blender texture port.
# SPDX-License-Identifier: MIT
# Filter shader: Copyright (c) 2022 Garrett Gunnell.
# Material Maker adaptations: Copyright (c) 2018-present Rodolphe Suescun and contributors.
# See LICENSES.txt inside the delivered ZIP for full notices and sources.
# Standalone processing; this does not install a live material/shader node.

bl_info = {
    "name": "Material Maker Kuwahara Texture",
    "author": "tavilorento",
    "version": (1, 1, 4),
    "blender": (5, 2, 0),
    "location": "Image Editor > Sidebar > MM Kuwahara",
    "description": "Apply Material Maker's anisotropic Kuwahara to image textures",
    "category": "Image",
}

import sys

import bpy
from bpy.props import PointerProperty

from . import operators, ui
from .settings import MMK_Settings

CLASSES = (MMK_Settings, *operators.classes, *ui.classes)


def _clear_captured_on_load(_dummy=None):
    operators.CAPTURED_BUFFERS.clear()


# Persistent so Blender keeps and invokes it on .blend load instead of stripping
# non-persistent handlers during open_mainfile (guarded for plain test stand-ins).
if hasattr(bpy, 'app') and hasattr(getattr(bpy, 'app', None), 'handlers'):
    _clear_captured_on_load = bpy.app.handlers.persistent(_clear_captured_on_load)


def _own_registered_classes():
    """Registered RNA classes from THIS package (including stale ones from a reload),
    ordered for teardown (panels/operators first, PropertyGroup last).
    Never touches classes owned by another add-on with a matching class name.
    """
    pkg = __package__ or __name__
    pool = []
    for name in list(sys.modules):
        if name != pkg and not name.startswith(pkg + '.'):
            continue
        mod = sys.modules.get(name)
        if mod is None:
            continue
        for obj in list(vars(mod).values()):
            if isinstance(obj, type) and getattr(obj, 'is_registered', False):
                mod_name = getattr(obj, '__module__', '') or ''
                if mod_name == pkg or mod_name.startswith(pkg + '.'):
                    if obj not in pool:
                        pool.append(obj)
    ordered = []
    for cls in reversed(CLASSES):
        for obj in pool:
            if obj not in ordered and obj.__name__ == cls.__name__:
                ordered.append(obj)
    return ordered


def _remove_load_handler():
    while _clear_captured_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_clear_captured_on_load)


def _unregister_classes(classes):
    for cls in classes:
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass


def register():
    # Drop leftovers of an earlier registration of this package only.
    if hasattr(bpy.types.Scene, 'mm_kuwahara'):
        del bpy.types.Scene.mm_kuwahara
    _remove_load_handler()
    _unregister_classes(_own_registered_classes())

    registered = []
    attached = False
    try:
        for cls in CLASSES:
            # Track before registering so rollback also covers classes that
            # became registered in C RNA before an error surfaced.
            registered.append(cls)
            bpy.utils.register_class(cls)
        bpy.types.Scene.mm_kuwahara = PointerProperty(type=MMK_Settings)
        attached = True
        if _clear_captured_on_load not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(_clear_captured_on_load)
    except Exception:
        if attached and hasattr(bpy.types.Scene, 'mm_kuwahara'):
            del bpy.types.Scene.mm_kuwahara
        _remove_load_handler()
        _unregister_classes(reversed(registered))
        raise


def unregister():
    _remove_load_handler()
    if hasattr(bpy.types.Scene, 'mm_kuwahara'):
        del bpy.types.Scene.mm_kuwahara
    operators.CAPTURED_BUFFERS.clear()
    _unregister_classes(_own_registered_classes())
