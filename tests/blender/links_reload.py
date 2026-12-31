# Runs headlessly too: add-on operators call gpu.init() in background.
# The pointer to the original must survive saving and reopening the .blend file.
import importlib
import os
import tempfile

import numpy as np

import bpy

images_mod = importlib.import_module(os.environ["ADDON_MODULE"] + ".images")
addon_mod = importlib.import_module(os.environ["ADDON_MODULE"])
settings = bpy.context.scene.mm_kuwahara
checks = 0


def check(name, condition):
    global checks
    assert condition, name
    checks += 1
    print("PASS:", name)


src = bpy.data.images.new("reload_source", width=256, height=256, alpha=True, float_buffer=False)
src.pixels.foreach_set(np.full(256 * 256 * 4, 0.5, dtype=np.float32))
src.update()
src.use_fake_user = True
settings.image = src
settings.resolution = "256"
settings.export_resolution = "SAME"
settings.preview_size = "128"
settings.capture_buffers = True
assert bpy.ops.image.mm_kuwahara_preview() == {"FINISHED"}
assert bpy.ops.image.mm_kuwahara_filter() == {"FINISHED"}
bpy.data.images["reload_source_MM_Preview"].use_fake_user = True   # unused images are not saved
check("capture buffers populated before reload", len(addon_mod.operators.CAPTURED_BUFFERS) > 0)

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "links_reload.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)

    src = bpy.data.images.get("reload_source")
    result = bpy.data.images.get("reload_source_MM_Kuwahara")
    preview = bpy.data.images.get("reload_source_MM_Preview")
    check("source survived the reload", src is not None)
    check("result survived the reload", result is not None)
    check("preview survived the reload", preview is not None)
    check("result still points at its original", images_mod.original_of(result) == src)
    check("preview still points at its original", images_mod.original_of(preview) == src)

    src.name = "reload_source_renamed"
    check("rename after reload: result still finds the original", images_mod.original_of(result) == src)
    check("load_post cleared CAPTURED_BUFFERS on real file load",
          len(addon_mod.operators.CAPTURED_BUFFERS) == 0)
    check("load_post handler is persistent and remains registered after reload",
          hasattr(addon_mod._clear_captured_on_load, "_bpy_persistent")
          and addon_mod._clear_captured_on_load in bpy.app.handlers.load_post)

print(f"\nALL {checks} CHECKS PASSED")
