# Runs the real GPU filter on tiny images (works headlessly: operators call gpu.init()).
import importlib
import os
import tempfile
import types

import numpy as np

import bpy

SIZE = 128
checks = 0
settings = bpy.context.scene.mm_kuwahara


def check(name, condition):
    global checks
    assert condition, name
    checks += 1
    print("PASS:", name)


def make_source(name, pixels, float_buffer=False, size=(SIZE, SIZE)):
    image = bpy.data.images.new(name, width=size[0], height=size[1], alpha=True, float_buffer=float_buffer)
    image.pixels.foreach_set(np.asarray(pixels, dtype=np.float32).reshape(-1))
    image.update()
    return image


def pixels_of(image):
    values = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(image.size[1], image.size[0], 4)


def byte_exact(values):
    """Pixel values that came from 8-bit bytes (k / 255)."""
    return float(np.abs(values * 255.0 - np.rint(values * 255.0)).max())


def run_filter(source):
    settings.image = source
    settings.resolution = str(SIZE)
    settings.export_resolution = "SAME"
    settings.size = 2
    settings.capture_buffers = True
    result = bpy.ops.image.mm_kuwahara_filter()
    return result, settings.output_image


# Pixel values the filter can represent exactly: whole bytes.
flat = np.empty((SIZE, SIZE, 4), dtype=np.float32)
flat[:] = np.round(np.array([0.5, 0.25, 0.75, 1.0]) * 255) / 255

edge = np.empty((SIZE, SIZE, 4), dtype=np.float32)
edge[:, :SIZE // 2] = np.round(np.array([0.1, 0.1, 0.1, 1.0]) * 255) / 255
edge[:, SIZE // 2:] = np.round(np.array([0.9, 0.9, 0.9, 1.0]) * 255) / 255

rng = np.random.default_rng(3)
noise = (rng.integers(0, 256, (SIZE, SIZE, 4)) / 255.0).astype(np.float32)
noise[..., 3] = 1.0

# --- a flat image stays flat (within the byte truncation Material Maker applies)
source = make_source("flat", flat)
result, output = run_filter(source)
check("flat image: filter finishes", result == {"FINISHED"})
check("flat image: an output image was created", output is not None and output.size[:] == (SIZE, SIZE))
values = pixels_of(output)
check("flat image: output is finite and in range", bool(np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1))
check("flat image: colors stay within 2 bytes of the source",
      float(np.abs(values[..., :3] - flat[..., :3]).max()) <= 2 / 255 + 1e-6)
check("flat image: alpha is opaque", float(values[..., 3].min()) == 1.0)
check("flat image: output values are whole bytes", byte_exact(values) < 1e-3)
check("flat image: the source image is untouched", np.array_equal(pixels_of(source), flat))

# --- a hard edge stays sharp and the flat areas stay put
source = make_source("edge", edge)
result, output = run_filter(source)
check("edge image: filter finishes", result == {"FINISHED"})
values = pixels_of(output)
row = values[SIZE // 2, :, 0]
check("edge image: left area keeps its color", abs(row[SIZE // 4] - edge[0, 0, 0]) <= 2 / 255 + 1e-6)
check("edge image: right area keeps its color", abs(row[3 * SIZE // 4] - edge[0, SIZE - 1, 0]) <= 2 / 255 + 1e-6)
check("edge image: the edge stays sharp (no gray ramp)", row[SIZE // 2 - 1] < 0.3 and row[SIZE // 2] > 0.7)

# --- noise: filtered, deterministic, and made of whole bytes
source = make_source("noise", noise)
result, first = run_filter(source)
check("noise image: filter finishes", result == {"FINISHED"})
first_values = pixels_of(first).copy()
check("noise image: output differs from the source", float(np.abs(first_values - noise).max()) > 4 / 255)
check("noise image: output is finite and in range",
      bool(np.isfinite(first_values).all() and first_values.min() >= 0 and first_values.max() <= 1))
check("noise image: output values are whole bytes", byte_exact(first_values) < 1e-3)
result, second = run_filter(source)
check("noise image: running twice gives identical pixels", np.array_equal(pixels_of(second), first_values))

# --- rejected inputs fail with a clear message and create nothing
before = len(bpy.data.images)
tall = make_source("tall", np.zeros((64, 32, 4), dtype=np.float32), size=(32, 64))
settings.image = tall
try:
    bpy.ops.image.mm_kuwahara_filter()
except RuntimeError as error:
    check("non-square image is rejected with a clear message", "square" in str(error))
else:
    check("non-square image is rejected with a clear message", False)

floating = make_source("floating", np.zeros((SIZE, SIZE, 4), dtype=np.float32), float_buffer=True)
settings.image = floating
try:
    bpy.ops.image.mm_kuwahara_filter()
except RuntimeError as error:
    check("float image is rejected with a clear message", "float" in str(error).lower())
else:
    check("float image is rejected with a clear message", False)

check("rejected inputs create no output image", len(bpy.data.images) == before + 2)

# --- safe poll(), pixel budget boundary, headless Preview ---------------------
addon_module = os.environ.get("ADDON_MODULE", "mm_kuwahara_texture")
ops_mod = importlib.import_module(addon_module + ".operators")
images_mod = importlib.import_module(addon_module + ".images")
FilterCls, PreviewCls = ops_mod.MMK_OT_Filter, ops_mod.MMK_OT_Preview
check("filter/preview poll() safely return False without scene or settings",
      FilterCls.poll(types.SimpleNamespace()) is False
      and FilterCls.poll(types.SimpleNamespace(scene=types.SimpleNamespace())) is False
      and PreviewCls.poll(types.SimpleNamespace()) is False
      and PreviewCls.poll(types.SimpleNamespace(scene=types.SimpleNamespace())) is False)
check("bpy.ops filter/preview poll() True when settings exist",
      bool(bpy.ops.image.mm_kuwahara_filter.poll() and bpy.ops.image.mm_kuwahara_preview.poll()))


class BudgetSource(dict):
    has_data = True
    source = "FILE"
    is_float = False
    channels = 4
    alpha_mode = "STRAIGHT"
    name = "budget_fake"
    colorspace_settings = types.SimpleNamespace(name="sRGB")

    def __init__(self, size):
        super().__init__()
        self.size = size

    @property
    def pixels(self):
        raise AssertionError("pixel buffer must not be read for budget validation")


images_before_budget = len(bpy.data.images)
at_budget, over_budget = BudgetSource((8192, 8192)), BudgetSource((8193, 8193))
check("8192x8192 boundary passes source_problem without reading pixels",
      images_mod.source_problem(at_budget) is None)
over_msg = images_mod.source_problem(over_budget) or ""
check("8193x8193 fails source_problem with a clear budget message",
      "too large" in over_msg and "8192" in over_msg)

real_boundary = bpy.data.images.new("real_budget_8192", width=8192, height=8192,
                                   alpha=True, float_buffer=False)
try:
    real_boundary.update()
    check("real 8192x8192 Blender image passes source_problem",
          images_mod.source_problem(real_boundary) is None)
finally:
    bpy.data.images.remove(real_boundary)

# Patch module-level resolve_source so the real operator runs on BudgetSource
# (a Python stand-in cannot be assigned to an Image PointerProperty).
original_resolve = ops_mod.resolve_source
ops_mod.resolve_source = lambda context: over_budget
try:
    try:
        over_res = bpy.ops.image.mm_kuwahara_filter()
    except RuntimeError as error:
        check("Filter operator rejects oversized source with budget message",
              "too large" in str(error) and "8192" in str(error))
    else:
        check("Filter operator rejects oversized source with budget message", False)
finally:
    ops_mod.resolve_source = original_resolve
check("oversized source rejection creates no images", len(bpy.data.images) == images_before_budget)

preview_src = make_source("headless_preview_src", noise)
settings.image = preview_src
settings.resolution = str(SIZE)
settings.preview_size = "128"
settings.capture_buffers = False
check("Preview finishes safely in background",
      bpy.ops.image.mm_kuwahara_preview() == {"FINISHED"})
new_previews = [im for im in bpy.data.images if images_mod.is_preview_of(im, preview_src)]
check("Preview produces one 128x128 preview image",
      len(new_previews) == 1 and tuple(new_previews[0].size) == (128, 128))
for im in new_previews:
    bpy.data.images.remove(im)
bpy.data.images.remove(preview_src)
settings.image = None

# --- SaveDiagnostics paths, permissions, atomic failure cleanup ---------------
check("diagnostic buffers captured and SaveDiagnostics poll enabled",
      bool(ops_mod.CAPTURED_BUFFERS) and bool(bpy.ops.image.mm_kuwahara_save_diagnostics.poll()))

saved_buffers = {k: np.array(v) for k, v in ops_mod.CAPTURED_BUFFERS.items()}
old_umask = os.umask(0o022)
try:
    with tempfile.TemporaryDirectory() as folder:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "diag_host.blend"))

        r = bpy.ops.image.mm_kuwahara_save_diagnostics(filepath="//diag_no_ext")
        npz_path = os.path.join(folder, "diag_no_ext.npz")
        check("SaveDiagnostics resolves // and adds missing .npz extension",
              r == {"FINISHED"} and os.path.isfile(npz_path)
              and not os.path.exists(os.path.join(folder, "diag_no_ext")))
        check("new NPZ has mode 0o644 under umask 0o022",
              (os.stat(npz_path).st_mode & 0o777) == 0o644)
        with np.load(npz_path) as data:
            check("saved NPZ contains all captured buffers matching memory",
                  all(k in data for k in saved_buffers)
                  and all(np.array_equal(data[k], saved_buffers[k]) for k in saved_buffers))

        os.chmod(npz_path, 0o640)
        r2 = bpy.ops.image.mm_kuwahara_save_diagnostics(filepath="//diag_no_ext.npz")
        check("overwritten NPZ preserves existing 0o640 mode",
              r2 == {"FINISHED"} and (os.stat(npz_path).st_mode & 0o777) == 0o640)

        existing = os.path.join(folder, "existing.npz")
        with open(existing, "wb") as handle:
            handle.write(b"KEEP_EXISTING_CONTENT")
        original_savez = np.savez_compressed

        def failing_savez(file_handle, **kwargs):
            file_handle.write(b"PARTIAL_GARBAGE")
            raise RuntimeError("simulated npz write failure")

        np.savez_compressed = failing_savez
        failed_cleanly = False
        try:
            try:
                fail_res = bpy.ops.image.mm_kuwahara_save_diagnostics(filepath=existing)
                failed_cleanly = (fail_res == {"CANCELLED"})
            except RuntimeError as error:
                failed_cleanly = "simulated npz write failure" in str(error)
        finally:
            np.savez_compressed = original_savez

        with open(existing, "rb") as handle:
            untouched = handle.read() == b"KEEP_EXISTING_CONTENT"
        leftover_temps = [n for n in os.listdir(folder)
                          if n.endswith(".tmp") or n.startswith(".mm-kuwahara-")]
        check("failed NPZ write reports failure cleanly", failed_cleanly)
        check("failed NPZ write leaves existing destination untouched", untouched)
        check("failed NPZ write leaves no temp files behind", not leftover_temps)
finally:
    os.umask(old_umask)
    ops_mod.CAPTURED_BUFFERS.clear()

# --- clean up what the test created
settings.output_image = None
settings.image = None
for image in list(bpy.data.images):
    if image.name.startswith(("flat", "edge", "noise", "tall", "floating")):
        image.use_fake_user = False
        bpy.data.images.remove(image)

print(f"\nALL {checks} CHECKS PASSED")
