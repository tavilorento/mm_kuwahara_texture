"""Plain tests for pixel/work budgets, safe polls, PREMUL, set_uniform and scoped class helpers."""
import contextlib
import importlib
import io
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fake_blender import load_addon  # noqa: E402

addon, _ = load_addon(ROOT / "mm_kuwahara_texture" / "__init__.py")
images = addon.images
engine = addon.engine
ops = addon.operators
panel_mod = importlib.import_module(addon.__name__ + ".ui.image_editor")

checks = 0


def check(name, condition):
    global checks
    assert condition, name
    checks += 1
    print("ok:", name)


class FakeImage(dict):
    has_data = True
    source = "FILE"
    is_float = False
    channels = 4
    alpha_mode = "STRAIGHT"
    name = "fake"
    colorspace_settings = types.SimpleNamespace(name="sRGB")

    def __init__(self, width, height, buffer=None, **props):
        super().__init__(props)
        self.size = (width, height)
        self._buffer = buffer

    @property
    def pixels(self):
        if self._buffer is None:
            raise AssertionError("pixels must not be read during budget/source_problem checks")
        buffer_ref = self._buffer

        class _Pixels:
            def foreach_get(self, dest):
                dest[:] = buffer_ref.ravel()

        return _Pixels()


# --- 8192 x 8192 pixel-budget boundary (checked before any pixel read) --------
at_limit = FakeImage(8192, 8192)
over_limit = FakeImage(8193, 8193)
check("8192 x 8192 square is exactly at the allowed budget", images.source_problem(at_limit) is None)
msg = images.source_problem(over_limit)
check("8193 x 8193 exceeds budget and is rejected before pixels are touched",
      msg is not None and "too large" in msg and "8192" in msg and "8193" in msg)
check("non-square rule still gives the square message first",
      images.source_problem(FakeImage(8193, 8192)) == "Use a square image for matching Material Maker")
check("small ordinary source passes source_problem", images.source_problem(FakeImage(256, 256)) is None)

# --- PREMUL rejected in source_problem preflight ------------------------------
premul = FakeImage(256, 256)
premul.alpha_mode = "PREMUL"
premul_msg = images.source_problem(premul)
check("source_problem rejects PREMUL alpha before pixel read",
      premul_msg is not None and "Straight alpha" in premul_msg)

# --- in-place half-truncation masking is bit-identical to material_maker_byte_input
rng = np.random.default_rng(42)
arr = (rng.integers(0, 256, (17, 17, 4)) / np.float32(255.0)).astype(np.float32)
arr_copy = arr.copy()
source = FakeImage(17, 17, buffer=arr)
prepared = engine.prepare_pixels(source)
expected = np.flipud(engine.material_maker_byte_input(arr)).copy()
check("in-place masked prepare_pixels is bit-identical to the original pipeline input",
      np.array_equal(prepared, expected) and prepared.flags.c_contiguous)
check("prepare_pixels does not mutate the buffer read from Blender",
      np.array_equal(arr, arr_copy))

# --- safe poll() with getattr on Filter, Preview, ApplyToNodes, ExportPNG -----
for cls in (ops.MMK_OT_Filter, ops.MMK_OT_Preview, ops.MMK_OT_ApplyToNodes):
    label = cls.bl_idname
    check(f"{label} poll returns False with missing scene/mm_kuwahara",
          cls.poll(types.SimpleNamespace()) is False
          and cls.poll(types.SimpleNamespace(scene=None)) is False
          and cls.poll(types.SimpleNamespace(scene=types.SimpleNamespace())) is False)
check("Filter/Preview poll return True when mm_kuwahara settings exist",
      ops.MMK_OT_Filter.poll(types.SimpleNamespace(scene=types.SimpleNamespace(mm_kuwahara=object()))) is True
      and ops.MMK_OT_Preview.poll(types.SimpleNamespace(scene=types.SimpleNamespace(mm_kuwahara=object()))) is True)

ExportPNG = ops.MMK_OT_ExportPNG
img3 = FakeImage(16, 16, channels=3, mm_kuwahara_settings="x")
# FakeImage class attr channels is shadowed by instance assignment below
img3.channels = 3
img4 = FakeImage(16, 16, mm_kuwahara_settings="x")
img4.channels = 4


def export_ctx(image):
    return types.SimpleNamespace(space_data=types.SimpleNamespace(image=image), scene=None)


check("ExportPNG.poll returns False for 3-channel images, True for 4-channel byte images",
      ExportPNG.poll(export_ctx(img3)) is False and ExportPNG.poll(export_ctx(img4)) is True)
img4.is_float = True
check("ExportPNG.poll rejects float images and tolerates empty context",
      ExportPNG.poll(export_ctx(img4)) is False and ExportPNG.poll(types.SimpleNamespace()) is False)

# --- MMK_PT_Panel UV editor exclusion ------------------------------------------
PanelCls = panel_mod.MMK_PT_Panel
check("MMK_PT_Panel excluded in UV editor (mode == 'UV')",
      PanelCls.poll(types.SimpleNamespace(space_data=types.SimpleNamespace(mode="UV"))) is False)
check("MMK_PT_Panel allowed in VIEW mode and with fallback mode",
      PanelCls.poll(types.SimpleNamespace(space_data=types.SimpleNamespace(mode="VIEW"))) is True
      and PanelCls.poll(types.SimpleNamespace(space_data=types.SimpleNamespace())) is True
      and PanelCls.poll(types.SimpleNamespace()) is True)

# --- work-budget guard ---------------------------------------------------------
wlimit = ops.MAX_FILTER_WORK_UNITS
check("workload_problem allows normal combinations",
      ops.workload_problem(512, 6) is None and ops.workload_problem(1024, 32) is None)
check("workload_problem boundary exact vs +1 pixel",
      ops.workload_problem(1, 1, pixel_count=wlimit) is None
      and ops.workload_problem(1, 1, pixel_count=wlimit + 1) is not None)
extreme_msg = ops.workload_problem(4096, 32)
check("workload_problem rejects 4096x32 and 2048x32 with clear report",
      ops.workload_problem(2048, 32) is not None
      and extreme_msg is not None and "too large" in extreme_msg and "watchdog" in extreme_msg)

# --- ApplyToNodes.execute skips non-editable nodes cleanly ----------------------
class FakeNode:
    bl_idname = "ShaderNodeTexImage"
    select = True

    def __init__(self, fail=False, editable=True):
        self.fail = fail
        self.is_editable = editable
        self._image = "old"
        self.set_calls = 0

    @property
    def image(self):
        return self._image

    @image.setter
    def image(self, value):
        self.set_calls += 1
        if self.fail:
            raise RuntimeError("library data is not editable")
        self._image = value


def apply_ctx(nodes, image):
    settings = types.SimpleNamespace(node_image=image)
    tree = types.SimpleNamespace(nodes=nodes)
    return types.SimpleNamespace(
        scene=types.SimpleNamespace(mm_kuwahara=settings),
        space_data=types.SimpleNamespace(edit_tree=tree),
    )


class FakeSelf:
    def __init__(self):
        self.reports = []

    def report(self, level, msg):
        self.reports.append((set(level), msg))


new_img = object()
s1, bad = FakeSelf(), FakeNode(fail=True, editable=False)
n_bad_editable = FakeNode(fail=True, editable=True)
n_good = FakeNode()
r_all_fail = ops.MMK_OT_ApplyToNodes.execute(s1, apply_ctx([bad, n_bad_editable], new_img))
check("ApplyToNodes returns CANCELLED when all selected nodes are non-editable",
      r_all_fail == {"CANCELLED"} and bad.set_calls == 0 and n_bad_editable.image == "old"
      and s1.reports[-1][0] == {"ERROR"})

s2 = FakeSelf()
r_partial = ops.MMK_OT_ApplyToNodes.execute(s2, apply_ctx([FakeNode(fail=True), n_good], new_img))
check("ApplyToNodes updates editable nodes, skips failing ones, and reports WARNING",
      r_partial == {"FINISHED"} and n_good.image is new_img and any(lv == {"WARNING"} for lv, _ in s2.reports))

# --- set_uniform: silent only for missing uniforms, warn once on unexpected -----
class FakeShader:
    def __init__(self, error=None):
        self.error = error
        self.values = {}

    def uniform_float(self, name, value):
        if self.error is not None:
            raise self.error
        self.values[name] = value


engine._WARNED_SET_UNIFORM.clear()
buf1 = io.StringIO()
with contextlib.redirect_stdout(buf1):
    engine.set_uniform(FakeShader(ValueError("GPUShader.uniform_float: uniform foo not found")), "uniform_float", "foo", 1.0)
check("set_uniform silently ignores missing uniform ValueError", buf1.getvalue() == "")

sh_warn = FakeShader(ValueError("uniform buffer layout mismatch"))
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    engine.set_uniform(sh_warn, "uniform_float", "bar", 2.0)
    engine.set_uniform(sh_warn, "uniform_float", "bar", 2.0)
check("set_uniform warns exactly once on unexpected ValueError", buf2.getvalue().count("MM Kuwahara warning") == 1)

sh_type = FakeShader(TypeError("expected number"))
buf3 = io.StringIO()
raised_type = False
with contextlib.redirect_stdout(buf3):
    for _ in range(2):
        try:
            engine.set_uniform(sh_type, "uniform_float", "baz", 1.0)
        except TypeError:
            raised_type = True
check("set_uniform warns once on TypeError and still propagates it",
      raised_type and buf3.getvalue().count("MM Kuwahara warning") == 1)

sh_ok = FakeShader()
with contextlib.redirect_stdout(io.StringIO()) as buf4:
    engine.set_uniform(sh_ok, "uniform_float", "good", 3.0)
check("set_uniform passes through valid values unchanged",
      sh_ok.values == {"good": 3.0} and buf4.getvalue() == "")

# --- _own_registered_classes scoping: never includes foreign module classes ----
pkg_name = addon.__package__
foreign_cls = type("MMK_OT_Filter", (), {"is_registered": True, "__module__": "foreign_addon.operators"})
own_stale_cls = type("MMK_OT_Filter", (), {"is_registered": True, "__module__": pkg_name + ".operators_stale"})
unreg_cls = type("MMK_PT_Panel", (), {"is_registered": False, "__module__": pkg_name + ".ui"})
decoy_mod = types.ModuleType(pkg_name + ".decoy_test")
decoy_mod.foreign_cls = foreign_cls
decoy_mod.own_stale_cls = own_stale_cls
decoy_mod.unreg_cls = unreg_cls
sys.modules[decoy_mod.__name__] = decoy_mod
try:
    own_classes = addon._own_registered_classes()
finally:
    del sys.modules[decoy_mod.__name__]
check("scoped class scan includes only this package's registered classes",
      own_stale_cls in own_classes and foreign_cls not in own_classes and unreg_cls not in own_classes)

print(f"\nALL {checks} SOURCE LIMIT CHECKS PASSED")
