"""Plain tests for the source pixel budget, prepare_pixels masking and safe operator polls."""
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

    def __init__(self, width, height, buffer=None):
        super().__init__()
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

# --- safe poll() with getattr on Filter and Preview ---------------------------
for cls in (ops.MMK_OT_Filter, ops.MMK_OT_Preview):
    label = cls.bl_idname
    check(f"{label} poll returns False with no context.scene",
          cls.poll(types.SimpleNamespace()) is False
          and cls.poll(types.SimpleNamespace(scene=None)) is False)
    check(f"{label} poll returns False when mm_kuwahara is missing or None",
          cls.poll(types.SimpleNamespace(scene=types.SimpleNamespace())) is False
          and cls.poll(types.SimpleNamespace(scene=types.SimpleNamespace(mm_kuwahara=None))) is False)
    check(f"{label} poll returns True when mm_kuwahara settings exist",
          cls.poll(types.SimpleNamespace(scene=types.SimpleNamespace(mm_kuwahara=object()))) is True)

print(f"\nALL {checks} SOURCE LIMIT CHECKS PASSED")
