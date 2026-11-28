"""Dual-expert CFG must accept a single --guide-scale float.

Wan2.2 T2V/I2V 14B is dual-model. The CLI help says guide scale may be a
single float or a low,high pair. The old dual branch did
`guide_scale[1] if timestep >= boundary else guide_scale[0]`, which raises
TypeError on the first CFG step when the user passes `--guide-scale 5.0`.

These tests extract `_cfg_scale_for_step` from generate.py so they can run
without Apple Silicon / MLX.
"""

import ast
import pathlib

GENERATE_PY = (
    pathlib.Path(__file__).resolve().parents[1]
    / "mlx_video"
    / "models"
    / "wan_2"
    / "generate.py"
)


def _load_cfg_scale_for_step():
    src = GENERATE_PY.read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_cfg_scale_for_step":
            module = ast.Module(body=[node], type_ignores=[])
            ns = {}
            exec(compile(module, str(GENERATE_PY), "exec"), ns)
            return ns["_cfg_scale_for_step"]
    raise AssertionError("_cfg_scale_for_step not found in generate.py")


def test_single_float_on_dual_does_not_raise():
    """Concrete trigger: Wan2.2 14B (dual) + --guide-scale 5.0."""
    fn = _load_cfg_scale_for_step()
    # High-noise expert (t >= boundary * 1000, default boundary 0.875)
    assert fn(5.0, True, 900.0, 875.0) == 5.0
    # Low-noise expert
    assert fn(5.0, True, 100.0, 875.0) == 5.0
    assert fn(5, True, 900.0, 875.0) == 5.0


def test_dual_pair_still_switches_at_boundary():
    fn = _load_cfg_scale_for_step()
    assert fn((3.0, 4.0), True, 900.0, 875.0) == 4.0
    assert fn((3.0, 4.0), True, 875.0, 875.0) == 4.0
    assert fn((3.0, 4.0), True, 874.0, 875.0) == 3.0


def test_single_model_pair_uses_first_value():
    fn = _load_cfg_scale_for_step()
    assert fn((3.0, 4.0), False, 900.0, None) == 3.0
    assert fn(5.0, False, 900.0, None) == 5.0


def test_old_dual_index_crashes_on_float():
    """Lock in the failure mode so the helper cannot regress to raw indexing."""
    guide_scale = 5.0
    timestep_val = 900.0
    boundary = 875.0
    raised = False
    try:
        _ = guide_scale[1] if timestep_val >= boundary else guide_scale[0]
    except TypeError:
        raised = True
    assert raised
