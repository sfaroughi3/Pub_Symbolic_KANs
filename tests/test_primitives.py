"""Deterministic checks of the primitive library."""

import math

import pytest
import torch

from symkan.primitives import PrimitiveLibrary


def test_all_known_kinds_evaluate():
    z = torch.linspace(-2.0, 2.0, 7)
    for kind in PrimitiveLibrary.KNOWN_KINDS:
        y = PrimitiveLibrary.apply(kind, z)
        assert y.shape == z.shape, kind
        assert torch.isfinite(y).all(), kind


@pytest.mark.parametrize("kind, fn", [
    ("sin", math.sin), ("cos", math.cos), ("tanh", math.tanh),
    ("x2", lambda v: v**2), ("x3", lambda v: v**3), ("exp", math.exp), ("id", lambda v: v), ("x", lambda v: v),
])
def test_elementary_values(kind, fn):
    z = torch.tensor([-1.0, 0.0, 0.5])
    expected = torch.tensor([fn(v) for v in z.tolist()])
    assert torch.allclose(PrimitiveLibrary.apply(kind, z), expected, atol=1e-6)


def test_const_and_zero():
    z = torch.tensor([3.0, -2.0])
    assert torch.equal(PrimitiveLibrary.apply("const", z), torch.ones(2))
    assert torch.equal(PrimitiveLibrary.apply("zero", z), torch.zeros(2))


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        PrimitiveLibrary.apply("not_a_primitive", torch.zeros(1))
    assert not PrimitiveLibrary.is_known("not_a_primitive")


def test_formatting_returns_triples():
    kind, base, text = PrimitiveLibrary.primitive_params_to_str("sin", 2.0, 0.1, 0.5, 0.0, var="x")
    assert kind == "sin" and "sin(" in base and text.startswith("+0.5 * [")
    kind, base, tex = PrimitiveLibrary.primitive_to_tex("sin", 2.0, 0.1, 0.5, 0.0, var="x")
    assert "\\sin" in base and tex.startswith("0.5")
