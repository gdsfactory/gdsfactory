"""Tests for the stub marker, `gdsfactory._stub`.

Runs under `just python-test` and as a plain script
(`python tests/test_stub.py`).
"""

import inspect

from gdsfactory._stub import Stub, StubError, registry, stub


@stub
def bare(a: int, b: int = 2) -> None:
    """gdsfactory9's ``bare``; gdsfactory10 has no equivalent yet."""


@stub(reason="needs: pdk", outcome="port", diverges="takes a layer pair")
def noted(x: float) -> None:
    """gdsfactory9's ``noted``; the real gdsfactory10 call will differ."""


@stub(reason="refused: kfactory")
class Refused:
    """gdsfactory's ``Refused``; kfactory is not a dependency."""


def test_function_stub_raises_and_keeps_shape() -> None:
    try:
        bare(1)
    except StubError as exc:
        assert "not implemented yet" in str(exc)
        assert exc.__class__.__mro__[1] is NotImplementedError
    else:
        raise AssertionError("stubbed call did not raise")
    assert inspect.signature(bare) == inspect.Signature(
        [
            inspect.Parameter(
                "a", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=int
            ),
            inspect.Parameter(
                "b", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=2, annotation=int
            ),
        ],
        return_annotation=None,
    )
    assert bare.__name__ == "bare"


def test_reason_and_notes_reach_the_message_and_the_registry() -> None:
    record = next(r for r in registry().values() if r.name.endswith(".noted"))
    assert record.kind == "function"
    assert record.reason == "needs: pdk"
    assert record.outcome == "port"
    assert record.diverges == "takes a layer pair"
    try:
        noted(0)
    except StubError as exc:
        assert "needs: pdk" in str(exc)
        assert "takes a layer pair" in str(exc)
    else:
        raise AssertionError("stubbed call did not raise")


def test_class_stub_is_virtual_subclass_and_subclassable() -> None:
    assert issubclass(Refused, Stub)
    try:
        Refused()
    except StubError as exc:
        assert "refused: kfactory" in str(exc)
    else:
        raise AssertionError("stubbed class was instantiable")

    class Real(Refused):
        def __init__(self, value: int) -> None:
            self.value = value

    assert Real(7).value == 7
    assert isinstance(Real(7), Stub)


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("ok")
