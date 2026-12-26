"""The driving code must not be able to reach ground truth."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src"
FORBIDDEN = ("carla", "src.sim", "src.evaluation")


def forbidden_imports(source: str) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative imports could hide the target
                names.append("carla")
            elif node.module:
                names += [node.module] + [f"{node.module}.{a.name}" for a in node.names]
    return [n for n in names if any(n == f or n.startswith(f + ".") for f in FORBIDDEN)]


@pytest.mark.parametrize("package", ["perception", "planning", "control"])
def test_driving_packages_do_not_import_the_simulator(package: str) -> None:
    files = list((SRC / package).rglob("*.py"))
    assert files
    for path in files:
        assert not forbidden_imports(path.read_text(encoding="utf-8")), path


@pytest.mark.parametrize(
    "source",
    ["import carla", "from carla import World", "from src import sim",
     "from src.sim.session import CarlaSession", "from ..sim import session"],
)
def test_the_check_catches_violations(source: str) -> None:
    assert forbidden_imports(source)
