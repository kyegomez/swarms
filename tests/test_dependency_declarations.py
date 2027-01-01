import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_runtime_dependencies() -> dict:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dependencies = pyproject["tool"]["poetry"]["dependencies"]

    return {
        name.lower(): ("==" + spec if spec[0].isdigit() else spec)
        for name, spec in dependencies.items()
        if name != "python" and isinstance(spec, str)
    }


def _requirements_txt() -> dict:
    requirements = {}

    for line in (ROOT / "requirements.txt").read_text().splitlines():
        match = re.match(r"([A-Za-z0-9_.-]+)(.*)", line.strip())
        if match:
            requirements[match.group(1).lower()] = (
                match.group(2).strip() or "*"
            )

    return requirements


def test_requirements_txt_matches_pyproject_runtime_dependencies():
    """Both files list the same runtime packages with the same bounds."""
    assert _requirements_txt() == _pyproject_runtime_dependencies()
