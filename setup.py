"""Build hook: ship the Markdown documentation inside the package as ``vektorran/_docs``.

All metadata lives in ``pyproject.toml``. The copy lets the MCP server serve
``vektorran://docs/...`` and ``vektorran://specs/...`` from a wheel install, where the
repository ``docs/`` folder does not exist.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
DOC_DIRS = ("", "specs", "tutorials", "howto")  # docs/catalog is generated, not shipped


class BuildPyWithDocs(build_py):
    def run(self) -> None:
        super().run()
        src = ROOT / "docs"
        if not (src / "INTERFACES.md").is_file():  # building from an sdist without docs
            return
        dst = Path(self.build_lib) / "vektorran" / "_docs"
        shutil.rmtree(dst, ignore_errors=True)
        for sub in DOC_DIRS:
            for md in sorted((src / sub).glob("*.md")):
                out = dst / sub / md.name
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(md, out)


setup(cmdclass={"build_py": BuildPyWithDocs})
