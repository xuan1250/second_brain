"""Isolated verification that staged sourceless `.pyc` bytecode runs cleanly without `.py` sources."""
from __future__ import annotations

import compileall
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path


def test_sourceless_pyc_staging_imports_and_setup_ui_asset(tmp_path: Path):
    repo_backend_src = Path(__file__).resolve().parents[1] / "src"
    staged_backend = tmp_path / "app" / "backend"
    staged_src = staged_backend / "src"

    shutil.copytree(
        repo_backend_src,
        staged_src,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    compiled = compileall.compile_dir(
        str(staged_src),
        legacy=True,
        force=True,
        quiet=1,
    )
    assert compiled

    for py_file in staged_src.rglob("*.py"):
        py_file.unlink()
    for cache_dir in list(staged_src.rglob("__pycache__")):
        shutil.rmtree(cache_dir, ignore_errors=True)

    assert list(staged_src.rglob("*.py")) == []
    assert list(staged_src.rglob("*.pyc"))
    assert (staged_src / "desktop" / "setup_ui.html").is_file()

    site_dirs = [p for p in site.getsitepackages() if Path(p).is_dir()]
    probe_script = (
        "import site, sys\n"
        f"sys.path.insert(0, r'{staged_backend}')\n"
        + "\n".join(f"site.addsitedir(r'{sd}')" for sd in site_dirs)
        + "\n"
        "from pathlib import Path\n"
        "import src.api.main as api_main\n"
        "import src.desktop.app as desktop_app\n"
        "import src.desktop.licensing as desktop_licensing\n"
        "staged_src = Path(r'" + str(staged_src) + "').resolve()\n"
        "for mod in (api_main, desktop_app, desktop_licensing):\n"
        "    mod_path = Path(mod.__file__).resolve()\n"
        "    assert mod_path.suffix == '.pyc', mod_path\n"
        "    assert mod_path.is_relative_to(staged_src), mod_path\n"
        "assert desktop_app._SETUP_HTML_PATH.resolve().is_file()\n"
        "assert desktop_app._SETUP_HTML_PATH.resolve().is_relative_to(staged_src)\n"
        "assert api_main.app is not None\n"
        "assert desktop_licensing.DesktopLicenseService is not None\n"
        "print('PYC_ISOLATED_OK')\n"
    )

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["SECOND_BRAIN_APP_DIR"] = str(tmp_path)
    env["SECOND_BRAIN_DESKTOP_HOME"] = str(tmp_path / "LocalAppData" / "SecondBrain")
    env["DATA_DIR"] = str(tmp_path / "data")
    env["DB_DIR"] = str(tmp_path / "data" / "db")

    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe_script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PYC_ISOLATED_OK" in proc.stdout
