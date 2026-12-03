"""CI license compliance and AST import gate forbidding AGPL/GPL and PyMuPDF regressions."""
from __future__ import annotations

import ast
import importlib.metadata as importlib_metadata
from pathlib import Path
import re
import tomllib

FORBIDDEN_PDF_PACKAGES: frozenset[str] = frozenset(
    {"pymupdf", "pymupdf4llm", "pymupdf-layout", "mupdf"}
)
FORBIDDEN_IMPORT_MODULES: frozenset[str] = frozenset(
    {"pymupdf", "pymupdf4llm", "pymupdf_layout", "fitz"}
)
ALLOWLIST_LGPL_PACKAGES: frozenset[str] = frozenset({"pystray"})

_AGPL_ARTIFEX_RE = re.compile(r"\b(?:agpl\S*|affero|artifex)\b", re.IGNORECASE)
_GPL_TOKEN_RE = re.compile(r"(?<![a-z])gpl(?:[-_]?v?\d[^\s,)]*)?(?![a-z])", re.IGNORECASE)
_LGPL_TOKEN_RE = re.compile(r"(?<![a-z])lgpl(?:[-_]?v?\d[^\s,)]*)?(?![a-z])", re.IGNORECASE)
_SPDX_TOKEN_RE = re.compile(r"\(|\)|\bAND\b|\bOR\b|[^\s()]+", re.IGNORECASE)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent


def _normalize_pkg_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _dep_name_from_spec(spec: str) -> str:
    head = re.split(r"[<>=!~;\[\s@]", spec.strip(), maxsplit=1)[0]
    return _normalize_pkg_name(head)


def _classify_single_license(text: str, *, is_lgpl_allowlisted: bool) -> str | None:
    """Return a failure reason if a single license atom/text is non-compliant, else None."""
    low = text.lower()
    if _AGPL_ARTIFEX_RE.search(low):
        return f"forbidden AGPL/Artifex reference in license: {text[:120]!r}"

    has_lesser = "lesser general public license" in low or bool(_LGPL_TOKEN_RE.search(low))
    has_gpl = (
        "gnu general public license" in low
        or (bool(_GPL_TOKEN_RE.search(low)) and not has_lesser)
    )
    if has_gpl:
        return f"forbidden GPL license: {text[:120]!r}"

    if has_lesser and not is_lgpl_allowlisted:
        return f"unallowlisted LGPL license: {text[:120]!r}"

    return None


def _evaluate_spdx_expression(expr: str, *, is_lgpl_allowlisted: bool) -> tuple[bool, str | None]:
    """Parse and evaluate an SPDX license expression honoring OR / AND precedence."""
    if _AGPL_ARTIFEX_RE.search(expr):
        return False, f"forbidden AGPL/Artifex token in License-Expression: {expr!r}"

    tokens = _SPDX_TOKEN_RE.findall(expr)
    if not tokens:
        return False, "empty License-Expression"

    pos = 0

    def _parse_or() -> tuple[bool, str | None]:
        nonlocal pos
        left_ok, left_err = _parse_and()
        while pos < len(tokens) and tokens[pos].upper() == "OR":
            pos += 1
            right_ok, right_err = _parse_and()
            if left_ok or right_ok:
                left_ok, left_err = True, None
            else:
                left_ok, left_err = False, left_err or right_err
        return left_ok, left_err

    def _parse_and() -> tuple[bool, str | None]:
        nonlocal pos
        left_ok, left_err = _parse_atom()
        while pos < len(tokens) and tokens[pos].upper() == "AND":
            pos += 1
            right_ok, right_err = _parse_atom()
            if left_ok and right_ok:
                left_ok, left_err = True, None
            else:
                left_ok, left_err = False, left_err or right_err
        return left_ok, left_err

    def _parse_atom() -> tuple[bool, str | None]:
        nonlocal pos
        if pos >= len(tokens):
            return False, f"malformed SPDX expression: {expr!r}"
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            inner_ok, inner_err = _parse_or()
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
            return inner_ok, inner_err

        parts = [tok]
        pos += 1
        while pos < len(tokens) and tokens[pos] not in ("(", ")") and tokens[pos].upper() not in ("AND", "OR"):
            parts.append(tokens[pos])
            pos += 1
        atom_text = " ".join(parts)
        err = _classify_single_license(atom_text, is_lgpl_allowlisted=is_lgpl_allowlisted)
        return (err is None), err

    ok, err = _parse_or()
    if pos < len(tokens):
        return False, f"unexpected trailing SPDX token {tokens[pos]!r} in {expr!r}"
    return ok, err


def _extract_effective_license(dist: importlib_metadata.Distribution) -> tuple[str, str]:
    """Return ``(source_kind, content)`` prioritizing SPDX and OSI classifiers over notice dumps."""
    meta = dist.metadata
    expr = (meta.get("License-Expression") or "").strip()
    classifiers = [
        c.strip()
        for c in (meta.get_all("Classifier") or [])
        if c.strip().startswith("License ::")
    ]
    lic = (meta.get("License") or "").strip()
    if lic.upper() == "UNKNOWN":
        lic = ""

    if expr:
        return "spdx", expr
    if classifiers:
        return "classifiers", " | ".join(classifiers)
    if lic:
        return "license_field", lic

    # Fallback: read dist-info/licenses/* (LICENSE* / COPYING*) when metadata fields are absent
    file_texts: list[str] = []
    for rel_file in dist.files or ():
        posix_rel = rel_file.as_posix()
        lower_rel = posix_rel.lower()
        if ".dist-info/" not in lower_rel:
            continue
        basename = rel_file.name.lower()
        if "/licenses/" in lower_rel or basename.startswith(("license", "copying")):
            full_path = dist.locate_file(rel_file)
            if full_path.is_file():
                file_texts.append(full_path.read_text(encoding="utf-8", errors="replace"))
    if file_texts:
        return "dist_info_files", "\n".join(file_texts)

    return "none", ""


def test_pyproject_and_uvlock_forbid_pymupdf() -> None:
    """Reject any PyMuPDF or MuPDF package in backend/pyproject.toml and backend/uv.lock."""
    pyproject_path = BACKEND_ROOT / "pyproject.toml"
    uvlock_path = BACKEND_ROOT / "uv.lock"
    assert pyproject_path.is_file(), f"Missing {pyproject_path}"
    assert uvlock_path.is_file(), f"Missing {uvlock_path}"

    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = pyproject.get("project", {})

    declared_specs: list[str] = list(project.get("dependencies", []))
    for group_specs in project.get("optional-dependencies", {}).values():
        declared_specs.extend(group_specs)
    for group_specs in pyproject.get("dependency-groups", {}).values():
        declared_specs.extend(group_specs)

    declared_names = {_dep_name_from_spec(spec) for spec in declared_specs}
    declared_names.update(
        _normalize_pkg_name(k) for k in pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    )

    forbidden_in_pyproject = sorted(declared_names & FORBIDDEN_PDF_PACKAGES)
    assert not forbidden_in_pyproject, f"Forbidden PDF packages in pyproject.toml: {forbidden_in_pyproject}"
    assert "pypdfium2" in declared_names, "Expected commercial-safe pypdfium2 dependency in pyproject.toml"

    uvlock = tomllib.loads(uvlock_path.read_text(encoding="utf-8"))
    locked_packages = uvlock.get("package", [])
    locked_names = {_normalize_pkg_name(pkg.get("name", "")) for pkg in locked_packages}

    forbidden_in_lock = sorted(locked_names & FORBIDDEN_PDF_PACKAGES)
    assert not forbidden_in_lock, f"Forbidden PDF packages in uv.lock: {forbidden_in_lock}"
    assert "pypdfium2" in locked_names, "Expected pypdfium2 in uv.lock"

    for pkg in locked_packages:
        pkg_name = pkg.get("name", "<unknown>")
        for dep_key in ("dependencies", "optional-dependencies", "dev-dependencies"):
            dep_block = pkg.get(dep_key)
            if isinstance(dep_block, list):
                dep_names = {_normalize_pkg_name(d.get("name", "")) for d in dep_block if isinstance(d, dict)}
                bad = sorted(dep_names & FORBIDDEN_PDF_PACKAGES)
                assert not bad, f"Package {pkg_name} in uv.lock references forbidden deps: {bad}"
            elif isinstance(dep_block, dict):
                for group_list in dep_block.values():
                    dep_names = {_normalize_pkg_name(d.get("name", "")) for d in group_list if isinstance(d, dict)}
                    bad = sorted(dep_names & FORBIDDEN_PDF_PACKAGES)
                    assert not bad, f"Package {pkg_name} in uv.lock references forbidden deps: {bad}"


def test_installed_python_packages_have_no_agpl_or_gpl() -> None:
    """Enforce zero AGPL/GPL and strict LGPL allowlisting across all installed Python distributions."""
    # Self-checks for SPDX OR vs AND and unconditional AGPL rejection
    assert _evaluate_spdx_expression("MIT OR GPL-3.0-only", is_lgpl_allowlisted=False)[0] is True
    assert _evaluate_spdx_expression("MIT AND GPL-3.0-only", is_lgpl_allowlisted=False)[0] is False
    assert _evaluate_spdx_expression("(MIT AND GPL-3.0-only) OR BSD-3-Clause", is_lgpl_allowlisted=False)[0] is True
    assert _evaluate_spdx_expression("Apache-2.0 OR AGPL-3.0-only", is_lgpl_allowlisted=False)[0] is False
    assert _evaluate_spdx_expression("MIT AND LGPL-2.1-only", is_lgpl_allowlisted=False)[0] is False
    assert _evaluate_spdx_expression("LGPL-3.0-only", is_lgpl_allowlisted=True)[0] is True

    notices_path = REPO_ROOT / "installer" / "THIRD_PARTY_NOTICES.txt"
    assert notices_path.is_file(), f"Missing {notices_path}"
    notices_lower = notices_path.read_text(encoding="utf-8").lower()
    for lgpl_pkg in sorted(ALLOWLIST_LGPL_PACKAGES):
        assert lgpl_pkg in notices_lower, f"Allowlisted LGPL package {lgpl_pkg!r} must be documented in {notices_path}"

    violations: list[str] = []
    seen_allowlisted: set[str] = set()

    for dist in importlib_metadata.distributions():
        raw_name = dist.metadata.get("Name") or ""
        norm_name = _normalize_pkg_name(raw_name)
        if not norm_name or norm_name == "second-brain":
            continue

        is_allowlisted = norm_name in ALLOWLIST_LGPL_PACKAGES
        source_kind, effective = _extract_effective_license(dist)
        if source_kind == "none" or not effective.strip():
            violations.append(f"{raw_name}: no determinable license metadata or dist-info license file")
            continue

        # Check AGPL/Artifex unconditionally across structured metadata too
        structured_meta = " ".join(
            [
                dist.metadata.get("License-Expression") or "",
                *(
                    c
                    for c in (dist.metadata.get_all("Classifier") or [])
                    if c.startswith("License ::")
                ),
            ]
        )
        if _AGPL_ARTIFEX_RE.search(structured_meta):
            violations.append(f"{raw_name}: AGPL/Artifex detected in structured metadata: {structured_meta!r}")
            continue

        if source_kind == "spdx":
            ok, err = _evaluate_spdx_expression(effective, is_lgpl_allowlisted=is_allowlisted)
            if not ok:
                violations.append(f"{raw_name}: {err}")
        elif source_kind == "classifiers":
            # Evaluate each OSI classifier individually; dual-licensed packages pass if no classifier is GPL/AGPL
            # (or in OR-style dual licensing, if at least one non-copyleft classifier exists and none is AGPL).
            cls_list = [
                c.strip()
                for c in (dist.metadata.get_all("Classifier") or [])
                if c.strip().startswith("License ::")
            ]
            cls_errors = [
                _classify_single_license(c, is_lgpl_allowlisted=is_allowlisted) for c in cls_list
            ]
            if any(err is not None for err in cls_errors):
                violations.append(f"{raw_name}: {next(e for e in cls_errors if e is not None)}")
        else:
            err = _classify_single_license(effective, is_lgpl_allowlisted=is_allowlisted)
            if err is not None:
                violations.append(f"{raw_name}: {err}")

        if is_allowlisted:
            seen_allowlisted.add(norm_name)
            low_eff = effective.lower()
            assert "lgpl" in low_eff or "lesser general public license" in low_eff, (
                f"Allowlisted LGPL package {raw_name!r} no longer declares LGPL: {effective!r}"
            )

    assert not violations, "Copyleft / missing-license violations found:\n  - " + "\n  - ".join(violations)


def _iter_dynamic_import_targets(node: ast.Call) -> list[str]:
    """Extract literal module names from ``__import__(...)`` and ``importlib.import_module(...)``."""
    is_dynamic_import = False
    if isinstance(node.func, ast.Name) and node.func.id in {"__import__", "import_module"}:
        is_dynamic_import = True
    elif (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "import_module"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "importlib"
    ):
        is_dynamic_import = True

    if not is_dynamic_import:
        return []

    targets: list[str] = []
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        targets.append(node.args[0].value)
    for kw in node.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            targets.append(kw.value.value)
    return targets


def test_source_and_scripts_have_no_fitz_imports_or_refs() -> None:
    """AST-scan all Python modules, installer scripts, and setup UI for forbidden PyMuPDF/fitz imports."""
    scan_roots = [
        BACKEND_ROOT / "src",
        BACKEND_ROOT / "scripts",
        BACKEND_ROOT / "tests",
        REPO_ROOT / "installer",
        REPO_ROOT / "scripts",
    ]
    self_path = Path(__file__).resolve()
    violations: list[str] = []

    for root in scan_roots:
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            is_self = py_file.resolve() == self_path

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_mod = alias.name.split(".")[0]
                        if top_mod in FORBIDDEN_IMPORT_MODULES:
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module and node.level == 0:
                        top_mod = node.module.split(".")[0]
                        if top_mod in FORBIDDEN_IMPORT_MODULES:
                            violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
                elif isinstance(node, ast.Call) and not is_self:
                    for target in _iter_dynamic_import_targets(node):
                        top_mod = target.split(".")[0]
                        if top_mod in FORBIDDEN_IMPORT_MODULES:
                            violations.append(f"{rel}:{node.lineno}: dynamic import {target!r}")

    assert not violations, "Forbidden PyMuPDF/fitz imports detected:\n  - " + "\n  - ".join(violations)

    ps1_path = REPO_ROOT / "scripts" / "build_windows_installer.ps1"
    assert ps1_path.is_file(), f"Missing {ps1_path}"
    ps1_text = ps1_path.read_text(encoding="utf-8")
    assert not re.search(r"import\s+[^\r\n]*(?:pymupdf|fitz)", ps1_text, re.IGNORECASE), (
        "scripts/build_windows_installer.ps1 still imports pymupdf/fitz in smoke or staging checks"
    )
    assert not re.search(r"site-packages\\pymupdf", ps1_text, re.IGNORECASE), (
        "scripts/build_windows_installer.ps1 still allowlists pymupdf wheel resources"
    )
    assert "Assert-ZeroCopyleftPackages" in ps1_text
    assert "pypdfium2" in ps1_text

    setup_ui_path = BACKEND_ROOT / "src" / "desktop" / "setup_ui.html"
    assert setup_ui_path.is_file(), f"Missing {setup_ui_path}"
    setup_ui_text = setup_ui_path.read_text(encoding="utf-8")
    assert not re.search(r"\b(?:pymupdf\w*|fitz)\b", setup_ui_text, re.IGNORECASE), (
        "backend/src/desktop/setup_ui.html still references pymupdf/fitz"
    )
    assert "pypdfium2" in setup_ui_text


def test_installer_notices_match_commercial_pdf_stack() -> None:
    """Verify installer/EULA.txt and THIRD_PARTY_NOTICES.txt reflect pypdfium2 + PDFium attributions without AGPL."""
    eula_path = REPO_ROOT / "installer" / "EULA.txt"
    notices_path = REPO_ROOT / "installer" / "THIRD_PARTY_NOTICES.txt"
    assert eula_path.is_file(), f"Missing {eula_path}"
    assert notices_path.is_file(), f"Missing {notices_path}"

    eula_text = eula_path.read_text(encoding="utf-8")
    notices_text = notices_path.read_text(encoding="utf-8")

    forbidden_notice_re = re.compile(r"\b(?:pymupdf\w*|agpl\S*|affero|artifex)\b", re.IGNORECASE)
    for path, text in ((eula_path, eula_text), (notices_path, notices_text)):
        match = forbidden_notice_re.search(text)
        assert match is None, f"Unexpected AGPL/PyMuPDF reference {match.group(0)!r} in {path}"

    assert "pystray" in eula_text
    assert "LGPL-3.0" in eula_text
    assert "THIRD_PARTY_NOTICES.txt" in eula_text

    required_notices = (
        "pypdfium2",
        "FreeType",
        "Portions of this software are copyright © The FreeType Project (www.freetype.org). All rights reserved.",
        "Independent JPEG Group",
        "this software is based in part on the work of the Independent JPEG Group",
        "pystray",
    )
    for item in required_notices:
        assert item in notices_text, f"Missing required attribution {item!r} in {notices_path}"
