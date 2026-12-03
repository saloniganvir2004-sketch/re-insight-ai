"""Ghidra 12.2 headless integration for binary function, decompilation, and CFG extraction."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.cfg import enrich_ghidra_cfg_data
from analysis.file_validator import validate_file
from analysis.hashing import calculate_sha256
from analysis.metadata import get_file_metadata

SUPPORTED_FORMATS = {"ELF", "PE", "Mach-O / Universal Binary", "Mach-O"}
DEFAULT_SCRIPTS_DIR = Path(__file__).resolve().parent / "ghidra_scripts"
EXPORT_SCRIPT_NAME = "ExportBinaryAnalysis.java"


@dataclass(frozen=True)
class GhidraInstallation:
    """Represents a discovered local Ghidra installation."""

    home: Path
    analyze_headless: Path
    version: str | None = None
    release_name: str | None = None
    source: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "home": str(self.home),
            "analyze_headless": str(self.analyze_headless),
            "version": self.version,
            "release_name": self.release_name,
            "source": self.source,
        }


def _parse_application_properties(ghidra_home: Path) -> tuple[str | None, str | None]:
    props_path = ghidra_home / "Ghidra" / "application.properties"
    if not props_path.is_file():
        return None, None

    version = None
    release_name = None
    for line in props_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("application.version="):
            version = line.split("=", 1)[1].strip()
        elif line.startswith("application.release.name="):
            release_name = line.split("=", 1)[1].strip()
    return version, release_name


def _version_sort_key(path: Path) -> tuple[int, ...]:
    version, _ = _parse_application_properties(path)
    text = version or path.name
    nums = [int(n) for n in re.findall(r"\d+", text)]
    return tuple(nums) if nums else (0,)


def _validate_ghidra_home(candidate: Path, source: str) -> GhidraInstallation | None:
    if not candidate.exists():
        return None

    if candidate.is_file() and candidate.name.startswith("analyzeHeadless"):
        headless = candidate
        home = candidate.parent.parent
    else:
        home = candidate
        headless = home / "support" / "analyzeHeadless"
        if not headless.is_file():
            headless_bat = home / "support" / "analyzeHeadless.bat"
            if headless_bat.is_file():
                headless = headless_bat
            else:
                return None

    version, release_name = _parse_application_properties(home)
    return GhidraInstallation(
        home=home.resolve(),
        analyze_headless=headless.resolve(),
        version=version,
        release_name=release_name,
        source=source,
    )


def find_ghidra_install(ghidra_dir: str | Path | None = None) -> GhidraInstallation | None:
    """Locate a Ghidra installation via explicit path, environment variables, PATH, or common dirs.

    Checked in order:
        1. Explicit ``ghidra_dir`` argument.
        2. Environment variables: ``GHIDRA_HEADLESS_PATH``, ``GHIDRA_HOME``,
           ``GHIDRA_INSTALL_DIR``, ``GHIDRA_PATH``.
        3. ``analyzeHeadless`` on ``PATH``.
        4. Common macOS/Linux/Homebrew installation directories.
    """
    if ghidra_dir is not None:
        return _validate_ghidra_home(Path(ghidra_dir).expanduser(), source="explicit")

    for env_var in ("GHIDRA_HEADLESS_PATH", "GHIDRA_HOME", "GHIDRA_INSTALL_DIR", "GHIDRA_PATH"):
        val = os.environ.get(env_var)
        if val:
            found = _validate_ghidra_home(Path(val).expanduser(), source=f"env:{env_var}")
            if found is not None:
                return found

    which_headless = shutil.which("analyzeHeadless")
    if which_headless:
        found = _validate_ghidra_home(Path(which_headless), source="path")
        if found is not None:
            return found

    search_roots = [
        Path.home() / "Downloads",
        Path.home() / "tools",
        Path.home(),
        Path("/Applications"),
        Path("/opt"),
        Path("/usr/local"),
        Path("/opt/homebrew/Caskroom/ghidra"),
        Path("/usr/share"),
    ]

    candidates: list[Path] = []
    for root in search_roots:
        try:
            if not root.is_dir():
                continue
            for entry in root.iterdir():
                if entry.is_dir() and "ghidra" in entry.name.lower():
                    candidates.append(entry)
                    # Handle nested cask/version directories
                    for sub in entry.iterdir():
                        if sub.is_dir() and (sub / "support" / "analyzeHeadless").is_file():
                            candidates.append(sub)
        except PermissionError:
            continue

    valid_installs: list[GhidraInstallation] = []
    seen_homes: set[Path] = set()
    for candidate in sorted(candidates, key=_version_sort_key, reverse=True):
        install = _validate_ghidra_home(candidate, source="auto_detected")
        if install is not None and install.home not in seen_homes:
            seen_homes.add(install.home)
            valid_installs.append(install)

    if not valid_installs:
        return None

    # Prefer 12.2 if multiple versions are installed, otherwise newest detected
    for install in valid_installs:
        if install.version == "12.2":
            return install
    return valid_installs[0]


def _resolve_java_home() -> str | None:
    """Find a valid JDK (preferring 25+ for Ghidra 12.2) when JAVA_HOME is not set."""
    env_java = os.environ.get("JAVA_HOME")
    if env_java and Path(env_java, "bin", "java").is_file():
        return env_java

    jvm_root = Path("/Library/Java/JavaVirtualMachines")
    if jvm_root.is_dir():
        jdks = sorted(jvm_root.iterdir(), reverse=True)
        for jdk in jdks:
            home = jdk / "Contents" / "Home"
            if (home / "bin" / "java").is_file():
                return str(home)
    return None


def is_supported_binary_format(file_format: str) -> bool:
    """Return True if the identified binary format is supported for automated analysis."""
    return file_format in SUPPORTED_FORMATS or file_format.startswith(("ELF", "PE", "Mach-O"))


def _empty_result(
    *,
    status: str,
    message: str,
    file_path: Path,
    metadata: dict[str, Any],
    sha256: str,
    ghidra_install: GhidraInstallation | None = None,
    stderr: str = "",
) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "ghidra_available": ghidra_install is not None,
        "ghidra": ghidra_install.to_dict() if ghidra_install else None,
        "sha256": sha256,
        "file_metadata": metadata,
        "program": {
            "program_name": file_path.name,
            "executable_format": metadata.get("file_format", "Unknown"),
            "language_id": None,
            "compiler_spec": None,
            "image_base": None,
            "address_size": None,
            "endian": None,
            "entry_points": [],
        },
        "summary": {
            "function_count": 0,
            "internal_function_count": 0,
            "external_function_count": 0,
            "thunk_function_count": 0,
            "decompiled_function_count": 0,
            "total_basic_blocks": 0,
            "total_cfg_edges": 0,
            "max_cyclomatic_complexity": 0,
            "total_branch_blocks": 0,
        },
        "functions": [],
        "call_graph": {"node_count": 0, "edge_count": 0, "nodes": [], "edges": []},
        "stderr": stderr,
    }


def export_ghidra_json(result: dict[str, Any], output_path: str | Path) -> Path:
    """Persist structured Ghidra analysis JSON to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out


def run_ghidra_analysis(
    file_path: str | Path,
    output_json_path: str | Path | None = None,
    ghidra_dir: str | Path | None = None,
    timeout_seconds: int = 180,
    scripts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run headless Ghidra analysis on a binary and return structured JSON results.

    Handles missing Ghidra installations, unsupported binary formats, timeouts,
    and Ghidra execution errors gracefully without raising unhandled crashes.
    """
    validated_path = validate_file(str(file_path))
    metadata = get_file_metadata(validated_path)
    sha256 = calculate_sha256(validated_path)
    ghidra_install = find_ghidra_install(ghidra_dir)

    if not is_supported_binary_format(metadata.get("file_format", "Unknown")):
        result = _empty_result(
            status="unsupported_binary",
            message=(
                f"Binary format '{metadata.get('file_format', 'Unknown')}' is not a supported "
                "executable format (ELF, PE, or Mach-O)."
            ),
            file_path=validated_path,
            metadata=metadata,
            sha256=sha256,
            ghidra_install=ghidra_install,
        )
        if output_json_path:
            export_ghidra_json(result, output_json_path)
        return result

    if ghidra_install is None:
        result = _empty_result(
            status="ghidra_not_found",
            message=(
                "Ghidra installation not found. Set GHIDRA_HOME or GHIDRA_INSTALL_DIR "
                "to your Ghidra 12.2 directory to enable headless decompilation and CFG extraction."
            ),
            file_path=validated_path,
            metadata=metadata,
            sha256=sha256,
            ghidra_install=None,
        )
        if output_json_path:
            export_ghidra_json(result, output_json_path)
        return result

    resolved_scripts_dir = Path(scripts_dir) if scripts_dir else DEFAULT_SCRIPTS_DIR
    if not (resolved_scripts_dir / EXPORT_SCRIPT_NAME).is_file():
        raise FileNotFoundError(
            f"Ghidra export script not found at {resolved_scripts_dir / EXPORT_SCRIPT_NAME}"
        )

    start_time = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="re_insight_ghidra_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        project_dir = tmp_path / "project"
        project_dir.mkdir(parents=True, exist_ok=True)
        raw_json_path = tmp_path / "ghidra_export.json"

        cmd = [
            str(ghidra_install.analyze_headless),
            str(project_dir),
            "re_insight_proj",
            "-import",
            str(validated_path),
            "-overwrite",
            "-scriptPath",
            str(resolved_scripts_dir),
            "-postScript",
            EXPORT_SCRIPT_NAME,
            str(raw_json_path),
            "-deleteProject",
        ]

        env = os.environ.copy()
        java_home = _resolve_java_home()
        if java_home and "JAVA_HOME" not in env:
            env["JAVA_HOME"] = java_home

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            result = _empty_result(
                status="timeout",
                message=f"Ghidra headless analysis timed out after {timeout_seconds} seconds.",
                file_path=validated_path,
                metadata=metadata,
                sha256=sha256,
                ghidra_install=ghidra_install,
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            )
            if output_json_path:
                export_ghidra_json(result, output_json_path)
            return result
        except OSError as exc:
            result = _empty_result(
                status="error",
                message=f"Failed to invoke Ghidra headless analyzer: {exc}",
                file_path=validated_path,
                metadata=metadata,
                sha256=sha256,
                ghidra_install=ghidra_install,
            )
            if output_json_path:
                export_ghidra_json(result, output_json_path)
            return result

        elapsed = round(time.monotonic() - start_time, 3)

        if not raw_json_path.is_file():
            result = _empty_result(
                status="error",
                message=(
                    f"Ghidra headless analysis exited with code {proc.returncode} "
                    "without producing output JSON."
                ),
                file_path=validated_path,
                metadata=metadata,
                sha256=sha256,
                ghidra_install=ghidra_install,
                stderr=proc.stderr[-4000:] if proc.stderr else proc.stdout[-4000:],
            )
            result["execution_time_seconds"] = elapsed
            if output_json_path:
                export_ghidra_json(result, output_json_path)
            return result

        try:
            exported = json.loads(raw_json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            result = _empty_result(
                status="error",
                message=f"Failed to parse Ghidra JSON output: {exc}",
                file_path=validated_path,
                metadata=metadata,
                sha256=sha256,
                ghidra_install=ghidra_install,
                stderr=proc.stderr[-4000:] if proc.stderr else "",
            )
            result["execution_time_seconds"] = elapsed
            if output_json_path:
                export_ghidra_json(result, output_json_path)
            return result

    enriched = enrich_ghidra_cfg_data(exported)
    enriched["ghidra_available"] = True
    enriched["ghidra"] = ghidra_install.to_dict()
    enriched["sha256"] = sha256
    enriched["file_metadata"] = metadata
    enriched["execution_time_seconds"] = elapsed
    enriched["message"] = "Ghidra headless analysis completed successfully."

    if output_json_path:
        export_ghidra_json(enriched, output_json_path)

    return enriched
