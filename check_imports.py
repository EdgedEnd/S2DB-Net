"""
Import integrity checker for S²DB-Net.

Walks through all .py files under src/ and verifies:
  1. Project-internal imports resolve to existing files/modules
  2. No broken cross-references from deleted files

Usage:
    python check_imports.py          # check all
    python check_imports.py --strict # also warn about third-party imports
"""
import ast
import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent / "src"

# Third-party packages used by the project (expected to be installed by user)
THIRD_PARTY = {
    "torch", "torchvision", "torch.nn", "torch.nn.functional", "numpy", "PIL",
    "mmengine", "mmseg", "mmcv", "timm", "fvcore", "triton",
    "h5py", "skimage", "pandas", "matplotlib", "tqdm", "yaml", "tensorboard",
    "selective_scan_cuda_oflex", "selective_scan_cuda_core", "selective_scan_cuda",
}


def collect_py_files(root: Path) -> list[Path]:
    return sorted(f for f in root.rglob("*.py") if "__pycache__" not in str(f))


def parse_imports(filepath: Path) -> list[dict]:
    """Extract all imports from a Python file."""
    with open(filepath, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=str(filepath))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append({
                    "type": "import",
                    "name": alias.name,
                    "lineno": node.lineno,
                })
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                continue
            for alias in node.names:
                imports.append({
                    "type": "from",
                    "module": node.module,
                    "name": alias.name,
                    "lineno": node.lineno,
                    "level": node.level,
                })
    return imports


def resolve_module_path(base_dir: Path, module_path: str) -> Path | None:
    """Try to resolve a dotted module path to a file in the project."""
    parts = module_path.split(".")
    # Try as .py file
    candidate = Path(os.path.join(str(base_dir), *parts) + ".py")
    if candidate.exists():
        return candidate
    # Try as package/__init__.py
    candidate = Path(os.path.join(str(base_dir), *parts, "__init__.py"))
    if candidate.exists():
        return candidate
    return None


def main():
    strict = "--strict" in sys.argv
    all_files = collect_py_files(SRC_DIR)
    file_set = {str(f.relative_to(SRC_DIR)).replace("\\", "/") for f in all_files}

    issues = []
    checked = 0
    ok = 0

    for filepath in all_files:
        rel = str(filepath.relative_to(SRC_DIR)).replace("\\", "/")
        imports = parse_imports(filepath)
        checked += 1

        for imp in imports:
            if imp["type"] == "from" and imp["level"] > 0:
                # Relative import (e.g., from .xxx import y)
                # Resolve relative to the file's directory
                base = filepath.parent
                for _ in range(imp["level"] - 1):
                    base = base.parent
                module_file = resolve_module_path(base, imp["module"])
                if module_file is None:
                    expected_paths = []
                    parts = imp["module"].split(".")
                    candidate_py = Path(os.path.join(str(base), *parts) + ".py")
                    candidate_pkg = Path(os.path.join(str(base), *parts, "__init__.py"))
                    expected_paths.append(str(candidate_py.relative_to(SRC_DIR.parent)))
                    expected_paths.append(str(candidate_pkg.relative_to(SRC_DIR.parent)))
                    issues.append(
                        f"[X] {rel}:{imp['lineno']}  from .{imp['module']} import {imp['name']}"
                        f"\n   Expected: {' or '.join(expected_paths)}"
                    )
                else:
                    ok += 1
                continue

            if imp["type"] == "from":
                module_name = imp["module"]
            else:
                module_name = imp["name"]

            # Check if it's a top-level project module (e.g., "models.xxx", "utils.xxx")
            top = module_name.split(".")[0]
            if top in ("models", "dataloader", "metric", "utils", "configs"):
                resolved = resolve_module_path(SRC_DIR, module_name)
                if resolved is None:
                    issues.append(
                        f"[X] {rel}:{imp['lineno']}  from {module_name} import {imp['name']}"
                        f"\n   File not found"
                    )
                else:
                    ok += 1
            elif top.split(".")[0] in THIRD_PARTY or module_name.split(".")[0] in THIRD_PARTY:
                if strict:
                    print(f"   [-] {rel}:{imp['lineno']}  third-party: {module_name}")
            else:
                # Could be stdlib or unknown — skip silently
                pass

    print(f"\n{'='*60}")
    print(f"Files checked : {checked}")
    print(f"Imports OK   : {ok}")
    print(f"Issues found : {len(issues)}")
    print(f"{'='*60}")

    if issues:
        print(f"\n[X] BROKEN IMPORTS ({len(issues)}):\n")
        for issue in issues:
            print(issue)
        print("\nFix: restore deleted files or update the import path.")
        return 1
    else:
        print("\n[OK] All project-internal imports resolve correctly.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
