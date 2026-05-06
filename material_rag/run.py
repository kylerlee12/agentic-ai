#!/usr/bin/env python3
"""
Run the material design RAG framework.

Usage:
  python -m material_rag.run

Or from project root:
  python -m material_rag.run
"""
import json
import subprocess
import sys
from pathlib import Path

from material_rag.orchestrator import run_material_design


def _open_file_with_default_app(path: Path) -> bool:
    """Open a file with the OS default app. Returns True on launch."""
    if not path.exists():
        return False
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(path)])
        elif sys.platform.startswith("win"):
            subprocess.Popen(["cmd", "/c", "start", "", str(path)])
        else:
            return False
        return True
    except Exception:
        return False


def _autodisplay_final_mesh_png(result: dict) -> None:
    """Try to auto-open the final best mesh PNG from artifact outputs."""
    if not isinstance(result, dict):
        return

    artifacts_dir = result.get("artifacts_dir")
    if not artifacts_dir:
        return

    run_dir = Path(str(artifacts_dir))
    summary_path = run_dir / "best_design_summary.json"
    if not summary_path.exists():
        return

    try:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
    except Exception:
        return

    mesh_image_path = summary.get("mesh_image_path")
    if not mesh_image_path:
        return

    image_path = Path(str(mesh_image_path))
    if _open_file_with_default_app(image_path):
        print(f"Auto-opened final mesh image: {image_path}")
    else:
        print(f"Final mesh image available at: {image_path}")


def main():
    print("Material Design RAG Framework")
    print("=" * 40)

    # Example: design for E_eff ~ 80 GPa, nu_eff ~ 0.3
    desired = {"E_eff": 80, "nu_eff": 0.3}

    max_iterations = 60

    if len(sys.argv) > 1:
        try:
            desired = json.loads(sys.argv[1])
        except json.JSONDecodeError:
            print("Usage: python -m material_rag.run [desired_properties_json] [max_iterations]")
            print('Example: python -m material_rag.run \'{"E_eff": 80, "nu_eff": 0.3}\' 80')
            sys.exit(1)
    if len(sys.argv) > 2:
        try:
            max_iterations = int(sys.argv[2])
        except ValueError:
            print("max_iterations must be an integer.")
            sys.exit(1)

    print(f"Target properties: {desired}")
    print(f"Max iterations: {max_iterations}")
    result = run_material_design(desired_properties=desired, max_iterations=max_iterations)
    _autodisplay_final_mesh_png(result)
    print("\n" + "=" * 40)
    print("FINAL RESULT")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
