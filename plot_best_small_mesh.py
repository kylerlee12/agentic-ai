from pathlib import Path
import json

import meshio
import matplotlib.pyplot as plt


def main() -> None:
    summary_path = Path("successful_results/heavy_small_mesh_search_best.json")
    if not summary_path.exists():
        print("Best-design summary not found:", summary_path)
        return

    with summary_path.open("r", encoding="utf-8") as f:
        best = json.load(f)

    mesh_info = best.get("mesh") or {}
    mesh_path = Path(mesh_info.get("mesh_path", ""))
    if not mesh_path.exists():
        print("Mesh file not found:", mesh_path)
        return

    print("Loading mesh from:", mesh_path)
    mesh = meshio.read(str(mesh_path))

    # 2D coordinates
    x = mesh.points[:, 0]
    y = mesh.points[:, 1]

    triangles = None
    for cells in mesh.cells:
        if cells.type in ("triangle", "tri"):
            triangles = cells.data
            break
    if triangles is None:
        print("No triangle elements found in mesh, nothing to plot.")
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.triplot(x, y, triangles, linewidth=0.2, color="black")
    ax.set_aspect("equal")
    ax.set_title(mesh_path.name)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # Save PNG in successful_results
    png_path = Path("successful_results") / f"{mesh_path.stem}_small_best.png"
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close(fig)

    print("Saved PNG:", png_path)


if __name__ == "__main__":
    main()

