from pathlib import Path

import matplotlib.pyplot as plt
import meshio

from material_rag.tools.gmsh_mesh import generate_rve_mesh


def main() -> None:
    # 1) Generate a denser RVE mesh
    out = generate_rve_mesh(
        output_dir="successful_results",
        cell_size=1.0,
        inclusion_radius=0.35,  # larger fiber, higher volume fraction
        mesh_size=0.01,         # finer mesh → more elements
        run_id="dense",
    )
    print("Mesh generation:", out)
    if not out.get("success"):
        print("Mesh generation failed, aborting.")
        return

    mesh_path = Path(out["mesh_path"])
    if not mesh_path.exists():
        print("Mesh file not found:", mesh_path)
        return

    # 2) Convert the .msh mesh to a PNG image
    mesh = meshio.read(str(mesh_path))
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

    png_path = mesh_path.with_suffix(".png")
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close(fig)

    print("Saved PNG:", png_path)


if __name__ == "__main__":
    main()

