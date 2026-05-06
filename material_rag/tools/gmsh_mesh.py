"""Gmsh mesh generation for 2D RVE (unit cell with circular inclusion)."""
import os
from pathlib import Path


def generate_rve_mesh(
    output_dir: str,
    cell_size: float = 1.0,
    inclusion_radius: float = 0.3,
    mesh_size: float = 0.05,
    run_id: str = "default",
) -> dict:
    """
    Generate 2D RVE mesh: square unit cell with circular inclusion.
    Returns dict with mesh_path and metadata.
    """
    try:
        import gmsh
    except ImportError:
        return {
            "success": False,
            "error": "gmsh not installed. Run: pip install gmsh",
        }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    mesh_file = output_path / f"rve_mesh_{run_id}.msh"

    try:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("rve")

        h = cell_size / 2

        # Square: 4 corners
        p1 = gmsh.model.geo.addPoint(-h, -h, 0, mesh_size)
        p2 = gmsh.model.geo.addPoint(h, -h, 0, mesh_size)
        p3 = gmsh.model.geo.addPoint(h, h, 0, mesh_size)
        p4 = gmsh.model.geo.addPoint(-h, h, 0, mesh_size)

        # Square edges
        l1 = gmsh.model.geo.addLine(p1, p2)
        l2 = gmsh.model.geo.addLine(p2, p3)
        l3 = gmsh.model.geo.addLine(p3, p4)
        l4 = gmsh.model.geo.addLine(p4, p1)

        # Circle (inclusion) centered at origin
        c = gmsh.model.geo.addPoint(0, 0, 0, mesh_size)
        circle = gmsh.model.geo.addCircleArc
        pc1 = gmsh.model.geo.addPoint(inclusion_radius, 0, 0, mesh_size)
        pc2 = gmsh.model.geo.addPoint(-inclusion_radius, 0, 0, mesh_size)
        pc3 = gmsh.model.geo.addPoint(0, inclusion_radius, 0, mesh_size)
        pc4 = gmsh.model.geo.addPoint(0, -inclusion_radius, 0, mesh_size)
        c1 = circle(pc1, c, pc3)
        c2 = circle(pc3, c, pc2)
        c3 = circle(pc2, c, pc4)
        c4 = circle(pc4, c, pc1)

        # Curve loop: square
        loop_sq = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
        # Curve loop: circle
        loop_c = gmsh.model.geo.addCurveLoop([c1, c2, c3, c4])

        # Surface: matrix = square - circle
        s_matrix = gmsh.model.geo.addPlaneSurface([loop_sq, loop_c])
        s_inclusion = gmsh.model.geo.addPlaneSurface([loop_c])

        gmsh.model.geo.synchronize()

        # Physical groups
        gmsh.model.addPhysicalGroup(2, [s_matrix], 1)
        gmsh.model.setPhysicalName(2, 1, "matrix")
        gmsh.model.addPhysicalGroup(2, [s_inclusion], 2)
        gmsh.model.setPhysicalName(2, 2, "inclusion")

        gmsh.model.mesh.generate(2)
        gmsh.write(str(mesh_file))
        gmsh.finalize()

        import math
        vf = (math.pi * inclusion_radius**2) / (cell_size**2)

        return {
            "success": True,
            "mesh_path": str(mesh_file),
            "cell_size": cell_size,
            "inclusion_radius": inclusion_radius,
            "volume_fraction": round(vf, 4),
            "mesh_size": mesh_size,
        }
    except Exception as e:
        try:
            gmsh.finalize()
        except Exception:
            pass
        return {"success": False, "error": str(e)}
