#!/usr/bin/env python3
"""
Finite-element homogenization for 2D RVE meshes.

Expected CLI:
  python rve_fenics.py <mesh_path> <E_matrix> <nu_matrix> <E_inclusion> <nu_inclusion>

Prints a single JSON object to stdout:
  {"success": true, "E_eff": ..., "nu_eff": ..., "G_eff": ..., "method": "..."}
"""

import json
import sys
from pathlib import Path


def _fail(message: str) -> None:
    print(json.dumps({"success": False, "error": message}))


def _compute_lame(E: float, nu: float) -> tuple[float, float]:
    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return lmbda, mu


def main() -> None:
    if len(sys.argv) < 6:
        _fail("Usage: rve_fenics.py <mesh_path> <E_matrix> <nu_matrix> <E_inclusion> <nu_inclusion>")
        return

    mesh_path = Path(sys.argv[1])
    try:
        E_matrix = float(sys.argv[2])
        nu_matrix = float(sys.argv[3])
        E_inclusion = float(sys.argv[4])
        nu_inclusion = float(sys.argv[5])
    except ValueError:
        _fail("Material parameters must be numeric.")
        return

    if not mesh_path.exists():
        _fail(f"Mesh file not found: {mesh_path}")
        return

    try:
        import dolfin as df
        import meshio
        import numpy as np
    except Exception as exc:
        _fail(f"FEniCS dependencies unavailable: {exc}")
        return

    try:
        msh = meshio.read(str(mesh_path))
        tri_cells = None
        for cb in msh.cells:
            if cb.type == "triangle":
                tri_cells = cb.data
                break
        if tri_cells is None:
            _fail("No triangle cells found in mesh.")
            return

        # Physical tags from Gmsh (matrix=1, inclusion=2 in this project).
        tri_tags = None
        cdict = getattr(msh, "cell_data_dict", {})
        if isinstance(cdict, dict):
            gmsh_phys = cdict.get("gmsh:physical", {})
            tri_tags = gmsh_phys.get("triangle")

        points_2d = msh.points[:, :2]

        mesh = df.Mesh()
        editor = df.MeshEditor()
        editor.open(mesh, "triangle", 2, 2)
        editor.init_vertices(len(points_2d))
        editor.init_cells(len(tri_cells))
        for i, p in enumerate(points_2d):
            editor.add_vertex(i, p)
        for i, c in enumerate(tri_cells):
            editor.add_cell(i, c)
        editor.close()

        cell_markers = df.MeshFunction("size_t", mesh, mesh.topology().dim(), 1)
        if tri_tags is not None and len(tri_tags) == len(tri_cells):
            for idx, cell in enumerate(df.cells(mesh)):
                cell_markers[cell] = int(tri_tags[idx])

        DG0 = df.FunctionSpace(mesh, "DG", 0)
        lam = df.Function(DG0)
        mu = df.Function(DG0)

        lmbda_m, mu_m = _compute_lame(E_matrix, nu_matrix)
        lmbda_i, mu_i = _compute_lame(E_inclusion, nu_inclusion)

        lam_values = lam.vector().get_local()
        mu_values = mu.vector().get_local()
        for cell in df.cells(mesh):
            dof = DG0.dofmap().cell_dofs(cell.index())[0]
            tag = int(cell_markers[cell])
            if tag == 2:
                lam_values[dof] = lmbda_i
                mu_values[dof] = mu_i
            else:
                lam_values[dof] = lmbda_m
                mu_values[dof] = mu_m
        lam.vector().set_local(lam_values)
        mu.vector().set_local(mu_values)
        lam.vector().apply("insert")
        mu.vector().apply("insert")

        V = df.VectorFunctionSpace(mesh, "P", 1)
        u = df.TrialFunction(V)
        v = df.TestFunction(V)

        def eps(w):
            return 0.5 * (df.grad(w) + df.grad(w).T)

        def sigma(w):
            return lam * df.tr(eps(w)) * df.Identity(2) + 2.0 * mu * eps(w)

        a = df.inner(sigma(u), eps(v)) * df.dx
        L = df.inner(df.Constant((0.0, 0.0)), v) * df.dx

        x_min = float(np.min(points_2d[:, 0]))
        x_max = float(np.max(points_2d[:, 0]))
        y_min = float(np.min(points_2d[:, 1]))
        y_max = float(np.max(points_2d[:, 1]))
        Lx = max(x_max - x_min, 1e-12)
        Ly = max(y_max - y_min, 1e-12)
        eps0 = 1e-3
        tol = 1e-7

        def avg_sigma_from_bc(bcs: list[df.DirichletBC]) -> tuple[float, float]:
            uh = df.Function(V)
            df.solve(a == L, uh, bcs)
            area = df.assemble(df.Constant(1.0) * df.dx(domain=mesh))
            sxx = df.assemble(sigma(uh)[0, 0] * df.dx) / area
            syy = df.assemble(sigma(uh)[1, 1] * df.dx) / area
            return float(sxx), float(syy)

        # Case 1: impose average exx = eps0 (all boundaries kinematically constrained).
        u_case1 = df.Expression(("eps0*(x[0]-x0)/Lx", "0.0"), degree=1, eps0=eps0, x0=x_min, Lx=Lx)
        bc_case1 = df.DirichletBC(V, u_case1, "on_boundary")
        sxx_1, syy_1 = avg_sigma_from_bc([bc_case1])

        # Case 2: impose average eyy = eps0.
        u_case2 = df.Expression(("0.0", "eps0*(x[1]-y0)/Ly"), degree=1, eps0=eps0, y0=y_min, Ly=Ly)
        bc_case2 = df.DirichletBC(V, u_case2, "on_boundary")
        sxx_2, syy_2 = avg_sigma_from_bc([bc_case2])

        # Orthotropic -> isotropic reduction using symmetric part of effective stiffness.
        C11 = sxx_1 / eps0
        C22 = syy_2 / eps0
        C12 = 0.5 * ((syy_1 / eps0) + (sxx_2 / eps0))
        C11_iso = 0.5 * (C11 + C22)

        # Plane-stress style back-out for scalar reporting.
        nu_eff = C12 / max(C11_iso, 1e-12)
        E_eff = C11_iso * (1.0 - nu_eff * nu_eff)
        G_eff = E_eff / (2.0 * (1.0 + nu_eff))
        K_eff_2d = 0.5 * (C11_iso + C12)

        out = {
            "success": True,
            "E_eff": round(float(E_eff), 4),
            "nu_eff": round(float(nu_eff), 4),
            "G_eff": round(float(G_eff), 4),
            "K_eff_2d": round(float(K_eff_2d), 4),
            "C11": round(float(C11), 4),
            "C22": round(float(C22), 4),
            "C12": round(float(C12), 4),
            "method": "fenics_fe_homogenization",
        }
        print(json.dumps(out))
    except Exception as exc:
        _fail(str(exc))


if __name__ == "__main__":
    main()
