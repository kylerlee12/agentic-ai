from pathlib import Path
import json
import math
import random

from material_rag.tools.gmsh_mesh import generate_rve_mesh
from material_rag.tools.fenics_rve import run_rve_analysis


def main() -> None:
    # Target effective properties (tweak as desired)
    target_E = 90.0  # GPa
    target_nu = 0.3

    # Search settings: many iterations, small radii, very fine mesh
    n_iterations = 100  # increase if you want it to take even longer
    cell_size = 1.0
    mesh_size = 0.005  # VERY fine mesh → many elements → slow/complex
    radius_min, radius_max = 0.03, 0.12  # small inclusions
    E_inc_min, E_inc_max = 120.0, 260.0  # GPa
    nu_inc_min, nu_inc_max = 0.20, 0.35

    workspace = Path("material_rag/workspace")
    workspace.mkdir(parents=True, exist_ok=True)

    best = None
    best_err = math.inf

    print(f"Target: E_eff={target_E} GPa, nu_eff={target_nu}")
    print(
        f"Running {n_iterations} iterations with mesh_size={mesh_size}, "
        f"radius in [{radius_min}, {radius_max}]"
    )

    for i in range(1, n_iterations + 1):
        r = random.uniform(radius_min, radius_max)
        E_inc = random.uniform(E_inc_min, E_inc_max)
        nu_inc = random.uniform(nu_inc_min, nu_inc_max)

        print("\n" + "=" * 60)
        print(f"ITERATION {i} / {n_iterations}")
        print("=" * 60)
        print(
            f"inclusion_radius={r:.4f}, E_inclusion={E_inc:.1f} GPa, "
            f"nu_inclusion={nu_inc:.3f}"
        )

        mesh_out = generate_rve_mesh(
            output_dir=str(workspace),
            cell_size=cell_size,
            inclusion_radius=r,
            mesh_size=mesh_size,
            run_id=f"small_{i}",
        )
        print("Mesh result:", mesh_out)
        if not mesh_out.get("success"):
            print("Mesh generation failed, skipping.")
            continue

        rve_out = run_rve_analysis(
            mesh_path=mesh_out["mesh_path"],
            E_matrix=70.0,
            nu_matrix=0.30,
            E_inclusion=E_inc,
            nu_inclusion=nu_inc,
            volume_fraction=mesh_out["volume_fraction"],
        )
        print("RVE result:", rve_out)
        if not rve_out.get("success"):
            print("RVE analysis failed, skipping.")
            continue

        E_eff = rve_out.get("E_eff")
        nu_eff = rve_out.get("nu_eff")
        if E_eff is None or nu_eff is None:
            print("Missing E_eff/nu_eff, skipping.")
            continue

        # Error metric (weighted)
        rel_E = (E_eff - target_E) / max(abs(target_E), 1e-6)
        rel_nu = (nu_eff - target_nu) / 0.05
        err = rel_E * rel_E + rel_nu * rel_nu

        print(f"Error metric: {err:.4f}")

        if err < best_err:
            best_err = err
            best = {
                "iteration": i,
                "inclusion_radius": r,
                "E_inclusion": E_inc,
                "nu_inclusion": nu_inc,
                "mesh": mesh_out,
                "rve": rve_out,
                "error": err,
            }
            print(">>> New best design so far <<<")

    if best is None:
        print("\nNo successful designs found.")
        return

    print("\n" + "#" * 60)
    print("BEST DESIGN FOUND")
    print("#" * 60)
    print(json.dumps(best, indent=2))

    # Save summary to successful_results
    out_dir = Path("successful_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "heavy_small_mesh_search_best.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    print(f"\nSaved best design summary to {summary_path}")


if __name__ == "__main__":
    main()

