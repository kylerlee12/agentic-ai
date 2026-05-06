"""
RVE homogenization: runs FEniCS/DOLFINx analysis or falls back to analytical approximation.
"""
import json
import subprocess
import sys
from pathlib import Path


def _analytical_effective_properties(
    E_matrix: float,
    nu_matrix: float,
    E_inclusion: float,
    nu_inclusion: float,
    vf: float,
) -> dict:
    """
    Mori-Tanaka / Rule of mixtures approximation for 2D plane strain.
    Used when FEniCS is not available.
    """
    K_m = E_matrix / (3 * (1 - 2 * nu_matrix))
    G_m = E_matrix / (2 * (1 + nu_matrix))
    K_i = E_inclusion / (3 * (1 - 2 * nu_inclusion))
    G_i = E_inclusion / (2 * (1 + nu_inclusion))

    # 2D plane-strain bulk modulus
    K_m_2d = K_m + G_m
    K_i_2d = K_i + G_i

    # Mori-Tanaka for bulk modulus (simplified)
    K_eff_2d = K_m_2d + vf * (K_i_2d - K_m_2d) / (1 + (1 - vf) * (K_i_2d - K_m_2d) / (K_m_2d + G_m))
    G_eff = G_m + vf * (G_i - G_m) / (1 + (1 - vf) * (G_i - G_m) / (G_m + G_m * (K_m + 2 * G_m) / (2 * (K_m + G_m))))

    # Back to 3D-like E, nu for reporting
    E_eff = 4 * K_eff_2d * G_eff / (K_eff_2d + G_eff)
    nu_eff = (K_eff_2d - G_eff) / (K_eff_2d + G_eff)

    return {
        "E_eff": round(E_eff, 4),
        "nu_eff": round(nu_eff, 4),
        "G_eff": round(G_eff, 4),
        "K_eff_2d": round(K_eff_2d, 4),
    }


def run_rve_analysis(
    mesh_path: str,
    E_matrix: float,
    nu_matrix: float,
    E_inclusion: float,
    nu_inclusion: float,
    volume_fraction: float,
    use_fenics: bool = True,
) -> dict:
    """
    Run RVE homogenization. Tries FEniCS/DOLFINx if available and use_fenics=True,
    else uses analytical approximation.
    """
    if use_fenics:
        result = _try_fenics_analysis(
            mesh_path=mesh_path,
            E_matrix=E_matrix,
            nu_matrix=nu_matrix,
            E_inclusion=E_inclusion,
            nu_inclusion=nu_inclusion,
        )
        if result.get("success"):
            return result

    # Fallback to analytical
    out = _analytical_effective_properties(
        E_matrix=E_matrix,
        nu_matrix=nu_matrix,
        E_inclusion=E_inclusion,
        nu_inclusion=nu_inclusion,
        vf=volume_fraction,
    )
    out["success"] = True
    out["method"] = "analytical_approximation"
    return out


def _try_fenics_analysis(
    mesh_path: str,
    E_matrix: float,
    nu_matrix: float,
    E_inclusion: float,
    nu_inclusion: float,
) -> dict:
    """
    Attempt to run user-provided FEniCS/DOLFINx script.
    If material_rag/scripts/rve_fenics.py exists, it will be called with:
      mesh_path, E_matrix, nu_matrix, E_inclusion, nu_inclusion
    and must print JSON with E_eff, nu_eff, G_eff.
    """
    script_path = Path(__file__).parent.parent / "scripts" / "rve_fenics.py"
    if not script_path.exists():
        return {"success": False}

    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                mesh_path,
                str(E_matrix),
                str(nu_matrix),
                str(E_inclusion),
                str(nu_inclusion),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode == 0 and proc.stdout:
            data = json.loads(proc.stdout.strip())
            if data.get("success"):
                return data
        if proc.stderr:
            return {"success": False, "error": proc.stderr.strip()}
    except Exception:
        pass
    return {"success": False}
