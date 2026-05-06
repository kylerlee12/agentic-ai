"""
FEniCS simulation tools for composite material analysis
"""

from typing import Optional, Dict
from pathlib import Path
import json
import logging
import numpy as np

logger = logging.getLogger(__name__)

try:
    from langchain.tools import tool
except ImportError:
    from langchain_core.tools import tool

# FEniCS imports
FENICS_AVAILABLE = False
df = None
plt = None
cm = None

try:
    import os
    import sys
    python_prefix = sys.prefix
    possible_pkgconfig_paths = [
        os.path.join(python_prefix, "lib", "pkgconfig"),
        os.path.join(python_prefix, "share", "pkgconfig"),
    ]
    current_pkg_config_path = os.environ.get("PKG_CONFIG_PATH", "")
    pkg_config_paths = current_pkg_config_path.split(":") if current_pkg_config_path else []
    for pkg_path in possible_pkgconfig_paths:
        if os.path.exists(pkg_path) and pkg_path not in pkg_config_paths:
            pkg_config_paths.insert(0, pkg_path)
    if pkg_config_paths:
        os.environ["PKG_CONFIG_PATH"] = ":".join(pkg_config_paths)

    import dolfin as df
    try:
        import matplotlib.pyplot as plt
        from matplotlib import cm
        MATPLOTLIB_AVAILABLE = True
    except ImportError:
        plt = None
        cm = None
        MATPLOTLIB_AVAILABLE = False

    FENICS_AVAILABLE = True
    logger.info("FEniCS successfully imported")
except (ImportError, RuntimeError) as e:
    logger.warning(f"FEniCS not available: {e}")
    FENICS_AVAILABLE = False


class FEniCSResult:
    """Container for FEniCS simulation results"""

    def __init__(self, mesh_path: str, stress_field_path: Optional[str] = None,
                 displacement_field_path: Optional[str] = None,
                 mesh_image_path: Optional[str] = None,
                 max_stress: Optional[float] = None,
                 max_displacement: Optional[float] = None,
                 simulation_params: Optional[Dict] = None):
        self.mesh_path = mesh_path
        self.stress_field_path = stress_field_path
        self.displacement_field_path = displacement_field_path
        self.mesh_image_path = mesh_image_path
        self.max_stress = max_stress
        self.max_displacement = max_displacement
        self.simulation_params = simulation_params or {}

    def to_dict(self) -> Dict:
        return {
            "mesh_path": self.mesh_path,
            "stress_field_path": self.stress_field_path,
            "displacement_field_path": self.displacement_field_path,
            "mesh_image_path": self.mesh_image_path,
            "max_stress": self.max_stress,
            "max_displacement": self.max_displacement,
            "simulation_params": self.simulation_params
        }


def _parse_json_input(input_str: str) -> Dict:
    """Simple JSON parsing with basic cleanup"""
    if isinstance(input_str, dict):
        return input_str

    if not isinstance(input_str, str):
        return {}

    cleaned = input_str.strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1]

    # Extract nested JSON if wrapped
    if cleaned.startswith('{"input_params"'):
        try:
            outer = json.loads(cleaned)
            if "input_params" in outer:
                inner = outer["input_params"]
                if isinstance(inner, str):
                    return json.loads(inner)
                return inner
        except Exception:
            pass

    try:
        return json.loads(cleaned)
    except Exception:
        return {}


def _load_msh_to_fenics(mesh_path: str):
    """Load Gmsh .msh file into FEniCS mesh format"""
    if not FENICS_AVAILABLE:
        raise ImportError("FEniCS is not installed.")

    mesh_path_obj = Path(mesh_path)
    if not mesh_path_obj.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    try:
        import meshio
        msh = meshio.read(mesh_path)

        # Try XDMF conversion first
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.xdmf', delete=False) as tmp_file:
                xdmf_path = tmp_file.name
            meshio.write(xdmf_path, msh)
            mesh = df.Mesh()
            with df.XDMFFile(xdmf_path) as xdmf:
                xdmf.read(mesh)
            try:
                os.unlink(xdmf_path)
            except Exception:
                pass
            return mesh
        except Exception:
            pass

        # Fallback: direct construction
        points = msh.points
        cells = msh.cells

        triangle_cells = None
        if cells and len(cells) > 0:
            first_cell = cells[0]
            if hasattr(first_cell, 'type') and hasattr(first_cell, 'data'):
                for cell_block in cells:
                    if hasattr(cell_block, 'type') and cell_block.type == "triangle":
                        triangle_cells = cell_block.data
                        break
            elif isinstance(first_cell, tuple):
                for cell_item in cells:
                    if isinstance(cell_item, tuple) and len(cell_item) == 2:
                        if cell_item[0] == "triangle":
                            triangle_cells = cell_item[1]
                            break

        if len(points) > 0 and triangle_cells is not None:
            points_2d = points[:, :2]
            mesh = df.Mesh()
            editor = df.MeshEditor()
            editor.open(mesh, "triangle", 2, 2)
            editor.init_vertices(len(points_2d))
            editor.init_cells(len(triangle_cells))

            for i, point in enumerate(points_2d):
                editor.add_vertex(i, point)
            for i, cell in enumerate(triangle_cells):
                editor.add_cell(i, cell)

            editor.close()
            return mesh
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"meshio loading failed: {e}")

    raise RuntimeError(f"Could not load mesh {mesh_path}. Install meshio: pip install meshio")


def _run_fenics_simulation_impl(
    mesh_path: str,
    material_params: Dict,
    boundary_conditions: Dict,
    output_directory: Optional[str] = None,
    save_images: bool = True
) -> str:
    """Internal implementation of FEniCS simulation"""
    if not FENICS_AVAILABLE:
        return json.dumps({"error": "FEniCS not available.", "success": False})

    try:
        output_dir = Path(output_directory) if output_directory else Path("results") / "simulations"
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading mesh from {mesh_path}")
        mesh = _load_msh_to_fenics(mesh_path)

        # Material parameters
        E_matrix = material_params.get("E_matrix", 3.0e9)
        nu_matrix = material_params.get("nu_matrix", 0.3)
        E_fiber = material_params.get("E_fiber", 70.0e9)
        nu_fiber = material_params.get("nu_fiber", 0.2)

        # Function space
        V = df.VectorFunctionSpace(mesh, 'P', 1)

        # Get mesh bounds for boundary detection
        x_coords = mesh.coordinates()[:, 0]
        y_coords = mesh.coordinates()[:, 1]
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()

        # Boundary conditions
        bc_list = []
        fixed_boundaries = boundary_conditions.get("fixed_boundary", ["left", "bottom"])
        for boundary in fixed_boundaries:
            if boundary == "left":
                bc = df.DirichletBC(V, df.Constant((0.0, 0.0)),
                                   lambda x, on_boundary: on_boundary and df.near(x[0], x_min))
            elif boundary == "bottom":
                bc = df.DirichletBC(V, df.Constant((0.0, 0.0)),
                                   lambda x, on_boundary: on_boundary and df.near(x[1], y_min))
            else:
                continue
            bc_list.append(bc)

        # Apply displacement boundary conditions (prescribed displacement)
        displacements = boundary_conditions.get("displacement", {})
        if displacements:
            for boundary_name, disp_vec in displacements.items():
                if isinstance(disp_vec, (list, tuple)) and len(disp_vec) >= 2:
                    disp_value = df.Constant((float(disp_vec[0]), float(disp_vec[1])))
                elif isinstance(disp_vec, (int, float)):
                    disp_value = df.Constant((float(disp_vec), 0.0))
                else:
                    continue

                tol = 1e-6
                if boundary_name == "right":
                    bc = df.DirichletBC(V, disp_value, lambda x, on_boundary: on_boundary and df.near(x[0], x_max, tol))
                elif boundary_name == "left":
                    bc = df.DirichletBC(V, disp_value, lambda x, on_boundary: on_boundary and df.near(x[0], x_min, tol))
                elif boundary_name == "top":
                    bc = df.DirichletBC(V, disp_value, lambda x, on_boundary: on_boundary and df.near(x[1], y_max, tol))
                elif boundary_name == "bottom":
                    bc = df.DirichletBC(V, disp_value, lambda x, on_boundary: on_boundary and df.near(x[1], y_min, tol))
                else:
                    continue
                bc_list.append(bc)

        # Material properties
        E = E_matrix
        nu = nu_matrix
        mu = E / (2.0 * (1.0 + nu))
        lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

        def epsilon(u):
            return 0.5 * (df.nabla_grad(u) + df.nabla_grad(u).T)

        def sigma(u):
            return lmbda * df.div(u) * df.Identity(2) + 2 * mu * epsilon(u)

        # Variational problem
        u = df.TrialFunction(V)
        v = df.TestFunction(V)
        f = df.Constant((0.0, 0.0))
        a = df.inner(sigma(u), epsilon(v)) * df.dx
        L = df.inner(f, v) * df.dx

        # Apply traction (only if no displacement BC on that boundary)
        tractions = boundary_conditions.get("traction", {})
        if tractions:
            boundary_facets = df.MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
            boundary_facets.set_all(0)

            boundary_id = 1
            for boundary_name in tractions.keys():
                class BoundaryMarker(df.SubDomain):
                    def __init__(self, name, x_min, x_max, y_min, y_max):
                        df.SubDomain.__init__(self)
                        self.name, self.x_min, self.x_max, self.y_min, self.y_max = name, x_min, x_max, y_min, y_max

                    def inside(self, x, on_boundary):
                        if not on_boundary:
                            return False
                        tol = 1e-6
                        if self.name == "right":
                            return df.near(x[0], self.x_max, tol)
                        elif self.name == "left":
                            return df.near(x[0], self.x_min, tol)
                        elif self.name == "top":
                            return df.near(x[1], self.y_max, tol)
                        elif self.name == "bottom":
                            return df.near(x[1], self.y_min, tol)
                        return False

                marker = BoundaryMarker(boundary_name, x_min, x_max, y_min, y_max)
                marker.mark(boundary_facets, boundary_id)
                boundary_id += 1

            ds = df.Measure("ds", domain=mesh, subdomain_data=boundary_facets)
            boundary_id = 1
            for boundary_name, traction_vec in tractions.items():
                t = df.Constant(tuple(traction_vec))
                L += df.inner(t, v) * ds(boundary_id)
                boundary_id += 1

        # Solve
        u = df.Function(V)
        df.solve(a == L, u, bc_list)

        # Compute stress
        W = df.TensorFunctionSpace(mesh, 'P', 1)
        stress = df.project(sigma(u), W)
        VM = df.FunctionSpace(mesh, 'P', 1)
        s = stress - (1.0/3.0) * df.tr(stress) * df.Identity(2)
        von_Mises = df.sqrt(3.0/2.0 * df.inner(s, s))
        von_Mises_projected = df.project(von_Mises, VM)

        # Max values
        stress_values = von_Mises_projected.vector().get_local()
        valid_stress = stress_values[np.isfinite(stress_values)]
        max_stress = np.max(valid_stress) if len(valid_stress) > 0 else 0.0

        u_values = u.vector().get_local()
        num_dofs = len(u_values) // 2
        if num_dofs > 0:
            u_x, u_y = u_values[0::2], u_values[1::2]
            displacement_magnitude = np.sqrt(u_x**2 + u_y**2)
            valid_disp = displacement_magnitude[np.isfinite(displacement_magnitude)]
            max_displacement = np.max(valid_disp) if len(valid_disp) > 0 else 0.0
        else:
            max_displacement = 0.0

        # Results
        results = FEniCSResult(
            mesh_path=mesh_path,
            max_stress=max_stress if np.isfinite(max_stress) else None,
            max_displacement=max_displacement if np.isfinite(max_displacement) else None,
            simulation_params={
                "E_matrix": E_matrix,
                "nu_matrix": nu_matrix,
                "E_fiber": E_fiber,
                "nu_fiber": nu_fiber,
                "boundary_conditions": boundary_conditions
            }
        )

        # Save visualizations
        if save_images and plt is not None and cm is not None:
            try:
                # Mesh
                fig, ax = plt.subplots(figsize=(10, 8))
                df.plot(mesh, linewidth=0.5, color='black')
                plt.title('Mesh Visualization')
                plt.xlabel('X (m)')
                plt.ylabel('Y (m)')
                plt.axis('equal')
                mesh_img_path = output_dir / f"mesh_{Path(mesh_path).stem}.png"
                plt.savefig(mesh_img_path, dpi=150, bbox_inches='tight')
                plt.close()
                results.mesh_image_path = str(mesh_img_path)

                # Stress
                fig, ax = plt.subplots(figsize=(10, 8))
                c = df.plot(von_Mises_projected, cmap=cm.viridis)
                plt.colorbar(c, ax=ax, label='Von Mises Stress (Pa)')
                plt.title('Von Mises Stress Field')
                stress_img_path = output_dir / f"stress_field_{Path(mesh_path).stem}.png"
                plt.savefig(stress_img_path, dpi=150, bbox_inches='tight')
                plt.close()
                results.stress_field_path = str(stress_img_path)

                # Displacement
                V_scalar = df.FunctionSpace(mesh, 'P', 1)
                u_magnitude = df.project(df.sqrt(df.inner(u, u)), V_scalar)
                fig, ax = plt.subplots(figsize=(10, 8))
                c = df.plot(u_magnitude, cmap=cm.plasma)
                plt.colorbar(c, ax=ax, label='Displacement Magnitude (m)')
                plt.title('Displacement Field (Magnitude)')
                disp_img_path = output_dir / f"displacement_field_{Path(mesh_path).stem}.png"
                plt.savefig(disp_img_path, dpi=150, bbox_inches='tight')
                plt.close()
                results.displacement_field_path = str(disp_img_path)
            except Exception as e:
                logger.warning(f"Failed to save images: {e}")

        # Warnings
        warnings_list = []
        if max_stress == 0.0:
            warnings_list.append("WARNING: max_stress is 0.0 - boundary conditions may be incorrect.")
        if max_displacement == 0.0:
            warnings_list.append("WARNING: max_displacement is 0.0 - boundary conditions may be incorrect.")

        results_dict = results.to_dict()
        if warnings_list:
            results_dict["warnings"] = warnings_list

        return json.dumps({
            "success": True,
            "results": results_dict,
            "max_stress": results.max_stress,
            "max_displacement": results.max_displacement,
            "output_directory": str(output_dir),
            "warnings": warnings_list if warnings_list else None
        }, indent=2, allow_nan=False)

    except Exception as e:
        logger.error(f"FEniCS simulation failed: {e}", exc_info=True)
        return json.dumps({"success": False, "error": str(e)})


@tool
def run_fenics_simulation_wrapper(input_params: str) -> str:
    """Wrapper for FEniCS simulation with flexible JSON input."""
    try:
        from datetime import datetime

        # Save input
        project_root = Path(__file__).resolve().parent.parent.parent
        input_save_dir = project_root / "results" / "simulations" / "inputs"
        input_save_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        input_file_path = input_save_dir / f"input_params_{timestamp}.json"

        try:
            with open(input_file_path, 'w', encoding='utf-8') as f:
                if isinstance(input_params, str):
                    f.write(input_params)
                else:
                    json.dump(input_params, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save input: {e}")

        # Parse input
        params = _parse_json_input(input_params)

        # Extract parameters (accept both mesh_path and mesh_file)
        mesh_path = params.get("mesh_path") or params.get("mesh_file")
        material_params = params.get("material_params", {})
        boundary_conditions = params.get("boundary_conditions", {})

        # Handle string parameters
        if isinstance(material_params, str):
            try:
                material_params = json.loads(material_params)
            except Exception:
                material_params = {}
        if isinstance(boundary_conditions, str):
            try:
                boundary_conditions = json.loads(boundary_conditions)
            except Exception:
                boundary_conditions = {}

        # Defaults
        if not material_params:
            material_params = {"E_matrix": 3.5e9, "nu_matrix": 0.35, "E_fiber": 230e9, "nu_fiber": 0.2}
        if not boundary_conditions:
            boundary_conditions = {"fixed_boundary": ["left", "bottom"], "traction": {"right": [1e6, 0]}}

        # Fix traction format
        if "traction" in boundary_conditions:
            traction = boundary_conditions["traction"]
            if isinstance(traction, list):
                boundary_name = traction[0] if isinstance(traction[0], str) else "right"
                force = traction[1] if len(traction) > 1 else 1e6
                boundary_conditions["traction"] = {boundary_name: [force, 0]}
            elif not isinstance(traction, dict):
                boundary_conditions["traction"] = {"right": [1e6, 0]}

        if not mesh_path:
            return json.dumps({"success": False, "error": "mesh_path is required"})

        # Save parsed params
        try:
            parsed_path = input_save_dir / f"parsed_params_{timestamp}.json"
            with open(parsed_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "mesh_path": mesh_path,
                    "material_params": material_params,
                    "boundary_conditions": boundary_conditions
                }, f, indent=2)
        except Exception:
            pass

        # Run simulation
        result_json = _run_fenics_simulation_impl(
            mesh_path=mesh_path,
            material_params=material_params,
            boundary_conditions=boundary_conditions,
            output_directory=params.get("output_directory"),
            save_images=params.get("save_images", True)
        )

        # Add input file reference
        try:
            result_dict = json.loads(result_json)
            if isinstance(result_dict, dict):
                result_dict["input_file"] = str(input_file_path)
                result_json = json.dumps(result_dict, indent=2)
        except Exception:
            pass

        return result_json

    except Exception as e:
        logger.error(f"Wrapper failed: {e}", exc_info=True)
        return json.dumps({"success": False, "error": str(e)})
