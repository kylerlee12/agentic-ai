"""Student Agent: 2B Qwen model that generates mesh and runs RVE analysis."""
import json
import uuid
from pathlib import Path

from langchain_community.llms import Ollama
from langchain_classic.agents import Tool, initialize_agent, AgentType

from .rag.setup import build_retriever
from .tools.gmsh_mesh import generate_rve_mesh
from .tools.fenics_rve import run_rve_analysis
from .tools.fenics_tools import run_fenics_simulation_wrapper


# Working directory for this run
WORK_DIR = Path(__file__).parent / "workspace"


def _retrieve_knowledge(query: str) -> str:
    retriever = build_retriever()
    if not retriever:
        return "No knowledge base loaded."
    docs = retriever.invoke(query) if hasattr(retriever, "invoke") else retriever.get_relevant_documents(query)
    if not docs:
        return "No relevant notes found."
    return "\n".join(doc.page_content for doc in docs)


def _generate_mesh(
    cell_size: float = 1.0,
    inclusion_radius: float = 0.3,
    mesh_size: float = 0.05,
) -> str:
    """Generate RVE mesh with Gmsh. Input: cell_size,inclusion_radius,mesh_size (comma-separated floats)."""
    try:
        run_id = str(uuid.uuid4())[:8]
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        out = generate_rve_mesh(
            output_dir=str(WORK_DIR),
            cell_size=float(cell_size),
            inclusion_radius=float(inclusion_radius),
            mesh_size=float(mesh_size),
            run_id=run_id,
        )
        return json.dumps(out)
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


def _run_rve(
    mesh_path: str,
    E_matrix: float,
    nu_matrix: float,
    E_inclusion: float,
    nu_inclusion: float,
    volume_fraction: float,
) -> str:
    """
    Run RVE homogenization. Input JSON string with keys:
    mesh_path, E_matrix, nu_matrix, E_inclusion, nu_inclusion, volume_fraction
    """
    try:
        out = run_rve_analysis(
            mesh_path=mesh_path,
            E_matrix=float(E_matrix),
            nu_matrix=float(nu_matrix),
            E_inclusion=float(E_inclusion),
            nu_inclusion=float(nu_inclusion),
            volume_fraction=float(volume_fraction),
        )
        return json.dumps(out)
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


def create_student_agent():
    llm = Ollama(model="qwen3-vl:2b", temperature=0, timeout=300)

    def generate_mesh_simple(args: str) -> str:
        parts = [p.strip() for p in args.split(",")]
        if len(parts) >= 3:
            return _generate_mesh(float(parts[0]), float(parts[1]), float(parts[2]))
        return json.dumps({"success": False, "error": "Need cell_size,inclusion_radius,mesh_size"})

    def run_rve_simple(args: str) -> str:
        try:
            d = json.loads(args)
            return _run_rve(
                d["mesh_path"],
                d["E_matrix"],
                d["nu_matrix"],
                d["E_inclusion"],
                d["nu_inclusion"],
                d["volume_fraction"],
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})

    def design_rve_all_in_one(args: str) -> str:
        """One-step: generate mesh and run RVE. Input: cell_size,inclusion_radius,mesh_size,E_matrix,nu_matrix,E_inclusion,nu_inclusion (7 numbers)"""
        try:
            parts = [float(p.strip()) for p in args.split(",")]
            if len(parts) < 7:
                return json.dumps({"success": False, "error": "Need 7 values: cell_size,inclusion_radius,mesh_size,E_matrix,nu_matrix,E_inclusion,nu_inclusion"})
            cs, ir, ms, E_m, nu_m, E_i, nu_i = parts[:7]
            run_id = str(uuid.uuid4())[:8]
            WORK_DIR.mkdir(parents=True, exist_ok=True)
            mesh_out = generate_rve_mesh(str(WORK_DIR), cell_size=cs, inclusion_radius=ir, mesh_size=ms, run_id=run_id)
            if not mesh_out.get("success"):
                return json.dumps(mesh_out)
            vf = mesh_out.get("volume_fraction", 0.28)
            rve_out = run_rve_analysis(mesh_out["mesh_path"], E_m, nu_m, E_i, nu_i, vf)
            return json.dumps(rve_out)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)})

    tools = [
        Tool(
            name="RetrieveKnowledge",
            func=_retrieve_knowledge,
            description="Retrieve material properties, Gmsh parameters, or RVE theory from the knowledge base.",
        ),
        Tool(
            name="GenerateMesh",
            func=generate_mesh_simple,
            description="Generate RVE mesh with Gmsh. Input: cell_size,inclusion_radius,mesh_size (e.g. 1.0,0.3,0.05)",
        ),
        Tool(
            name="RunRVE",
            func=run_rve_simple,
            description="Run RVE homogenization. Input: JSON with mesh_path, E_matrix, nu_matrix, E_inclusion, nu_inclusion, volume_fraction. All numbers.",
        ),
        Tool(
            name="DesignRVE",
            func=design_rve_all_in_one,
            description="Generate mesh AND run RVE in one step. Input: cell_size,inclusion_radius,mesh_size,E_matrix,nu_matrix,E_inclusion,nu_inclusion (7 comma-separated numbers). Returns E_eff, nu_eff, G_eff.",
        ),
        Tool(
            name="RunFEniCSSimulation",
            func=lambda args: run_fenics_simulation_wrapper.invoke(args),
            description="Run FEniCS elasticity simulation on a mesh. Input: JSON with mesh_path (or mesh_file), optional material_params (E_matrix, nu_matrix, E_fiber, nu_fiber), boundary_conditions (fixed_boundary, traction, displacement). Returns max_stress, max_displacement, and paths to stress/displacement field images.",
        ),
    ]

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
    )
