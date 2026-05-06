"""
Gmsh-specific tools for LangChain agent
"""

from typing import Optional
try:
    from langchain.tools import tool
except ImportError:
    # Fallback for newer LangChain versions
    from langchain_core.tools import tool
import logging

logger = logging.getLogger(__name__)


@tool
def validate_gmsh_code(code: str) -> str:
    """
    Validates Gmsh Python code for syntax errors and basic requirements.

    Args:
        code: The Gmsh Python code to validate

    Returns:
        Validation result message
    """
    try:
        # Check for gmsh import
        if "import gmsh" not in code and "from gmsh" not in code:
            return "ERROR: Missing gmsh import statement"

        # Try to compile (syntax check)
        compile(code, '<string>', 'exec')
        return "SUCCESS: Code is syntactically valid and includes gmsh import"

    except SyntaxError as e:
        return f"ERROR: Syntax error - {str(e)}"
    except Exception as e:
        return f"ERROR: Validation failed - {str(e)}"


@tool
def get_gmsh_api_reference(api_function: str) -> str:
    """
    Returns information about a specific Gmsh API function.
    This is a placeholder - in a real implementation, you might query documentation.

    Args:
        api_function: Name of the Gmsh API function (e.g., 'gmsh.model.geo.addPoint')

    Returns:
        Information about the API function
    """
    # Common Gmsh API patterns
    api_info = {
        "addPoint": "gmsh.model.geo.addPoint(x, y, z, meshSize, tag) - Add a point",
        "addLine": "gmsh.model.geo.addLine(startTag, endTag, tag) - Add a line",
        "addPlaneSurface": "gmsh.model.geo.addPlaneSurface(wireTags, tag) - Add a plane surface",
        "addBox": "gmsh.model.occ.addBox(x, y, z, dx, dy, dz, tag) - Add a box",
        "mesh": "gmsh.model.mesh.generate(dim) - Generate mesh of dimension dim",
        "write": "gmsh.write(filename) - Write mesh to file",
        "initialize": "gmsh.initialize() - Initialize Gmsh",
        "finalize": "gmsh.finalize() - Finalize Gmsh",
    }

    for key, value in api_info.items():
        if key.lower() in api_function.lower():
            return value

    return f"Information about '{api_function}': Common Gmsh API functions include addPoint, addLine, addPlaneSurface, addBox, mesh.generate, write, initialize, and finalize."


@tool
def suggest_mesh_parameters(geometry_type: str, dimension: int = 2) -> str:
    """
    Suggests appropriate mesh parameters for a given geometry type.

    Args:
        geometry_type: Type of geometry (e.g., 'square', 'circle', 'box', 'sphere')
        dimension: Dimension of the mesh (2 or 3)

    Returns:
        Suggested mesh parameters
    """
    suggestions = {
        "square": {
            "mesh_size": 0.1,
            "algorithm": 6,  # Frontal-Delaunay
            "smoothing": 5
        },
        "circle": {
            "mesh_size": 0.1,
            "algorithm": 6,
            "smoothing": 5
        },
        "box": {
            "mesh_size": 0.2,
            "algorithm": 1,  # Delaunay
            "smoothing": 3
        },
        "sphere": {
            "mesh_size": 0.2,
            "algorithm": 1,
            "smoothing": 3
        }
    }

    geom_lower = geometry_type.lower()
    for key, params in suggestions.items():
        if key in geom_lower:
            return f"For {geometry_type} ({dimension}D): mesh_size={params['mesh_size']}, algorithm={params['algorithm']}, smoothing={params['smoothing']}"

    return f"Default parameters for {geometry_type}: mesh_size=0.1, algorithm=6 (2D) or 1 (3D)"


# Import executor tools
from .gmsh_executor import execute_gmsh_code, execute_gmsh_code_with_params

# Import composite material tools
from .composite_tools import (
    generate_composite_layered_mesh,
    generate_fiber_reinforced_mesh,
    generate_2d_composite_with_circular_fiber,
    generate_2d_composite_with_multiple_fibers,
    suggest_composite_mesh_parameters,
    visualize_composite_geometry
)

# Import wrapper tools for better input parsing
from .tool_wrappers import (
    generate_2d_composite_with_circular_fiber_wrapper,
    generate_2d_composite_with_multiple_fibers_wrapper,
    visualize_composite_geometry_wrapper
)

# Import mesh configuration tools
from .mesh_config import (
    set_mesh_output_path,
    reset_mesh_output_to_default,
    get_mesh_output_config,
    create_mesh_output_directory
)

# Import image tools
from .image_tools import analyze_image_for_mesh_generation, validate_image_file

# List of all tools for easy import
GMSH_TOOLS = [
    execute_gmsh_code,  # Main tool for executing Gmsh code
    execute_gmsh_code_with_params,  # Convenience tool for common geometries
    generate_composite_layered_mesh,  # Composite material: layered/laminate
    generate_fiber_reinforced_mesh,  # Composite material: fiber-reinforced (3D)
    generate_2d_composite_with_circular_fiber_wrapper,  # Composite material: 2D with single circular fiber (wrapper with flexible input)
    generate_2d_composite_with_multiple_fibers_wrapper,  # Composite material: 2D with multiple circular fibers, custom locations/radii
    suggest_composite_mesh_parameters,  # Suggestions for composite meshes
    visualize_composite_geometry_wrapper,  # Visualize composite geometry before mesh generation (wrapper with flexible JSON input)
    # Mesh configuration tools - allow agent to customize output paths
    set_mesh_output_path,  # Set custom output directory
    reset_mesh_output_to_default,  # Reset to default meshes/ directory
    get_mesh_output_config,  # Get current configuration
    create_mesh_output_directory,  # Create and set new directory
    # Image analysis tools - for vision-language capabilities
    analyze_image_for_mesh_generation,  # Analyze images for mesh generation
    validate_image_file,  # Validate image files
    validate_gmsh_code,
    get_gmsh_api_reference,
    suggest_mesh_parameters,
]
