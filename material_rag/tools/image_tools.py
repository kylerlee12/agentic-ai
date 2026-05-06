"""Image analysis tools for mesh generation. Stub implementations."""

try:
    from langchain.tools import tool
except ImportError:
    from langchain_core.tools import tool


@tool
def analyze_image_for_mesh_generation(image_path: str, **kwargs) -> str:
    """Analyze image for mesh generation. Stub."""
    return f"Image analysis not implemented for: {image_path}"


@tool
def validate_image_file(image_path: str) -> str:
    """Validate image file. Stub."""
    return f"Validation stub for: {image_path}"
