"""Mesh output path configuration for LangChain agent. Stub implementations."""

try:
    from langchain.tools import tool
except ImportError:
    from langchain_core.tools import tool


@tool
def set_mesh_output_path(path: str) -> str:
    """Set custom mesh output directory. Stub."""
    return f"Mesh output path set to: {path} (stub)"


@tool
def reset_mesh_output_to_default() -> str:
    """Reset mesh output to default. Stub."""
    return "Mesh output reset to default (stub)"


@tool
def get_mesh_output_config() -> str:
    """Get current mesh output configuration. Stub."""
    return "Current config: default (stub)"


@tool
def create_mesh_output_directory(path: str) -> str:
    """Create and set new mesh output directory. Stub."""
    return f"Created directory: {path} (stub)"
