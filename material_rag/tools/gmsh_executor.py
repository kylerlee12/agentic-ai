"""Gmsh code execution tools for LangChain agent. Stub implementations."""

try:
    from langchain.tools import tool
except ImportError:
    from langchain_core.tools import tool


@tool
def execute_gmsh_code(code: str) -> str:
    """Execute Gmsh Python code. Stub."""
    return '{"success": false, "error": "execute_gmsh_code not implemented."}'


@tool
def execute_gmsh_code_with_params(code: str, **kwargs) -> str:
    """Execute Gmsh code with parameters. Stub."""
    return '{"success": false, "error": "execute_gmsh_code_with_params not implemented."}'
