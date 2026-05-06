"""
Wrapper tools that help parse agent inputs correctly
"""

import json
import re
from typing import Any, Dict
try:
    from langchain.tools import tool
except ImportError:
    from langchain_core.tools import tool
from .composite_tools import (
    generate_2d_composite_with_circular_fiber as _generate_2d_composite,
    generate_2d_composite_with_multiple_fibers as _generate_multiple_fibers,
    visualize_composite_geometry as _visualize_composite_geometry
)


def _parse_tool_input(input_str: str) -> Dict[str, Any]:
    """Parse tool input from string format to dict"""
    if not input_str:
        return {}
    if isinstance(input_str, dict):
        return input_str

    cleaned = input_str.strip()
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (cleaned.startswith("'") and cleaned.endswith("'")):
        cleaned = cleaned[1:-1]

    # Extract nested JSON if wrapped
    if cleaned.startswith('{"input_params"') or cleaned.startswith("{'input_params'"):
        try:
            outer = json.loads(cleaned)
            if "input_params" in outer:
                inner = outer["input_params"]
                if isinstance(inner, str):
                    return json.loads(inner)
                return inner
        except Exception:
            pass

    # Try direct JSON parse
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                return json.loads(result)
            except Exception:
                pass
    except json.JSONDecodeError:
        pass

    # Try unescape decoding
    try:
        decoded = cleaned.encode('latin-1').decode('unicode_escape')
        result = json.loads(decoded)
        if isinstance(result, dict):
            return result
    except Exception:
        pass

    # Try extracting complete JSON object
    if cleaned.startswith('{'):
        brace_count = 0
        start_idx = None
        for i, char in enumerate(cleaned):
            if char == '{':
                if brace_count == 0:
                    start_idx = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and start_idx is not None:
                    try:
                        return json.loads(cleaned[start_idx:i+1])
                    except Exception:
                        break

    return {}


@tool
def generate_2d_composite_with_circular_fiber_wrapper(input_params: str) -> str:
    """Wrapper for generating 2D composite meshes with circular fiber(s). Supports flexible JSON input."""
    try:
        if isinstance(input_params, dict):
            params = input_params
        else:
            params = _parse_tool_input(input_params)

        if not isinstance(params, dict):
            return f"ERROR: Failed to parse input parameters."

        # Handle nested input_params
        if 'input_params' in params:
            nested = params['input_params']
            if isinstance(nested, dict):
                params = nested
            elif isinstance(nested, str):
                params = _parse_tool_input(nested) or params

        # Check for wrong parameter names and provide clear error
        wrong_params = []
        if 'matrix_length_mm' in params:
            wrong_params.append("matrix_length_mm (should be matrix_length)")
        if 'matrix_width_mm' in params:
            wrong_params.append("matrix_width_mm (should be matrix_width)")
        if 'num_fibers' in params:
            wrong_params.append("num_fibers (should provide explicit fibers array)")
        if 'fiber_radius_range_mm' in params:
            wrong_params.append("fiber_radius_range_mm (should provide explicit fibers array)")
        if wrong_params:
            return (
                f"ERROR: Invalid parameters: {', '.join(wrong_params)}.\n"
                "CORRECT FORMAT:\n"
                '{"input_params": "{\\"matrix_length\\": 1.0, \\"matrix_width\\": 1.0, '
                '\\"fibers\\": [{\\"center_x\\": 0.3, \\"center_y\\": 0.3, \\"radius\\": 0.1}, ...], \\"mesh_size\\": 0.02}"}\n'
                "Use 'matrix_length', 'matrix_width' (not _mm). Use 'fibers' array with 'center_x', 'center_y', 'radius' (not 'x', 'y')."
            )

        # Support reading from saved composite info file
        composite_info_file = params.get('composite_info_file')

        invoke_params = {}
        if composite_info_file:
            invoke_params['composite_info_file'] = composite_info_file

        matrix_length = params.get('matrix_length')
        matrix_width = params.get('matrix_width')
        if matrix_length is not None:
            invoke_params['matrix_length'] = float(matrix_length)
        if matrix_width is not None:
            invoke_params['matrix_width'] = float(matrix_width)

        # Check if required parameters are missing
        if not composite_info_file and (matrix_length is None or matrix_width is None):
            return (
                "ERROR: matrix_length and matrix_width required (or provide composite_info_file).\n"
                "WRONG: matrix_length_mm, matrix_width_mm, num_fibers\n"
                "CORRECT: matrix_length=1.0, matrix_width=1.0, fibers=[{\"center_x\": 0.3, \"center_y\": 0.3, \"radius\": 0.1}, ...]\n"
                'Format: {"input_params": "{\\"matrix_length\\": 1.0, \\"matrix_width\\": 1.0, \\"fibers\\": [...], \\"mesh_size\\": 0.02}"}'
            )

        invoke_params['mesh_size'] = float(params.get('mesh_size', 0.02))
        if 'output_filename' in params:
            invoke_params['output_filename'] = params['output_filename']

        # Check for fibers parameter
        if 'fibers' in params:
            fibers = params['fibers']
            # Check for wrong fiber format (x/y instead of center_x/center_y)
            if isinstance(fibers, list) and len(fibers) > 0:
                first_fiber = fibers[0]
                if isinstance(first_fiber, dict):
                    if 'x' in first_fiber or 'y' in first_fiber:
                        return (
                            "ERROR: Wrong fiber format! Use 'center_x' and 'center_y' (not 'x' and 'y').\n"
                            "WRONG: {\"x\": 0.5, \"y\": 0.5, \"radius\": 0.07}\n"
                            "CORRECT: {\"center_x\": 0.5, \"center_y\": 0.5, \"radius\": 0.07}"
                        )
            invoke_params['fibers'] = json.dumps(fibers) if isinstance(fibers, (list, dict)) else str(fibers)
        elif all(k in params for k in ['fiber_center_x', 'fiber_center_y', 'fiber_radius']):
            invoke_params['fiber_center_x'] = float(params['fiber_center_x'])
            invoke_params['fiber_center_y'] = float(params['fiber_center_y'])
            invoke_params['fiber_radius'] = float(params['fiber_radius'])
        elif not composite_info_file:
            return (
                "ERROR: matrix_length and matrix_width required (or provide composite_info_file).\n"
                "CORRECT FORMAT:\n"
                '{"input_params": "{\\"matrix_length\\": 1.0, \\"matrix_width\\": 1.0, '
                '\\"fibers\\": [{\\"center_x\\": 0.3, \\"center_y\\": 0.3, \\"radius\\": 0.1}, ...], \\"mesh_size\\": 0.02}"}'
            )

        return _generate_2d_composite.invoke(invoke_params)
    except Exception as e:
        return f"ERROR: {str(e)}"


@tool
def generate_2d_composite_with_multiple_fibers_wrapper(input_params: str) -> str:
    """DEPRECATED: Use generate_2d_composite_with_circular_fiber_wrapper instead."""
    return generate_2d_composite_with_circular_fiber_wrapper.invoke({'input_params': input_params})


@tool
def visualize_composite_geometry_wrapper(input_params: str) -> str:
    """Wrapper for visualizing composite geometry. Supports flexible JSON input."""
    try:
        if isinstance(input_params, dict):
            params = input_params
        else:
            params = _parse_tool_input(input_params)

        if not isinstance(params, dict):
            return f"ERROR: Failed to parse input parameters."

        # Handle nested input_params
        if 'input_params' in params:
            nested = params['input_params']
            if isinstance(nested, dict):
                params = nested
            elif isinstance(nested, str):
                params = _parse_tool_input(nested) or params

        matrix_length = params.get('matrix_length')
        matrix_width = params.get('matrix_width')

        if matrix_length is None or matrix_width is None:
            return f"ERROR: 'matrix_length' and 'matrix_width' are required."

        kwargs = {
            'matrix_length': float(matrix_length),
            'matrix_width': float(matrix_width)
        }

        if 'output_filename' in params:
            kwargs['output_filename'] = params['output_filename']

        if 'task_description' in params:
            kwargs['task_description'] = params['task_description']

        if 'mesh_size' in params:
            kwargs['mesh_size'] = float(params['mesh_size'])

        # Check for fibers or individual parameters
        if 'fibers' in params:
            fibers = params['fibers']

            # Handle incorrect format: check if fibers have "name" and "center" instead of correct format
            if isinstance(fibers, list):
                corrected_fibers = []
                for i, fiber in enumerate(fibers):
                    if isinstance(fiber, dict):
                        # Check for incorrect format: "name" and "center" keys - try to auto-correct
                        if 'center' in fiber and isinstance(fiber.get('center'), list) and len(fiber['center']) == 2:
                            # Auto-convert from incorrect format to correct format
                            if 'radius' in fiber:
                                corrected_fiber = {
                                    "center_x": float(fiber['center'][0]),
                                    "center_y": float(fiber['center'][1]),
                                    "radius": float(fiber['radius'])
                                }
                                corrected_fibers.append(corrected_fiber)
                                continue
                            else:
                                return (
                                    f"ERROR: Fiber {i} missing 'radius' field.\n"
                                    "WRONG: {\"name\": \"F0\", \"center\": [0.55, 0.5]}\n"
                                    "CORRECT: {\"center_x\": 0.55, \"center_y\": 0.5, \"radius\": 0.05}\n"
                                    "Remove 'name' field and use 'center_x' and 'center_y' instead of 'center' array."
                                )
                        # Check if it has the correct format
                        if all(k in fiber for k in ['center_x', 'center_y', 'radius']):
                            corrected_fibers.append(fiber)
                        elif 'name' in fiber or ('center' in fiber and not isinstance(fiber.get('center'), dict)):
                            return (
                                f"ERROR: Fiber {i} has incorrect format.\n"
                                "WRONG: {\"name\": \"F0\", \"center\": [0.55, 0.5], \"radius\": 0.05}\n"
                                "CORRECT: {\"center_x\": 0.55, \"center_y\": 0.5, \"radius\": 0.05}\n"
                                "Remove 'name' field. Use 'center_x' and 'center_y' (not 'center' array)."
                            )
                        else:
                            corrected_fibers.append(fiber)
                    else:
                        corrected_fibers.append(fiber)

                kwargs['fibers'] = json.dumps(corrected_fibers)
            else:
                kwargs['fibers'] = json.dumps(fibers) if isinstance(fibers, dict) else str(fibers)
        elif all(k in params for k in ['fiber_center_x', 'fiber_center_y', 'fiber_radius']):
            kwargs['fiber_center_x'] = float(params['fiber_center_x'])
            kwargs['fiber_center_y'] = float(params['fiber_center_y'])
            kwargs['fiber_radius'] = float(params['fiber_radius'])
        else:
            return (
                "ERROR: Must provide either 'fibers' array or individual fiber parameters.\n"
                "CORRECT format for fibers array:\n"
                '{"fibers": [{"center_x": 0.2, "center_y": 0.3, "radius": 0.08}, ...]}\n'
                "Do NOT use: {\"name\": \"F0\", \"center\": [x, y], ...}"
            )

        return _visualize_composite_geometry.invoke(kwargs)
    except Exception as e:
        error_msg = str(e)
        if 'center' in error_msg.lower() or 'name' in error_msg.lower():
            return (
                f"ERROR: {error_msg}\n"
                "REMINDER: Use format: {\"center_x\": <float>, \"center_y\": <float>, \"radius\": <float>}\n"
                "Do NOT use: {\"name\": \"...\", \"center\": [x, y], ...}"
            )
        return f"ERROR: {error_msg}"
