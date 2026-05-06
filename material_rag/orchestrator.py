"""
Orchestrator: coordinates Student Agent and Judge Agent.
Uses direct RVE tools plus an LLM-based Student/Judge feedback loop
to explore designs and log how the Student responds to Judge feedback.
"""
import json
import random
import re
import shutil
from pathlib import Path
from datetime import datetime
from math import inf

from langchain_community.llms import Ollama

from .judge_agent import judge_result
from .tools.gmsh_mesh import generate_rve_mesh
from .tools.fenics_rve import run_rve_analysis

# Folder for all successful results (at project root)
SUCCESSFUL_RESULTS_DIR = Path(__file__).parent.parent / "successful_results"
SUCCESSFUL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Workspace for temporary meshes
WORK_DIR = Path(__file__).parent / "workspace"
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Lazily-initialized LLMs for Student (design explainer) and Judge (feedback)
_STUDENT_LLM: Ollama | None = None
_JUDGE_FEEDBACK_LLM: Ollama | None = None


def run_material_design(
    desired_properties: dict,
    max_iterations: int = 60,
) -> dict:
    """
    Run a direct material design loop using the RVE tools only
    (no LangChain ReAct agent).

    desired_properties: e.g. {"E_eff": 80, "nu_eff": 0.3} (E in GPa)
    """
    target_E = desired_properties.get("E_eff")
    target_nu = desired_properties.get("nu_eff")
    target_K = desired_properties.get("K_target")
    if target_K is None:
        target_K = desired_properties.get("K_eff")
    target_K = float(target_K) if target_K is not None else None
    reference_strain = float(desired_properties.get("reference_strain", 1.0e-3))

    # Wider randomized search space to improve coverage.
    search_space = desired_properties.get("search_space", {})
    radius_min = float(search_space.get("radius_min", 0.03))
    radius_max = float(search_space.get("radius_max", 0.45))
    E_inc_min = float(search_space.get("E_inclusion_min", 80.0))
    E_inc_max = float(search_space.get("E_inclusion_max", 320.0))
    nu_inc_min = float(search_space.get("nu_inclusion_min", 0.05))
    nu_inc_max = float(search_space.get("nu_inclusion_max", 0.45))
    mesh_sizes = search_space.get("mesh_sizes", [0.05, 0.03, 0.02])
    seed = int(search_space.get("seed", 42))
    rng = random.Random(seed)

    # Objective weights (nu mismatch is typically dominant in these runs)
    objective_weights = desired_properties.get("objective_weights", {})
    w_E = float(objective_weights.get("E", 1.0))
    w_nu = float(objective_weights.get("nu", 4.0))

    best_design = None
    best_error = inf
    iteration_history: list[dict] = []
    k_target_achieved = False
    k_target_iteration = None

    print(f"Target properties: {desired_properties}")

    iteration = 0
    max_total_iters = max_iterations if max_iterations is not None else 60
    coarse_iters = max(1, int(round(max_total_iters * 0.67)))
    refine_iters = max_total_iters - coarse_iters

    early_stop_cfg = desired_properties.get("early_stop", {})
    early_stop_rel_E = float(early_stop_cfg.get("rel_E", 0.05))
    early_stop_abs_nu = float(early_stop_cfg.get("abs_nu", 0.03))
    early_stop_min_iters = int(early_stop_cfg.get("min_iterations", min(12, max_total_iters)))

    def _run_candidate(
        radius: float,
        E_inc: float,
        nu_inc: float,
        mesh_size: float,
        phase_name: str,
        phase_step: int,
        phase_total: int,
    ) -> bool:
        nonlocal iteration, best_error, best_design, k_target_achieved, k_target_iteration
        iteration += 1

        print(f"\n{'='*60}")
        print(f"ITERATION {iteration} / {max_total_iters}")
        print("="*60)
        print(
            f"Phase: {phase_name} ({phase_step}/{phase_total}) | "
            f"Trying inclusion_radius={radius:.4f}, "
            f"E_inclusion={E_inc:.2f} GPa, nu_inclusion={nu_inc:.4f} "
            f"(cell_size=1.0, mesh_size={mesh_size})"
        )

        mesh_out = generate_rve_mesh(
            output_dir=str(WORK_DIR),
            cell_size=1.0,
            inclusion_radius=radius,
            mesh_size=mesh_size,
            run_id=f"design_{iteration}",
        )
        print("Mesh result:", mesh_out)

        if not mesh_out.get("success"):
            print("Mesh generation failed; skipping this candidate.")
            return False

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
            print("RVE analysis failed; skipping this candidate.")
            return False

        # Compute bulk-modulus-based stress/strain proxy.
        k_eff = _extract_bulk_modulus(rve_out)
        stress = None
        if k_eff is not None:
            stress = k_eff * reference_strain
        k_target_met = target_K is None or (k_eff is not None and k_eff >= target_K)
        print(
            "Compression metrics: "
            f"strain={reference_strain:.6g}, "
            f"stress={(f'{stress:.6g}' if stress is not None else 'N/A')}, "
            f"K={(f'{k_eff:.6g}' if k_eff is not None else 'N/A')}, "
            f"K_target={(f'{target_K:.6g}' if target_K is not None else 'not set')}, "
            f"target_met={k_target_met}"
        )

        # Weighted objective vs. targets
        err = 0.0
        if target_E is not None and rve_out.get("E_eff") is not None:
            rel_E = (rve_out["E_eff"] - target_E) / max(abs(target_E), 1e-6)
            err += w_E * rel_E * rel_E
        if target_nu is not None and rve_out.get("nu_eff") is not None:
            rel_nu = (rve_out["nu_eff"] - target_nu) / 0.05
            err += w_nu * rel_nu * rel_nu
        if target_K is not None:
            if k_eff is None:
                err += 1e6
            else:
                rel_K = max(0.0, (target_K - k_eff) / max(abs(target_K), 1e-6))
                err += 25.0 * rel_K * rel_K

        print(f"Error metric for this design: {err:.4f}")

        # Run an LLM-based Student/Judge feedback loop.
        feedback_out = _run_student_judge_feedback(
            desired_properties=desired_properties,
            design_params={
                "inclusion_radius": radius,
                "E_inclusion": E_inc,
                "nu_inclusion": nu_inc,
                "mesh_size": mesh_size,
            },
            rve_out=rve_out,
            iteration=iteration,
        )

        iteration_record = {
            "iteration": iteration,
            "design_params": {
                "inclusion_radius": radius,
                "E_inclusion": E_inc,
                "nu_inclusion": nu_inc,
                "mesh_size": mesh_size,
            },
            "effective_properties": {
                "E_eff": rve_out.get("E_eff"),
                "nu_eff": rve_out.get("nu_eff"),
                "G_eff": rve_out.get("G_eff"),
                "K_eff_2d": rve_out.get("K_eff_2d"),
                "method": rve_out.get("method"),
            },
            "compression_metrics": {
                "strain": reference_strain,
                "stress": stress,
                "K": k_eff,
                "K_target": target_K,
                "target_met": k_target_met,
            },
            "error": err,
            "student_initial": feedback_out.get("student_initial"),
            "judge_feedback": feedback_out.get("judge_feedback"),
            "student_revised": feedback_out.get("student_revised"),
        }
        iteration_history.append(iteration_record)

        print("\n---------------- ITERATION SUMMARY ----------------")
        print(json.dumps(iteration_record, indent=2))

        if err < best_error:
            best_error = err
            best_design = {
                "mesh": mesh_out,
                "rve": rve_out,
                "inclusion_radius": radius,
                "E_inclusion": E_inc,
                "nu_inclusion": nu_inc,
            }
            print(">>> New best design so far <<<")

        if target_K is not None and k_target_met:
            k_target_achieved = True
            k_target_iteration = iteration
            print(
                f"\nK TARGET ACHIEVED: K={(f'{k_eff:.6g}' if k_eff is not None else 'N/A')} "
                f">= target {target_K:.6g} at iteration {iteration}"
            )
            return True

        if iteration >= early_stop_min_iters and target_E is not None and target_nu is not None:
            E_eff = rve_out.get("E_eff")
            nu_eff = rve_out.get("nu_eff")
            if E_eff is not None and nu_eff is not None:
                rel_E_now = abs((E_eff - target_E) / max(abs(target_E), 1e-6))
                abs_nu_now = abs(nu_eff - target_nu)
                if rel_E_now <= early_stop_rel_E and abs_nu_now <= early_stop_abs_nu:
                    print(
                        f"\nEARLY STOP TRIGGERED: rel_E={rel_E_now:.4f} <= {early_stop_rel_E}, "
                        f"|nu_err|={abs_nu_now:.4f} <= {early_stop_abs_nu}"
                    )
                    return True
        return False

    # Phase 1: broad exploration
    for step in range(1, coarse_iters + 1):
        radius = rng.uniform(radius_min, radius_max)
        E_inc = rng.uniform(E_inc_min, E_inc_max)
        nu_inc = rng.uniform(nu_inc_min, nu_inc_max)
        mesh_size = float(rng.choice(mesh_sizes)) if mesh_sizes else 0.05
        should_stop = _run_candidate(
            radius=radius,
            E_inc=E_inc,
            nu_inc=nu_inc,
            mesh_size=mesh_size,
            phase_name="coarse",
            phase_step=step,
            phase_total=coarse_iters,
        )
        if should_stop:
            break

    # Phase 2: focused refinement around current best (if available)
    if iteration < max_total_iters and refine_iters > 0 and best_design is not None:
        b_r = float(best_design.get("inclusion_radius", (radius_min + radius_max) * 0.5))
        b_E = float(best_design.get("E_inclusion", (E_inc_min + E_inc_max) * 0.5))
        b_nu = float(best_design.get("nu_inclusion", (nu_inc_min + nu_inc_max) * 0.5))

        r_span = max(0.01, 0.2 * (radius_max - radius_min))
        E_span = max(5.0, 0.2 * (E_inc_max - E_inc_min))
        nu_span = max(0.01, 0.2 * (nu_inc_max - nu_inc_min))

        ref_radius_min = max(radius_min, b_r - r_span)
        ref_radius_max = min(radius_max, b_r + r_span)
        ref_E_min = max(E_inc_min, b_E - E_span)
        ref_E_max = min(E_inc_max, b_E + E_span)
        ref_nu_min = max(nu_inc_min, b_nu - nu_span)
        ref_nu_max = min(nu_inc_max, b_nu + nu_span)

        refined_mesh_sizes = sorted(set([min(mesh_sizes)] if mesh_sizes else [0.03]))

        for step in range(1, refine_iters + 1):
            if iteration >= max_total_iters:
                break
            radius = rng.uniform(ref_radius_min, ref_radius_max)
            E_inc = rng.uniform(ref_E_min, ref_E_max)
            nu_inc = rng.uniform(ref_nu_min, ref_nu_max)
            mesh_size = float(rng.choice(refined_mesh_sizes))
            should_stop = _run_candidate(
                radius=radius,
                E_inc=E_inc,
                nu_inc=nu_inc,
                mesh_size=mesh_size,
                phase_name="refine",
                phase_step=step,
                phase_total=refine_iters,
            )
            if should_stop:
                break

    if not best_design:
        return {
            "success": False,
            "iterations": 0,
            "message": "All design candidates failed (mesh or RVE).",
        }

    final_iteration = iteration_history[-1] if iteration_history else None
    if final_iteration is not None:
        print("\n" + "=" * 60)
        print("FINAL ITERATION (LAST RUN CANDIDATE)")
        print("=" * 60)
        print(json.dumps(final_iteration, indent=2))

    computed = {
        "E_eff": best_design["rve"].get("E_eff"),
        "nu_eff": best_design["rve"].get("nu_eff"),
        "G_eff": best_design["rve"].get("G_eff"),
        "K_eff_2d": best_design["rve"].get("K_eff_2d"),
        "inclusion_radius": best_design["inclusion_radius"],
        "E_inclusion": best_design.get("E_inclusion"),
        "nu_inclusion": best_design.get("nu_inclusion"),
        "volume_fraction": best_design["mesh"].get("volume_fraction"),
        "method": best_design["rve"].get("method"),
    }
    computed_k = _extract_bulk_modulus(best_design["rve"])
    computed["K_eff"] = computed_k
    computed["reference_strain"] = reference_strain
    computed["reference_stress"] = (computed_k * reference_strain) if computed_k is not None else None
    computed["K_target"] = target_K
    computed["K_target_achieved"] = (computed_k is not None and target_K is not None and computed_k >= target_K) if target_K is not None else None

    # Compact summary of just the effective elastic constants
    props_summary = {
        key: computed[key]
        for key in ["E_eff", "nu_eff", "G_eff"]
        if computed.get(key) is not None
    }

    reasoning = (
        f"Direct search over inclusion_radius using generate_rve_mesh + run_rve_analysis. "
        f"Best radius={best_design['inclusion_radius']}, "
        f"volume_fraction={best_design['mesh'].get('volume_fraction')}, "
        f"computed properties={props_summary}."
    )

    # Always save artifacts (mesh + JSON) for the best design so it can be inspected/visualized.
    artifacts_dir = save_design_artifacts(
        desired_properties=desired_properties,
        computed_properties=computed,
        best_design=best_design,
    )

    if target_K is not None:
        if k_target_achieved:
            verdict = {
                "approved": True,
                "reason": f"K target achieved at iteration {k_target_iteration}.",
                "feedback": "",
            }
        else:
            verdict = {
                "approved": False,
                "reason": f"K target not reached within {iteration} iterations.",
                "feedback": "Widen search bounds or increase max_iterations.",
            }
    else:
        verdict = judge_result(
            desired_properties=desired_properties,
            computed_properties=computed,
            student_reasoning=reasoning,
        )

    print(f"\nJudge: approved={verdict['approved']}")
    print(f"Reason: {verdict['reason']}")
    if verdict.get("feedback"):
        print(f"Feedback: {verdict['feedback']}")

    if verdict["approved"]:
        save_result(
            desired_properties=desired_properties,
            computed_properties=computed,
            student_output=reasoning,
            best_design=best_design,
        )
        return {
            "success": True,
            "iterations": iteration,
            "computed_properties": computed,
            "final_iteration": final_iteration,
            "iteration_history": iteration_history,
            "k_target_iteration": k_target_iteration,
            "saved_to": str(SUCCESSFUL_RESULTS_DIR),
            "artifacts_dir": str(artifacts_dir),
        }

    return {
        "success": False,
        "iterations": iteration,
        "computed_properties": computed,
        "final_iteration": final_iteration,
        "iteration_history": iteration_history,
        "k_target_iteration": k_target_iteration,
        "message": "Design did not meet judge criteria.",
        "verdict": verdict,
        "artifacts_dir": str(artifacts_dir),
    }


def _get_student_llm() -> Ollama:
    """Lazily create/reuse a smaller Student LLM for design commentary."""
    global _STUDENT_LLM
    if _STUDENT_LLM is None:
        _STUDENT_LLM = Ollama(model="qwen2.5:0.5b", temperature=0, timeout=300)
    return _STUDENT_LLM


def _get_judge_feedback_llm() -> Ollama:
    """Lazily create/reuse a Judge LLM for feedback on Student reasoning."""
    global _JUDGE_FEEDBACK_LLM
    if _JUDGE_FEEDBACK_LLM is None:
        _JUDGE_FEEDBACK_LLM = Ollama(model="qwen3:4b", temperature=0, timeout=300)
    return _JUDGE_FEEDBACK_LLM


def _run_student_judge_feedback(
    desired_properties: dict,
    design_params: dict,
    rve_out: dict,
    iteration: int,
) -> dict:
    """
    For a single design candidate, run:
      1) Student analysis/suggestion
      2) Judge critique
      3) Student revision based on Judge feedback

    All three are printed so you can inspect how feedback is used.
    """
    student_llm = _get_student_llm()
    judge_llm = _get_judge_feedback_llm()

    # Short summaries for prompting
    target_str = json.dumps(desired_properties, indent=2)
    eff_props = {
        "E_eff": rve_out.get("E_eff"),
        "nu_eff": rve_out.get("nu_eff"),
        "G_eff": rve_out.get("G_eff"),
        "K_eff_2d": rve_out.get("K_eff_2d"),
    }
    eff_str = json.dumps(eff_props, indent=2)

    # 1) Student initial analysis (strict JSON)
    student_prompt = f"""You are the Student material-design agent.

We are on ITERATION {iteration} of a search for an RVE design that matches:
DESIRED EFFECTIVE PROPERTIES (targets, units in GPa / dimensionless):
{target_str}

CURRENT DESIGN PARAMETERS:
- inclusion_radius: {design_params['inclusion_radius']}
- E_inclusion: {design_params['E_inclusion']} GPa
- nu_inclusion: {design_params['nu_inclusion']}
- mesh_size: {design_params['mesh_size']}

CURRENT COMPUTED EFFECTIVE PROPERTIES:
{eff_str}

Return STRICT JSON only, no markdown:
{{
  "assessment": "<one short sentence>",
  "dominant_mismatch_driver": "inclusion_radius|E_inclusion|nu_inclusion|mixed",
  "next_change": {{
    "parameter": "inclusion_radius|E_inclusion|nu_inclusion",
    "direction": "increase|decrease",
    "delta": <number>,
    "justification": "<short reason tied to target mismatch>"
  }}
}}"""

    student_answer_raw = student_llm.invoke(student_prompt).strip()
    student_answer = _extract_json_object(student_answer_raw) or {
        "assessment": student_answer_raw,
        "dominant_mismatch_driver": "mixed",
        "next_change": {"parameter": "inclusion_radius", "direction": "decrease", "delta": 0.02, "justification": "Fallback parsing."},
    }

    print("\n---------------- STUDENT (LLM) ANALYSIS ----------------")
    print(json.dumps(student_answer, indent=2))

    # 2) Judge critique of the Student's reasoning (strict JSON)
    judge_prompt = f"""You are the Judge evaluating the Student's material-design reasoning.

DESIRED EFFECTIVE PROPERTIES:
{target_str}

CURRENT COMPUTED PROPERTIES:
{eff_str}

Student's structured reasoning:
{student_answer}

Return STRICT JSON only:
{{
  "correct_points": ["<point1>", "<point2>"],
  "issues": ["<issue1>", "<issue2>"],
  "actionable_feedback": "<single concise recommendation>",
  "required_direction": "increase|decrease|hold",
  "required_parameter": "inclusion_radius|E_inclusion|nu_inclusion"
}}"""

    judge_feedback_raw = judge_llm.invoke(judge_prompt).strip()
    judge_feedback = _extract_json_object(judge_feedback_raw) or {
        "correct_points": [],
        "issues": [judge_feedback_raw],
        "actionable_feedback": "Fallback parsing.",
        "required_direction": "decrease",
        "required_parameter": "inclusion_radius",
    }

    print("\n---------------- JUDGE (LLM) FEEDBACK ------------------")
    print(json.dumps(judge_feedback, indent=2))

    # 3) Student revision based on Judge feedback (strict JSON)
    refinement_prompt = f"""You are the Student revising your previous material-design analysis.

Targets:
{target_str}

Your previous structured analysis:
{student_answer}

Judge structured feedback:
{judge_feedback}

Return STRICT JSON only:
{{
  "updated_assessment": "<one short sentence>",
  "adopted_feedback": true,
  "next_change": {{
    "parameter": "inclusion_radius|E_inclusion|nu_inclusion",
    "direction": "increase|decrease|hold",
    "delta": <number>,
    "justification": "<must reference judge feedback>"
  }}
}}"""

    student_revised_raw = student_llm.invoke(refinement_prompt).strip()
    student_revised = _extract_json_object(student_revised_raw) or {
        "updated_assessment": student_revised_raw,
        "adopted_feedback": False,
        "next_change": {"parameter": "inclusion_radius", "direction": "decrease", "delta": 0.02, "justification": "Fallback parsing."},
    }

    print("\n------------- STUDENT (LLM) REVISED ANALYSIS -----------")
    print(json.dumps(student_revised, indent=2))
    return {
        "student_initial": student_answer,
        "judge_feedback": judge_feedback,
        "student_revised": student_revised,
    }


def _extract_json_object(text: str) -> dict | None:
    """Extract first JSON object from model output."""
    if not text:
        return None
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _extract_bulk_modulus(rve_out: dict) -> float | None:
    """
    Get bulk modulus K from available outputs.
    Prefers direct K_eff_2d/K_eff; falls back to E,nu relation if possible.
    """
    if not isinstance(rve_out, dict):
        return None
    for key in ("K_eff_2d", "K_eff"):
        val = rve_out.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass

    E_eff = rve_out.get("E_eff")
    nu_eff = rve_out.get("nu_eff")
    if E_eff is None or nu_eff is None:
        return None
    try:
        E_val = float(E_eff)
        nu_val = float(nu_eff)
    except (TypeError, ValueError):
        return None
    denom = 3.0 * (1.0 - 2.0 * nu_val)
    if abs(denom) < 1e-9:
        return None
    return E_val / denom


def _extract_properties(text: str) -> dict:
    """Extract E_eff, nu_eff etc. from agent output."""
    import re
    out = {}
    # Try JSON block first
    json_match = re.search(r"\{[^{}]*E_eff[^{}]*\}", text)
    if json_match:
        try:
            data = json.loads(json_match.group())
            for k in ["E_eff", "nu_eff", "G_eff"]:
                if k in data:
                    out[k] = float(data[k])
            if out:
                return out
        except json.JSONDecodeError:
            pass
    for key in ["E_eff", "nu_eff", "G_eff"]:
        m = re.search(rf"{key}\s*[=:]\s*([\d.]+)", text, re.I)
        if m:
            out[key] = float(m.group(1))
    return out if out else None


def save_result(
    desired_properties: dict,
    computed_properties: dict,
    student_output: str,
    best_design: dict | None = None,
):
    """
    Save successful result to successful_results folder.
    Also copies the best-design mesh into the same folder for easy viewing in Gmsh.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"result_{ts}.json"
    path = SUCCESSFUL_RESULTS_DIR / fname

    mesh_copy_path = None
    mesh_image_path = None
    if best_design is not None:
        mesh_path = Path(best_design["mesh"]["mesh_path"])
        if mesh_path.exists():
            mesh_copy_path = SUCCESSFUL_RESULTS_DIR / f"mesh_{ts}{mesh_path.suffix}"
            try:
                shutil.copy2(mesh_path, mesh_copy_path)
                # Also try to generate a PNG image of this mesh in the same folder
                mesh_image_path = _generate_mesh_image(mesh_copy_path, SUCCESSFUL_RESULTS_DIR)
            except Exception:
                mesh_copy_path = None
                mesh_image_path = None

    data = {
        "timestamp": datetime.now().isoformat(),
        "desired_properties": desired_properties,
        "computed_properties": computed_properties,
        "student_output": student_output,
        "mesh_path": str(mesh_copy_path) if mesh_copy_path else None,
        "mesh_image_path": str(mesh_image_path) if mesh_image_path else None,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n✅ Result saved to {path}")
    if mesh_copy_path:
        print(f"📄 Gmsh mesh copied to {mesh_copy_path}")


def save_design_artifacts(
    desired_properties: dict,
    computed_properties: dict,
    best_design: dict,
) -> Path:
    """
    Save best-design artifacts (mesh + JSON summary) for a given run.
    Returns the directory path containing the artifacts.
    """
    base_dir = Path(__file__).parent.parent / "design_artifacts"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Copy the best mesh file
    mesh_path = Path(best_design["mesh"]["mesh_path"])
    copied_mesh_path = None
    if mesh_path.exists():
        copied_mesh_path = run_dir / mesh_path.name
        shutil.copy2(mesh_path, copied_mesh_path)

    # Optionally generate a simple 2D mesh image (if meshio + matplotlib are available)
    mesh_image_path = None
    if copied_mesh_path is not None:
        try:
            mesh_image_path = _generate_mesh_image(copied_mesh_path, run_dir)
        except Exception:
            mesh_image_path = None

    # Save JSON summary with search parameters and properties
    summary = {
        "desired_properties": desired_properties,
        "computed_properties": computed_properties,
        "search_parameters": {
            "inclusion_radius": best_design.get("inclusion_radius"),
            "E_inclusion": best_design.get("E_inclusion"),
            "nu_inclusion": best_design.get("nu_inclusion"),
            "cell_size": best_design["mesh"].get("cell_size"),
            "mesh_size": best_design["mesh"].get("mesh_size"),
        },
        "mesh_path": str(copied_mesh_path) if copied_mesh_path is not None else None,
        "mesh_image_path": str(mesh_image_path) if mesh_image_path is not None else None,
    }
    summary_path = run_dir / "best_design_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n📁 Best-design artifacts saved to {run_dir}")
    return run_dir


def _generate_mesh_image(mesh_path: Path, output_dir: Path) -> Path | None:
    """
    Generate a PNG image of a 2D Gmsh mesh (.msh) using meshio + matplotlib.
    Returns the image path, or None if libraries are unavailable or plotting fails.
    """
    try:
        import meshio
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None

    try:
        mesh = meshio.read(str(mesh_path))
    except Exception:
        return None

    # Extract 2D points and triangles if present
    points = mesh.points
    if points.shape[1] >= 2:
        x = points[:, 0]
        y = points[:, 1]
    else:
        return None

    triangles = None
    for cell_block in mesh.cells:
        if cell_block.type in ("triangle", "tri"):
            triangles = cell_block.data
            break
    if triangles is None:
        return None

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.triplot(x, y, triangles, linewidth=0.3, color="black")
    ax.set_aspect("equal")
    ax.set_title(f"Mesh: {mesh_path.name}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(False)

    img_path = output_dir / f"{mesh_path.stem}.png"
    plt.tight_layout()
    plt.savefig(img_path, dpi=200)
    plt.close(fig)

    return img_path
