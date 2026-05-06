# Custom FEniCS RVE Script

To use your own FEniCS/DOLFINx homogenization, add `rve_fenics.py` here.

The script will be called with:
```
python rve_fenics.py <mesh_path> <E_matrix> <nu_matrix> <E_inclusion> <nu_inclusion>
```

It must print a single JSON line to stdout:
```json
{"success": true, "E_eff": 80.5, "nu_eff": 0.29, "G_eff": 31.2}
```

If FEniCS is not available, the framework falls back to analytical (Mori-Tanaka) approximation.
