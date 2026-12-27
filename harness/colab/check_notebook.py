#!/usr/bin/env python3
"""Static consistency check for gnm_teacher_smoke.ipynb (no Colab, no models).

Born 2026-12-27: load cell registered MODEL_LOAD['detector_edge_xxs'] but the
summary loop looked up MODEL_LOAD['detector'] -> KeyError after ~0.35 CU of
model loading, before guards/probe. This check makes that class of bug fail
locally: every literal MODEL_LOAD lookup must be a registered load_model name,
all code cells must compile, and the summary loop runs against a mock
MODEL_LOAD. Run from anywhere: python3 harness/colab/check_notebook.py
"""
import ast
import json
import pathlib
import sys

NB = pathlib.Path(__file__).with_name("gnm_teacher_smoke.ipynb")


def main() -> int:
    nb = json.loads(NB.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(cells):
        compile(src, f"<cell {i}>", "exec")

    registered, lookups = set(), set()
    for src in cells:
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "load_model" and node.args
                    and isinstance(node.args[0], ast.Constant)):
                registered.add(node.args[0].value)
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id == "MODEL_LOAD"
                    and isinstance(node.slice, ast.Constant)):
                lookups.add(node.slice.value)
            # summary loop: for name, m in [("glr_vit_large", ...), ...]:
            #   ... MODEL_LOAD[name] ...
            if isinstance(node, ast.For) and isinstance(node.iter, ast.List):
                names = [e.elts[0].value for e in node.iter.elts
                         if isinstance(e, ast.Tuple) and e.elts
                         and isinstance(e.elts[0], ast.Constant)]
                body = ast.dump(node)
                if "MODEL_LOAD" in body and names:
                    lookups.update(names)

    missing = lookups - registered
    assert registered, "no load_model registrations found"
    assert not missing, f"MODEL_LOAD lookups not registered: {sorted(missing)} " \
                        f"(registered: {sorted(registered)})"

    # Mock-run the summary loop segment against a fake MODEL_LOAD.
    mock = {name: {"accelerator_used": "cpu", "attempts": []}
            for name in registered}

    class FakeModel:
        backend = object()
        batch_size = roi_size = 1
        available_signatures = []

    for src in cells:
        for node in ast.parse(src).body:
            if isinstance(node, ast.For) and "MODEL_LOAD" in ast.dump(node) \
                    and isinstance(node.iter, ast.List):
                ns = {"MODEL_LOAD": mock,
                      "landmark_model": FakeModel(),
                      "detector_model": FakeModel(),
                      "gmr_model": FakeModel()}
                exec(compile(ast.Module([node], []), "<summary-loop>", "exec"), ns)

    print(f"OK: {len(cells)} code cells compile; registered={sorted(registered)}; "
          f"lookups={sorted(lookups)}; mock summary loop ran")
    return 0


if __name__ == "__main__":
    sys.exit(main())
