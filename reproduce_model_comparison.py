"""Re-run the report's held-out comparison without changing the shipped exports."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write results to this file as JSON")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    notebook = json.loads((root / "project_models.ipynb").read_text(encoding="utf-8"))

    def source(index):
        return "".join(notebook["cells"][index]["source"])

    scope = {}
    for index in (1, 3, 4, 6):
        exec(compile(source(index), f"<notebook cell {index}>", "exec"), scope)

    results = {}
    for kind, suffix, index in (("word", "w", 8), ("gesture", "g", 10)):
        # Reuse the notebook's feature extraction and split, stopping before it writes an export.
        prepare, _, _ = source(index).partition("kind, M = make_model(")
        exec(compile(prepare, f"<notebook cell {index} data preparation>", "exec"), scope)
        normalize = scope["n" + suffix]
        train_x, test_x = (normalize(scope[key]) for key in (f"X{suffix}", f"X{suffix}t"))
        train_y, test_y = (scope[key] for key in (f"y{suffix}", f"y{suffix}t"))
        with scope["np"].load(root / f"model_{kind}.npz") as deployed:
            sizes = [train_x.shape[1], *(deployed[key].shape[0] for key in deployed.files if key.startswith("Wq"))]
            bits = int(deployed["bits"])
        results[kind] = {}
        for method in ("float", "ptq", "qat"):
            fmt, model = scope["make_model"](
                train_x, train_y, test_x, test_y, sizes, method, bits, scope["TEAM"]
            )
            if fmt == "float":
                scores = scope["float_forward"](model, test_x)
            else:
                test_q = scope["quantise_input"](test_x, model[0]["in_scale"])
                scores = scope["int_forward"](model, test_q)
            results[kind][method] = dict(
                correct=int((scores.argmax(1) == test_y).sum()),
                total=len(test_y),
                bits=32 if fmt == "float" else bits,
            )

    serialized = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
