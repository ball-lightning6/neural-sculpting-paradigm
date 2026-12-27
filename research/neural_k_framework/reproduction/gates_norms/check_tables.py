"""只读核对数值来源。用公开表的列名和主键定位，不把公开数值作为实验输入。"""
import argparse
import csv
import math
from pathlib import Path
from steps import A, G, C, M, N, R

ASSETS = Path(__file__).resolve().parents[2] / "assets"
FEATURES = {"complements", "ring", "ring_subsets", "reconnections", "unit_swap"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tables(work):
    def rows(folder, name):
        return read(work / folder / (name + ".csv"))

    for name, src, key in [
        ("complements", "binary_selection", "t"), ("ring", "cycle_summary", "t"),
        ("ring_subsets", "cycle_subsets", "mask"), ("reconnections", "swaps", "mode t"),
        ("unit_swap", "unit_pairs", "mode t"), ("coordination", "cost_turns", "ties"),
        ("coverage", "blocking_game", "n"), ("mixing", "support_use", "t p"),
        ("edge_powers", "edge_checked", "tag mode delta"),
    ]:
        data = rows(A, src)
        if name in ("complements", "ring"):
            data = [r for r in data if float(r["q"]) == .8 and float(r["g"]) == 2 and float(r["t"]) < 7]
        yield name, key, data
    data = [dict(r, share=r["over2"]) for r in rows(A, "coord_profile") if r["ties"] == "0"]
    data += [dict(r, share=r["use"]) for r in rows(A, "charge_curves")
             if r["ties"] != "0" and float(r["t"]) <= 32
             and not (r["ties"] == "3" and float(r["t"]) in (-math.log(.004), 7.5))]
    yield "adoption", "ties t", data

    names = {"const", "copy", "AND12", "AND4", "AND13", "parity"}
    yield "gate_rules", "label", [r for r in rows(G, "systems_named") if r["label"] in names | {"XOR12", "XOR13"}]
    yield "gate_windows", "name law t", [dict(r, Kbits=r["K"]) for r in rows(G, "summary")
                                        if r["name"] in names and float(r["t"]) < 7]
    yield "gate_votes", "name mode t", [dict(r, Kbits=r["K"]) for r in rows(G, "voting")
                                       if r["name"] in {"parity", "AND13"}]

    grid = {(r["rule"], float(r["sigma"])): r["r"] for r in rows(C, "calibration_verified")
            if r["phase"] == "main"}
    yield "norm_calibration", "rule", [
        dict(rule=f"0x{int(f):04X}", sgd=r["target"], unit=r["x"], flag_unit=r["warning"],
             w14=grid[f, 1.4], w175=grid[f, 1.75], w21=grid[f, 2.1])
        for r in rows(C, "calibration_targets") for f in [r["rule"]]]
    yield "norm_holdout", "rule eps", rows(C, "heldout")
    yield "norm_init", "scale", [r for r in rows("init_retention_20261214", "summary") if float(r["eps"]) == .01]
    yield "norm_layers", "rule epsilon prior", [r for r in rows(M, "comparison") if not r["prior"].endswith("_long")]
    above = {(r["optimizer"], r["metric"]): r["above"] for r in rows(N, "paired") if r["reference"] == "SGD_0.1"}
    data = rows(N, "summary")
    for r in data:
        for k in ("H", "O", "R", "raw"):
            r[k + "_above_sgd"] = above.get((r["optimizer"], k), "")
    yield "norm_optimizers", "optimizer", data
    yield "norm_spheres", "radius scheme", [dict(r, ratio=r["ratio"] if r["scheme"] == "locked" else "")
                                           for r in rows(R, "spheres") if float(r["eps"]) == .01]
    groups = {}
    for r in rows(R, "estimates"):
        if r["group"] == "independent" or (r["group"] == "main" and float(r["eps"]) == .01):
            groups.setdefault((r["group"], int(r["rule"], 16)), {})[r["model"]] = r
    data = []
    for (panel, fid), d in groups.items():
        main = panel == "main"
        a = d["free" if main else "freshfree"]
        b = d["locked" if main else "fresh"]
        data.append(dict(panel=panel, rule=f"0x{fid:04X}", eps=a["eps"], sgd=a["sgd_R"],
                         unit=a["R"], fixed=b["R"], ratio=b["ratio"], sgd_raw=a["sgd_raw"],
                         repeat=d["repeat"]["R"] if main else "",
                         wide="" if main else d["oldscalefreshfree"]["R"],
                         wide_raw="" if main else d["oldscalefreshfree"]["raw"],
                         both=d["wide" if main else "oldscalefresh"]["R"]))
    yield "norm_transfer", "panel rule", data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    total = 0
    for name, keys, data in tables(args.work):
        folder = "static_features" if name in FEATURES else "static_volume"
        public = read(ASSETS / folder / (name + ".csv"))
        def key(row):
            return tuple(row[k] for k in keys.split())
        actual = {key(r): r for r in data}
        if len(actual) != len(data) or len(data) != len(public) or set(actual) != {key(r) for r in public}:
            raise ValueError((name, len(data), len(public), list(set(actual) ^ {key(r) for r in public})[:2]))
        for r in public:
            for k, expected in r.items():
                got = actual[key(r)][k]
                if got != expected and not (got and expected and math.isclose(
                        float(got), float(expected), rel_tol=1e-10, abs_tol=0)):
                    raise ValueError((name, key(r), k, got, expected))
        print(name, len(data))
        total += len(data)
    print("核对通过，总行数：", total)


if __name__ == "__main__":
    main()
