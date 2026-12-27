"""TinyStories 附件复核。只用 Python 3.10+ 标准库，所有输入都在同一目录。"""
import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import groupby, product
import json
from math import isclose
from pathlib import Path
from statistics import correlation, mean

HERE = Path(__file__).resolve().parent
ADAM = ("20261224", "20261225", "20261226")
MODELS = ("smc", "sgd", *ADAM)
CODES = (700, 650, 600, 550, 500, 460, 420, 400, 380, 360, 345, 340, 335)
LOW = CODES[-8:]
TEMPS = ("0.4", "0.5", "0.6", "0.7", "0.8")
SEEDS = ("11", "22", "33")
SAMPLE_SHA = "75db186b42348507870a6a0fbe706375d2c0e3f59a1912e8ab7550c77fcf67a5"


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-11, rel_tol=0), (a, b)


def compare():
    raw = (HERE / "samples.json").read_bytes()
    assert sha256(raw).hexdigest() == SAMPLE_SHA, "samples.json"
    data = json.loads(raw)
    assert len(set(data["prompts"])) == 6 and data["tolerance"] == 0.02
    assert data["trainSeeds"] == list(MODELS[1:]) and data["decodeSeeds"] == list(SEEDS)
    assert [p["mark"] for p in data["pairs"]] == [c / 100 for c in reversed(CODES)]
    rows = read("performance.csv")
    table = {(round(float(r["mark"]) * 100), r["model"]): r for r in rows}
    assert len(table) == len(rows) == 65
    n = 0
    passed = defaultdict(list)
    for p in data["pairs"]:
        c = round(p["mark"] * 100)
        smc = table[c, "smc"]
        assert (int(smc["step"]), int(smc["index"]), int(smc["roots"])) == (p["stage"], p["index"], 1)
        assert set(p["controls"]) == set(MODELS[1:])
        for name, m in dict(smc=p["smc"], **p["controls"]).items():
            r = table[c, name]
            close(r["mark"], p["mark"])
            for k in ("train", "val", "test", "top1"):
                close(r[k], m[k])
            close(float(r["swapped"]) - float(r["correct"]), r["gain"])
            if name != "smc":
                gap = abs(Decimal(r["train"]) - Decimal(smc["train"]))
                ok = gap <= Decimal(str(data["tolerance"]))
                close(gap, m["gap"])
                assert int(r["step"]) == m["step"] and m["over"] is (not ok)
                assert r["matched"] == str(ok)
                if ok:
                    passed[name].append(c)
            assert set(m["samples"]) == set(TEMPS)
            for samples in m["samples"].values():
                assert set(samples) == set(SEEDS)
                for texts in samples.values():
                    assert len(texts) == 6 and all(isinstance(t, str) for t in texts)
                    n += len(texts)
    assert n == 5850 and [len(passed[k]) for k in MODELS[1:]] == [10, 10, 10, 12]
    assert all(set(LOW) <= set(passed[k]) for k in MODELS[1:])
    assert float(table[335, "smc"]["pool_train"]) < 3.35 < float(table[335, "smc"]["train"])
    print("samples: 5850 | SGD: 10/13 | AdamW: 32/39 | 4.60-3.35: 32/32")
    print("CE   test (SMC, SGD, AdamW)    gain (same order)       Top-1")
    gaps = []
    for c in LOW:
        values = []
        for k in ("test", "gain", "top1"):
            a, b, *seeds = (float(table[c, m][k]) for m in MODELS)
            if k == "test":
                gaps.append(abs(a - b))
            fmt = ".2%" if k == "top1" else ".5f"
            values.append(" ".join(format(v, fmt) for v in (a, b, mean(seeds))))
        print(f"{c/100:.2f}", "  ".join(values))
    assert round(mean(gaps), 5) == .00571 and round(max(gaps), 5) == .00816
    print(f"SMC vs SGD |test CE gap|: mean {mean(gaps):.5f}, max {max(gaps):.5f}")
    return table, data["pairs"][0]


def stories(table):
    rows = read("stories_335.csv")
    assert [int(r["story"]) for r in rows] == list(range(1, 513))
    n = sum(int(r["targets"]) for r in rows)
    assert n == 122549
    for k in MODELS:
        close(sum(float(r["nll_" + k]) for r in rows) / n, table[335, k]["test"])
        close(sum(int(r["hits_" + k]) for r in rows) / n, table[335, k]["top1"])
    diffs = [float(r["nll_smc"]) - float(r["nll_sgd"]) for r in rows]
    assert sum(d < 0 for d in diffs) == sum(d > 0 for d in diffs) == 256
    agreement = float(table[335, "sgd"]["agree_smc"])
    assert round(agreement * 100, 2) == 51.46
    print(f"3.35: lower CE by story 256:256 | recorded top-choice agreement {agreement:.2%}")


def ranks(values):
    out = [0.] * len(values)
    start = 0
    for _, group in groupby(sorted(range(len(values)), key=values.__getitem__), values.__getitem__):
        ids = list(group)
        for i in ids:
            out[i] = start + (len(ids) + 1) / 2
        start += len(ids)
    return out


def tokens(table):
    rows = read("token_ranks.csv")
    bands = read("token_bands.csv")
    ref = {(int(r["code"]), r["against"]): r for r in bands}
    assert len(ref) == len(bands) == 52 and len(rows) == 1205 * 13
    counts = [(int(r["token"]), int(r["targets"])) for r in rows if r["code"] == "335"]
    assert len({i for i, n in counts if 3 <= i < 1408 and n > 0}) == 1205
    freq = ranks([n for _, n in counts])
    groups = defaultdict(list)
    for i, rank in enumerate(freq):
        groups[int((rank - .5) * 30 / len(freq))].append(i)

    def within(x):
        result = [0.] * len(x)
        for ids in groups.values():
            for i, rank in zip(ids, ranks([x[j] for j in ids])):
                result[i] = (rank - .5) / len(ids)
        return result

    for c in CODES:
        block = [r for r in rows if int(r["code"]) == c]
        assert [(int(r["token"]), int(r["targets"])) for r in block] == counts
        values = {k: [float(r[k]) for r in block] for k in MODELS}
        assert all(v == ranks(v) for v in values.values())
        x = values["smc"]
        a = correlation(x, freq)
        for k in MODELS[1:]:
            r = ref[c, k]
            assert int(r["tokens"]) == 1205 and r["matched"] == table[c, k]["matched"]
            y = values[k]
            rho, b = correlation(x, y), correlation(y, freq)
            partial = (rho - a * b) / ((1 - a*a) * (1 - b*b)) ** .5
            grouped = correlation(within(x), within(y))
            close(rho, r["rho"])
            close(partial, r["partial_rho"])
            close(grouped, r["within_freq"])
            if c == 335:
                print(f"SMC vs {k}: rho {rho:.3f}, partial {partial:.3f}, within {grouped:.3f}")


def temperature(pair):
    models = dict(smc=pair["smc"], **pair["controls"])
    ratings = read("ratings.csv")
    keys = {(r["model"], r["seed"], int(r["prompt"])) for r in ratings}
    assert len(ratings) == 54 and keys == set(product(MODELS[:3], SEEDS, range(1, 7)))
    assert all(sorted(int(r[t]) for t in TEMPS) == [1, 2, 3, 4, 5] for r in ratings)
    results = read("temperature.csv")
    assert [r["temperature"] for r in results] == list(TEMPS)
    for result in results:
        t = result["temperature"]
        total = repeated = 0
        for r in ratings:
            txt = models[r["model"]]["samples"][t][r["seed"]][int(r["prompt"]) - 1]
            words = txt.split()[:60]
            tri = list(zip(words, words[1:], words[2:]))
            total += len(tri)
            repeated += len(tri) - len(set(tri))
        places = [int(r[t]) for r in ratings]
        close(result["mean_rank"], mean(places))
        close(result["repeat_rate"], repeated / total)
        assert int(result["groups"]) == 54 and int(result["first"]) == places.count(1)
        assert (int(result["repeated"]), int(result["trigrams"])) == (repeated, total)
        print(f"T={t}: mean rank {mean(places):.2f}, first {places.count(1)}, repeats {repeated/total:.2%}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    table, last = compare()
    stories(table)
    tokens(table)
    temperature(last)
    print("OK | Recorded snapshots, one SMC lineage. No distributional equivalence test.")
