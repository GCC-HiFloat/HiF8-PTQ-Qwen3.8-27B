"""Check the published per-task scores and paired 50k counts using only the standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify():
    folder = ROOT / "results"
    data = json.loads((folder / "summary.json").read_text())
    cfg = json.loads((ROOT / "configs/models" / data["id"] / "config.json").read_text())
    require(cfg["name"] == data["model"], "Wrong model")
    tasks = data["tasks"]
    expected = {p.stem for p in (ROOT / "local_tasks").glob("*.yaml")}
    require({t["task"] for t in tasks} == expected and len(tasks) == len(expected) == 10, "Task list")
    require(sum(t["samples"] for t in tasks) == 41479, "Sample count")
    for t in tasks:
        metric = "exact_match,strict-match" if t["task"] == "gsm8k_ten" else "acc,none"
        require(t["metric"] == metric, t["task"])
    for name, rows in [("benchmarks", tasks), ("auxiliary", data["auxiliary"])]:
        if not rows:
            continue
        with (folder / f"{name}.csv").open(newline="") as f:
            require(list(csv.DictReader(f)) == [{k: str(v) for k, v in t.items()} for t in rows], name)
        for t in rows:
            a, b = t["baseline_pct"], t["hif8_pct"]
            require(0 <= a <= 100 and 0 <= b <= 100 and t["samples"] > 0, t["task"])
            require(math.isclose(b - a, t["delta_pp"], abs_tol=1e-9), t["task"])
            require(t["passed"] == (t["delta_pp"] > -0.5), t["task"])
    passed = sum(t["passed"] for t in tasks)
    require(passed == data["passed"], "Pass count")
    base, quant = (data["knowledge_reasoning"][key] for key in ("baseline", "hif8"))
    require(base.keys() == quant.keys() and base["overall"]["questions"] == 50000, "50k coverage")
    for key in base:
        require(base[key]["questions"] == quant[key]["questions"], key)
        for row in (base[key], quant[key]):
            n = row["questions"]
            require(0 <= row["correct"] <= n and 0 <= row["invalid"] <= n, key)
            require(math.isclose(row["correct"] / n, row["accuracy"], abs_tol=1e-9), key)
    for group in (base, quant):
        for dim in ("source", "domain", "language", "split"):
            for field in ("questions", "correct", "invalid"):
                count = sum(v[field] for k, v in group.items() if k.startswith(dim + "/"))
                require(count == group["overall"][field], (dim, field))
    delta = (quant["overall"]["correct"] - base["overall"]["correct"]) / 500
    require(math.isclose(delta, data["delta_50k_pp"], abs_tol=1e-9), "50k difference")
    print(f"{cfg['name']}  {passed}/10  50k {base['overall']['accuracy']:.3%} -> "
          f"{quant['overall']['accuracy']:.3%}  {delta:+.3f} pp")


if __name__ == "__main__":
    verify()
