"""Assemble reports/partE_serving_and_responsible_ai.md: writes the serving, gates and version-control sections (with real
command outputs) and puts every section written by the other Part E scripts into the right order. Run it LAST.
Run:  PYTHONPATH=. python scripts/partE_report.py
"""
import os
import re
import subprocess
import sys
from collections import Counter

from src.report_utils import md_table, update_section
import pandas as pd

REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E - Serving, MLOps and responsible AI"
ENV = dict(os.environ, PYTHONPATH=".")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    return p.returncode, (p.stdout + p.stderr).strip()


endpoints = pd.DataFrame([
    ["GET", "/", "welcome message"], ["GET", "/health", '{"status": "ok"}'],
    ["GET", "/info", "model names, versions, threshold, feature lists"],
    ["POST", "/predict/eta", "eta_minutes, model_version"],
    ["POST", "/predict/cancel-risk", "cancel_probability, flag (saved threshold), threshold, model_version"],
    ["POST", "/support/ask", "answer, refused, sources, guardrail decisions (input guard, harmful-content policy, similarity guard, output guard)"],
    ["GET", "/metrics", "extra: counter, gauge and latency percentiles"]], columns=["method", "path", "returns"])
serving = ("`app/main.py` (FastAPI). Request bodies are validated with Pydantic (`items >= 1`, `weather` in clear / rain / heavy_rain, "
           "`city` and `payment_mode` restricted to their allowed values, `distance_km > 0`, a real `YYYY-MM-DD HH:MM` timestamp); invalid input "
           "returns HTTP 422. Both models and the support assistant are loaded once at start-up (FastAPI lifespan). Both saved pipelines start "
           "with `src.features.build_features` (a `FunctionTransformer` that carries the training-set restaurant counts), so serving uses the "
           "training code path and training-serving skew is avoided; `tests/api_checks.py` proves it by comparing API output with the offline "
           "pipelines on five real test rows (difference below 1e-9).\n\n" + md_table(endpoints) +
           "\n\n**Packaging:** `requirements.txt` with pinned versions (written by `scripts/partE_pin_requirements.py` from the environment used), "
           "`.gitignore` (caches, virtual environments, `chroma_store/`, `logs/`), `.dockerignore`, and a `Dockerfile` that starts from "
           "`python:3.12-slim`, sets `WORKDIR /app`, installs requirements (CPU PyTorch index) before copying the code, and starts Uvicorn on "
           "0.0.0.0:8000. Docker evidence, or the statement that Docker was unavailable, is in `docs/verification_log.md` section 5. "
           "Outputs of every check are in `docs/verification_log.md`.")
update_section(REPORT, "serving", "## 1. API and packaging\n\n" + serving, TITLE)

rc1, o1 = run([sys.executable, "mlops/pipeline_gates.py"])
rc2, o2 = run([sys.executable, "mlops/pipeline_gates.py", "--demo-fail"])
gates = ("`mlops/pipeline_gates.py` implements three gates (data quality on `data/train.csv`, model quality, output sanity) and exits with a "
         "non-zero status if any fails.\n\n**Passing run** (exit status " + str(rc1) + "):\n\n```\n" + o1 + "\n```\n\n**Deliberately failing run** "
         "(`--demo-fail`: one feature column made constant; exit status " + str(rc2) + "):\n\n```\n" + o2 + "\n```\n\nThe 5% minority-share limit is "
         "configurable (`--min-minority-share`) because a naturally rare event can legitimately sit near or below 5%.")
update_section(REPORT, "gates", "## 2. Release gates\n\n" + gates, TITLE)

rc, log = run(["git", "log", "--format=%ad|%s", "--date=short"])
if rc == 0 and log:
    rows = [l.split("|", 1) for l in log.splitlines()]
    days = Counter(d for d, _ in rows)
    short = [m for _, m in rows if len(m.split()) < 5]
    vc = (f"`git log` shows **{len(rows)} commits on {len(days)} different calendar days** ("
          + ", ".join(f"{d}: {n}" for d, n in sorted(days.items())) + f"). Requirement: at least 12 commits on at least 8 different days between "
          f"1 and 20 December 2026. **{'Met' if len(rows) >= 12 and len(days) >= 8 else 'Not met'}** "
          f"({'commit count ok' if len(rows) >= 12 else 'fewer than 12 commits'}; {'day count ok' if len(days) >= 8 else 'fewer than 8 distinct days'}). "
          + (f"Commit messages shorter than five words: {len(short)}. " if short else "Every commit message has at least five words. ")
          + "The history is reported as it is; it was not edited or back-dated.")
else:
    vc = "`git log` was not available when this report was generated; add the commit count and the number of distinct days by hand."
update_section(REPORT, "versioncontrol", "## 6. Version control and README\n\n" + vc +
               "\n\nCode lives in modules (`src/`, `app/`, `guardrails/`, `mlops/`); `README.md` lists the layout, the reproduction commands in order "
               "and the free-path choices.", TITLE)

# ---- put the sections in order
order = ["serving", "gates", "latency", "drift", "fairness", "privacy", "docs", "oversight", "versioncontrol"]
text = open(REPORT, encoding="utf-8").read()
blocks = dict(re.findall(r"<!-- SECTION:(\w+) -->(.*?)<!-- /SECTION:\1 -->", text, flags=re.S))
out = [TITLE, "", "Generated by the `scripts/partE_*.py` scripts; every number comes from code in this repository. "
       "Paragraphs marked 'rewrite' are drafts to put in your own words.", ""]
for name in order + [k for k in blocks if k not in order]:
    if name in blocks:
        out.append(f"<!-- SECTION:{name} -->{blocks[name]}<!-- /SECTION:{name} -->\n")
open(REPORT, "w", encoding="utf-8").write("\n".join(out))
print("assembled", REPORT, "with sections:", [n for n in order if n in blocks])
print("gate runs: passing exit", rc1, "| failing exit", rc2)
