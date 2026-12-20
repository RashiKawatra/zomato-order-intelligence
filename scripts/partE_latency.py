"""Send 200 simulated requests through the test client and report P50/P95/P99 latency and 20 sample log lines.
Run:  PYTHONPATH=. python scripts/partE_latency.py     (writes the 'latency' section of the Part E report)
"""
import json
import os
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_PATH, METRICS
from src.features import REQUIRED_INPUT
from src.report_utils import md_table, update_section

REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E - Serving, MLOps and responsible AI"
QUESTIONS = ["My food came 40 minutes later than promised, do I get anything?", "How long until my cancelled order's money comes back?",
             "Can I pay cash for a 4,500 rupee party order?", "I have two coupon codes, can both be applied to one order?"]
rows = pd.read_csv("data/test.csv").dropna(subset=REQUIRED_INPUT).head(200).reset_index(drop=True)
if LOG_PATH.exists():
    os.remove(LOG_PATH)
per = {"/predict/eta": [], "/predict/cancel-risk": [], "/support/ask": []}
with TestClient(app) as client:
    METRICS.reset()
    for i, r in rows.iterrows():
        body = {"restaurant_id": int(r.restaurant_id), "order_ts": r.order_ts, "city": r.city, "items": int(r["items"]),
                "order_value_inr": float(r.order_value_inr), "distance_km": float(r.distance_km), "rider_load": int(r.rider_load),
                "weather": r.weather, "payment_mode": r.payment_mode, "promo_used": int(r.promo_used)}
        ep = ["/predict/eta", "/predict/cancel-risk", "/support/ask"][i % 3]
        payload = {"question": QUESTIONS[i % len(QUESTIONS)]} if ep == "/support/ask" else body
        t0 = time.perf_counter()
        resp = client.post(ep, json=payload)
        per[ep].append((time.perf_counter() - t0) * 1000)
        assert resp.status_code == 200, (ep, resp.status_code, resp.text)
    snap = client.get("/metrics").json()
print(json.dumps(snap, indent=1))
lat = snap["latency_ms"]
rows_t = [{"scope": "all 200 requests (server-side handler time)", "P50 ms": lat["p50"], "P95 ms": lat["p95"], "P99 ms": lat["p99"]}]
for ep, v in per.items():
    rows_t.append({"scope": f"{ep} (client-side, {len(v)} requests)", "P50 ms": np.percentile(v, 50), "P95 ms": np.percentile(v, 95), "P99 ms": np.percentile(v, 99)})
lines = open(LOG_PATH, encoding="utf-8").read().strip().split("\n")
assert len(lines) == 200
banned = ["question", "restaurant_id", "order_ts", "customer", "city", "payment_mode", "order_value"]
assert not any(b in l for l in lines for b in banned), "a log line contains request data"
sample = lines[-20:]
print("\n".join(sample))
txt = (f"{snap['total_predictions']} requests were sent through FastAPI's test client (an equal mix of the three prediction endpoints, "
       "real test-set orders). Counter: total predictions " + str(snap["total_predictions"]) + ", total errors " + str(snap["total_errors"]) +
       f". Gauge: share of the last 100 cancel-risk predictions that were flagged = {snap['flagged_share_last_100_cancel_predictions']}.\n\n"
       + md_table(pd.DataFrame(rows_t), floatfmt="{:.2f}") + "\n\nThe P99 matters more than the average because it is what the slowest "
       "1% of customers experience; a service can have a good mean and still time out for many users once traffic is high, and "
       "tail latency is what service-level objectives and timeouts are set against (rewrite in your own words).\n\n"
       "Twenty sample lines of `logs/predictions.jsonl` (the file is git-ignored; the lines contain no request body or personal data - "
       "asserted by the script):\n\n```\n" + "\n".join(sample) + "\n```")
update_section(REPORT, "latency", "## 3. Structured logging, metrics and latency\n\n" + txt, TITLE)
print("updated section 'latency'")
