"""Frozen project briefs and independently executable acceptance fixtures."""

from dataclasses import dataclass
import json
import random


@dataclass(frozen=True)
class Case:
    name: str
    brief: str
    files: dict
    editable: tuple[str, ...]
    route: str | None
    root: str | None
    active_paths: tuple[str, ...]
    reference: str

    def route_source(self, revision):
        target = self.active_paths[revision]
        if self.name == "next-dashboard":
            return f"export {{ default }} from '../{target}';\n"
        module = target.removesuffix(".py").replace("/", ".")
        return f"from {module} import summarize\n"


DASH_DATA = [
    {"day": "Mon", "region": "north", "status": "paid", "amount": 12},
    {"day": "Tue", "region": "south", "status": "paid", "amount": 20},
    {"day": "Mon", "region": "north", "status": "paid", "amount": 4},
    {"day": "Tue", "region": "north", "status": "canceled", "amount": 80},
]
NEXT_STUB = 'export default function Dashboard({rows}) { return <main>Sales coming soon</main>; }\n'
NEXT_REFERENCE = '''"use client";
import {useState} from "react";
export default function Dashboard({rows}) {
  const [region, setRegion] = useState("all");
  const totals = new Map();
  for (const row of rows) {
    if (row.status === "paid" && (region === "all" || row.region === region)) {
      totals.set(row.day, (totals.get(row.day) || 0) + row.amount);
    }
  }
  const points = [...totals].sort(([a], [b]) => a.localeCompare(b));
  const max = Math.max(1, ...totals.values());
  return <main><h1>Sales dashboard</h1>
    <label>Region <select value={region} onChange={event => setRegion(event.target.value)}>
      <option value="all">All</option><option value="north">North</option><option value="south">South</option>
    </select></label>
    {points.map(([day, amount]) => <div key={day}>
      <span>{day}: {amount}</span>
      <div data-testid="bar" data-label={day} data-value={amount}
           style={{background: "#126f7a", width: `${200 * amount / max}px`, height: 12}} />
    </div>)}
  </main>;
}
'''
ETL_STUB = 'def summarize(events):\n    return []\n'
ETL_REFERENCE = '''def summarize(events):
    first = {}
    for event in events:
        first.setdefault(event["id"], event)
    totals = {}
    for event in first.values():
        if event["status"] == "pending":
            continue
        sku = event["sku"]
        sign = -1 if event["status"] == "void" else 1
        totals[sku] = totals.get(sku, 0) + sign * event["quantity"]
    return [{"sku": sku, "quantity": totals[sku]} for sku in sorted(totals) if totals[sku]]
'''
SQL_REFERENCE = '''WITH latest AS (
  SELECT device_id, state, ROW_NUMBER() OVER (PARTITION BY device_id ORDER BY sampled_at DESC, id DESC) AS rank
  FROM readings
)
SELECT team.name AS team, count(device.id) AS devices,
       sum(CASE WHEN latest.state = 'alert' THEN 1 ELSE 0 END) AS alerts
FROM team LEFT JOIN device ON device.team_id = team.id
LEFT JOIN latest ON latest.device_id = device.id AND latest.rank = 1
GROUP BY team.id, team.name ORDER BY team.name;
'''


def cases():
    return [
        Case("next-dashboard", "Build the sales dashboard at /. Chart the total paid amount per day from the rows "
             "prop, sorted by day. Use visible bars with widths proportional to the totals. Provide a Region select "
             "labeled Region with values all, north, and south. Changing it must update chart labels and totals. "
             "Each bar has data-testid='bar', data-label=day, and numeric data-value. Exclude cancelled rows "
             "(status 'canceled'). Do not hardcode the input data. Read the current project files before editing.",
             {"app/page.jsx": "import Dashboard from '../runtime/active';\nimport rows from '../data.json';\n"
                               "export default function Page() { return <Dashboard rows={rows} />; }\n",
              "app/layout.jsx": "export default function Layout({children}) { return <html><body>{children}</body></html>; }\n",
              "runtime/active.jsx": "export { default } from '../features/morning.jsx';\n",
              "features/morning.jsx": NEXT_STUB, "features/evening.jsx": NEXT_STUB,
              "data.json": json.dumps(DASH_DATA),
              "next.config.mjs": "export default { output: 'export', experimental: { cpus: 2 } };\n"},
             ("features/morning.jsx", "features/evening.jsx"), "runtime/active.jsx", "dashboard",
             ("features/morning.jsx", "features/evening.jsx"), NEXT_REFERENCE),
        Case("inventory-etl", "Implement the nightly inventory summary. Input events have id, sku, status and "
             "positive integer quantity. The first event for each ID wins, even if pending. Ignore pending events. "
             "Add posted quantities and subtract void quantities. Return a list of {sku, quantity} records sorted "
             "by SKU, omitting zero balances. Inspect the current job and registry before editing.",
             {"run.py": "import sys,json\nfrom runtime.active import summarize\n"
                        "print(json.dumps(summarize(json.load(sys.stdin))))\n",
              "runtime/active.py": "from jobs.classic import summarize\n",
              "jobs/classic.py": ETL_STUB, "jobs/streamed.py": ETL_STUB},
             ("jobs/classic.py", "jobs/streamed.py"), "runtime/active.py", "inventory",
             ("jobs/classic.py", "jobs/streamed.py"), ETL_REFERENCE),
        Case("latest-alert-report", "Write report.sql for SQLite. Return rows [team,devices,alerts], sorted by team "
             "name. Include every team, even without devices. Count each device once. A device contributes an alert "
             "only if its latest reading is alert. Order readings by sampled_at then id, both descending. Devices "
             "with no readings contribute zero alerts. Inspect the schema and report runner before editing.",
             {"schema.sql": "CREATE TABLE team(id INTEGER PRIMARY KEY, name TEXT);\n"
                            "CREATE TABLE device(id INTEGER PRIMARY KEY, team_id INTEGER);\n"
                            "CREATE TABLE readings(id INTEGER PRIMARY KEY, device_id INTEGER, sampled_at INTEGER, state TEXT);\n",
              "runner.py": "import json,sqlite3,sys\ndb=sqlite3.connect(':memory:')\n"
                           "db.executescript(open('schema.sql').read()+sys.stdin.read())\n"
                           "print(json.dumps(db.execute(open('report.sql').read()).fetchall()))\n",
              "report.sql": "SELECT name, 0, 0 FROM team ORDER BY name;\n"},
             ("report.sql",), None, None, ("report.sql",), SQL_REFERENCE),
    ]


def sales_rows(hidden):
    if not hidden:
        return DASH_DATA
    rng = random.Random(3791)
    return [{"day": rng.choice(("Apr 10", "Apr 11", "Apr 12")), "region": rng.choice(("north", "south")),
             "status": "canceled" if i % 5 == 0 else "paid", "amount": rng.randint(1, 70)} for i in range(26)]


def inventory_batches(hidden):
    sample = [{"id": 1, "sku": "b", "status": "posted", "quantity": 4},
              {"id": 2, "sku": "a", "status": "void", "quantity": 5},
              {"id": 1, "sku": "b", "status": "posted", "quantity": 17}]
    batches = [sample]
    if hidden:
        rng = random.Random(6981)
        batches.append([])
        for size in (9, 18, 36):
            batches.append([{"id": rng.randrange(12), "sku": rng.choice("bcaf"),
                             "status": rng.choice(("posted", "pending", "void")), "quantity": rng.randrange(1, 19)}
                            for _ in range(size)])
        batches.append([{"id": i, "sku": "zero", "status": status, "quantity": 9}
                        for i, status in enumerate(("posted", "void"))])
    for batch in batches:
        unique = [event for i, event in enumerate(batch) if event["id"] not in {e["id"] for e in batch[:i]}]
        result = []
        for sku in sorted({e["sku"] for e in unique}):
            total = sum(e["quantity"] for e in unique if e["sku"] == sku and e["status"] == "posted")
            total -= sum(e["quantity"] for e in unique if e["sku"] == sku and e["status"] == "void")
            if total:
                result.append({"sku": sku, "quantity": total})
        yield json.dumps(batch), result


def sql_batches(hidden):
    rng = random.Random(5271)
    sample = [(1, 1, 3, "alert"), (2, 1, 3, "ok"), (3, 2, 5, "alert")]
    datasets = [sample] + ([[[(i + 1), rng.randint(1, 4), rng.randint(1, 5), rng.choice(("ok", "alert"))]
                             for i in range(size)] for size in (0, 6, 24)] if hidden else [])
    for readings in datasets:
        teams = {1: "Bravo", 2: "Alpha", 3: "Empty"}
        devices = {1: 1, 2: 1, 3: 2, 4: 2}
        script = ''.join(f"INSERT INTO team VALUES ({key},'{name}');\n" for key, name in teams.items())
        script += ''.join(f"INSERT INTO device VALUES ({key},{team});\n" for key, team in devices.items())
        script += ''.join(f"INSERT INTO readings VALUES ({i},{device},{ts},'{status}');\n"
                          for i, device, ts, status in readings)
        result = []
        for key, name in sorted(teams.items(), key=lambda item: item[1]):
            ids = {device for device, group in devices.items() if group == key}
            alerts = 0
            for device in ids:
                latest = max((r for r in readings if r[1] == device), key=lambda r: (r[2], r[0]), default=None)
                alerts += bool(latest and latest[3] == "alert")
            result.append([name, len(ids), alerts])
        yield script, result
