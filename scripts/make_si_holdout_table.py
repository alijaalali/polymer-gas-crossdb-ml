import csv
import re

DOI_TO_REFNUM = {
    "10.1038/s41467-021-26379-5": 20,
    "10.1039/c9ee01384a": 21,
    "10.1002/anie.202215250": 22,
    "10.1016/j.memsci.2022.120764": 23,
    "10.1126/science.abl7163": 24,
    "10.1002/anie.202420742": 25,
    "10.1021/acs.macromol.1c02317": 26,
    "10.1002/adma.202406076": 27,
    "10.1021/acs.macromol.0c01321": 28,
    "10.1016/j.ijhydene.2020.04.026": 29,
    "10.1016/j.memsci.2025.123781": 30,
    "10.1038/s41467-024-55540-z": 31,
    "10.1002/anie.202012441": 32,
    "10.1016/j.memsci.2019.117460": 33,
    "10.1021/acs.macromol.1c02573": 34,
    "10.1002/adfm.202104474": 35,
    "10.1016/j.memsci.2025.124233": 36,
    "10.1016/j.memsci.2025.123689": 37,
    "10.3390/polym15194019": 38,
    "10.1126/sciadv.abl8160": 39,
    "10.1021/acsami.9b16966": 40,
}


def esc(s):
    s = s.replace("\\", "")
    for a, b in [("%", "\\%"), ("&", "\\&"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$")]:
        s = s.replace(a, b)
    return s


def fmt(v):
    if v in ("", None):
        return "--"
    try:
        f = float(v)
    except ValueError:
        return esc(v)
    if f == int(f):
        return str(int(f))
    if abs(f) >= 100:
        return str(int(round(f)))
    if abs(f) >= 10:
        return "%.1f" % f
    if abs(f) >= 1:
        return "%.2f" % f
    return "%.4f" % f


def parse_condition(cond):
    c = cond.strip()
    if "not confirmed" in c or "not yet confirmed" in c:
        return "n.r.", "--"
    m = re.search(r"(-?\d+(?:\.\d+)?)\s+C\b", c)
    temp = m.group(1) if m else None
    rest = c[: m.start()] + c[m.end() :] if m else c
    rest = rest.replace("pure gas", "")
    parts = [p.strip() for p in rest.split(",")]
    parts = [p for p in parts if p and p.lower() != "1 bar"]
    notes = "; ".join(parts) if parts else "--"
    if temp is None:
        temp = "n.r."
    return temp, notes


STATUS_LABEL = {
    "novel": "Novel",
    "partial_duplicate": "Partial dup.",
    "fully_duplicate": "Excluded (dup.)",
}

gases = ["He", "H2", "O2", "N2", "CO2", "CH4"]
with open("data/holdout_literature_extracted_with_dupstatus.csv") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: (r["Name"], r["Reference"]))

counts = {"novel": 0, "partial_duplicate": 0, "fully_duplicate": 0}
lines = []
for r in rows:
    temp, notes = parse_condition(r.get("Condition", ""))
    refnum = DOI_TO_REFNUM[r["Reference"]]
    status = r.get("DuplicateStatus", "novel")
    counts[status] = counts.get(status, 0) + 1
    cells = [esc(r["Name"]), r.get("Year", ""), temp, esc(notes)]
    cells += [fmt(r.get(g, "")) for g in gases]
    cells.append(r"\mainref{%d}" % refnum)
    cells.append(STATUS_LABEL.get(status, status))
    lines.append(" & ".join(cells) + r" \\")

out = "\n".join(lines)
with open("scripts/_si_holdout_table_rows.tex", "w") as f:
    f.write(out)
print("wrote", len(lines), "rows to scripts/_si_holdout_table_rows.tex")
print("status counts:", counts)
assert counts["novel"] + counts["partial_duplicate"] + counts["fully_duplicate"] == 194
assert counts["novel"] + counts["partial_duplicate"] == 183, "main benchmark must be 183 rows"
