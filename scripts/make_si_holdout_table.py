import csv

STATUS_ABBR = {"novel": "Novel", "partial_duplicate": "Partial dup.", "fully_duplicate": "Full dup."}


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


gases = ["He", "H2", "O2", "N2", "CO2", "CH4"]
with open("data/holdout_literature_extracted_with_dupstatus.csv") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: (r["Name"], r["Reference"]))

lines = []
for r in rows:
    cells = [esc(r["Name"]), "\\url{%s}" % r["Reference"], r.get("Year", "")]
    cells += [fmt(r.get(g, "")) for g in gases]
    cells.append(STATUS_ABBR.get(r.get("DuplicateStatus", ""), ""))
    lines.append(" & ".join(cells) + r" \\")

out = "\n".join(lines)
with open("scripts/_si_holdout_table_rows.tex", "w") as f:
    f.write(out)
print("wrote", len(lines), "rows to scripts/_si_holdout_table_rows.tex")
