"""Change C1 at grid level: the original and the edited knowledge-management grids compared request by request.
python c1_grid_compare.py km_orig.json km_c1.json   (logs written by: python -m evalkit.run knowledge_asset --repo memory --log <file>)"""
import json, sys
from collections import Counter
a = json.load(open(sys.argv[1]))["records"]; b = json.load(open(sys.argv[2]))["records"]
k = lambda r: (r["path"], r["index"], r["person"], r["channel"], str(r["target"]))
A, B = {k(r): r for r in a}, {k(r): r for r in b}
READ = {"list", "get", "get_version", "keyword", "semantic", "hybrid", "tool_list", "tool_get", "tool_get_version", "tool_search"}
print("requests", len(a), len(b), "keys only in one", len(set(A) ^ set(B)))
both = set(A) & set(B)
ra = [x for x in both if x[3] in READ]; act = [x for x in both if x[3] == "action"]; cre = [x for x in both if x[3] == "create"]
dr = [x for x in ra if (A[x]["got"], A[x].get("guidance_ok")) != (B[x]["got"], B[x].get("guidance_ok"))]
da = [x for x in act if A[x]["got"] != B[x]["got"]]; dc = [x for x in cre if A[x]["got"] != B[x]["got"]]
print("read requests", len(ra), "changed", len(dr)); print("action requests", len(act), "changed", len(da)); print("create requests", len(cre), "changed", len(dc))
for (person, before, after), n in sorted(Counter((x[2], A[x]["got"], B[x]["got"]) for x in da).items()):
    print(f"{person}: {'accepted' if before else 'refused'} -> {'accepted' if after else 'refused'}: {n}")
