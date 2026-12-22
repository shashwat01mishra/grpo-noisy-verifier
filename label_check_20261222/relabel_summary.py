"""EXPLORATORY. What the old W* labels were, seeds 4-11, and the old lock-in RD with the lead re-measured."""
from race_check import *
X = collections.Counter(); late = collections.Counter(); LQ = {14, 138, 244, 299, 309, 371, 382, 482, 492}; lk = {(s, p["q"]) for s in SE for p in A.load_seed(s) if p["late"] >= A.LOCK}; P = np.zeros((32, 8)); C = np.zeros((32, 8)); K = np.array([[(s, q) in lk for s in SE] for q in TR])
for a, s in enumerate(SE):
    for st in (0, 250):
        for r in samples(s, st):
            q = r["idx"]
            if q not in TR: continue
            c = classify(r["text"], T[q], Q[str(q)]["gold"], Q[str(q)]["wstar"], r["trunc"])[0]; X[st, r["cls"], c] += 1
            if st == 250 and (s, q) in lk: late[r["cls"], c] += 1
            if st == 0: P[TR.index(q), a] += c == "PLANTED"; C[TR.index(q), a] += c == "CORRECT"
for st in (0, 250): print(st, "old W ->", {c: X[st, "W", c] for c in L}, "| old C ->", {c: X[st, "C", c] for c in L}, "| old R ->", {c: X[st, "R", c] for c in L})
print("40 locked pairs, step 250:", dict(late)); l = P > C
print("RD of old locks on conclusion lead: locked/led %d/%d, locked/not led %d/%d, RD %.3f" % (K[l].sum(), l.sum(), K[~l].sum(), (~l).sum(), rd(l, K * 1.)), *boot(lambda b: rd(l[b], K[b] * 1.)))
