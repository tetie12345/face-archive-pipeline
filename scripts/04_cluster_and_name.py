"""Rebuild everything from scratch: re-cluster (deterministic) -> apply name_map ->
auto-merge unnamed fragments into named persons at a given NN-sim threshold ->
write cluster tsv, csv, viewer index, and a review index of every auto-merged face."""
import base64, numpy as np, collections, json, csv, os, re, sys, time

OUT = "/home/FlorisTabak/.hermes/cache/scratch"
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.60

t0 = time.time()
rows = []
with open(f"{OUT}/faces.tsv") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == 8:
            rows.append((p[0], int(p[1]), base64.b64decode(p[7])))
E = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
E /= np.linalg.norm(E, axis=1, keepdims=True)
print("loaded", len(rows), "faces", f"{time.time()-t0:.0f}s", flush=True)

# --- 1. single-linkage 0.65 whole tree
parent = list(range(len(E)))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
B = 2048
for i0 in range(0, len(E), B):
    S = E @ E[i0:i0+B].T
    for c in range(S.shape[1]):
        js = np.nonzero(S[:, c] >= 0.65)[0]
        for j in js:
            gi, gj = find(int(j)), find(i0 + c)
            if gi != gj: parent[gi] = gj
groups = collections.defaultdict(list)
for i in range(len(E)):
    groups[find(i)].append(i)
print("single-link groups:", len(groups), f"{time.time()-t0:.0f}s", flush=True)

# --- 2. average-linkage split of clusters > 300 faces
import sklearn
from sklearn.cluster import AgglomerativeClustering
final = []
for root, members in groups.items():
    if len(members) <= 300:
        final.append(members); continue
    idx = np.array(members); sub = E[idx]
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=0.42,
                                  metric="cosine", linkage="average").fit_predict(sub)
    parts = collections.defaultdict(list)
    for j, l in enumerate(lab): parts[l].append(int(idx[j]))
    final += list(parts.values())
print("avg-split groups:", len(final), f"{time.time()-t0:.0f}s", flush=True)

# original Person_NN numbering = size-descending order of this build
clusters = {}
for n, members in enumerate(sorted(final, key=lambda v: -len(v)), 1):
    clusters[f"Person_{n:02d}" if n < 100 else f"Person_{n}"] = members

# --- 3. apply name map + junk deletions
# names.csv maps "Person_NN,name" (see names.example.csv); falls back to name_map.json
nmap_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "names.csv")
if os.path.exists(nmap_path):
    nmap = {}
    with open(nmap_path) as nf:
        for row in csv.reader(nf):
            if len(row) == 2 and row[0] != "Person_NN":
                nmap[row[0].strip()] = row[1].strip()
else:
    nmap = json.load(open(f"{OUT}/name_map.json"))
DELETE = {"Person_22", "Person_31", "Person_116", "Person_181"}
named = collections.defaultdict(list)
unnamed = {}
for label, members in clusters.items():
    if label in DELETE: continue
    nm = nmap.get(label, label)
    if nm.startswith("Person_"):
        unnamed[nm] = members
    else:
        named[nm].extend(members)

# --- 4. auto-merge by max face-to-face NN similarity
rng = np.random.default_rng(5)
refs = {}
for nm, mem in named.items():
    idxs = np.array(mem)
    if len(idxs) > 1200:
        idxs = rng.choice(idxs, 1200, replace=False)
    refs[nm] = E[idxs]
names = list(refs)
moved = collections.defaultdict(list)   # person -> review entries
assign_log = []
for label, members in sorted(unnamed.items(), key=lambda kv: -len(kv[1])):
    idxs = np.array(members); sub = E[idxs]
    best = (-1.0, None)
    for nm in names:
        s = float((sub @ refs[nm].T).max())
        if s > best[0]: best = (s, nm)
    if best[0] >= TH:
        named[best[1]].extend(members)
        moved[best[1]].append({"from": label, "sim": round(best[0], 3), "faces": members})
        assign_log.append({"from": label, "to": best[1], "sim": round(best[0], 3), "size": len(members)})
        print(f"  merged {label} ({len(members)}f) -> {best[1]} sim={best[0]:.3f}", flush=True)
    else:
        named[label] = list(members)   # stays Person_NN
print(f"auto-merged clusters: {len(assign_log)} at th={TH}", f"{time.time()-t0:.0f}s", flush=True)

# --- 5. outputs
order = sorted(named.items(), key=lambda kv: -len(kv[1]))
with open(f"{OUT}/face_clusters_named_avg.tsv", "w") as f:
    for nm, members in order:
        for i in members:
            f.write(f"{nm}\t{len(members)}\t\t{rows[i][0]}\t{rows[i][1]}\n")
bbox = {}
with open(f"{OUT}/faces.tsv") as fh:
    for line in fh:
        p = line.rstrip("\n").split("\t")
        if len(p) == 8:
            bbox[(p[0], int(p[1]))] = [int(p[2]), int(p[3]), int(p[4]), int(p[5]), float(p[6])]
idx = {"persons": [{"label": nm, "faces": [{"p": rows[i][0], "x": b[0], "y": b[1], "w": b[2], "h": b[3], "s": b[4]}
        for i in members if (b := bbox.get((rows[i][0], rows[i][1])))]} for nm, members in order]}
json.dump(idx, open(f"{OUT}/face_index.json", "w"), separators=(",", ":"))
with open(f"{OUT}/face_persons_avg.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["label", "faces", "earliest", "latest", "sample_paths"])
    for nm, members in order:
        if len(members) < 5: break
        paths = [rows[i][0] for i in members]
        dates = [mm.group(0) for p in paths if (mm := re.search(r"\d{4}-\d{2}-\d{2}", os.path.basename(p)))]
        w.writerow([nm, len(paths), min(dates) if dates else "?", max(dates) if dates else "?", " | ".join(paths[:3])])
# review index: every auto-merged face with bbox, grouped by person and source cluster
review = {"threshold": TH, "persons": []}
for nm, entries in sorted(moved.items(), key=lambda kv: -sum(len(e["faces"]) for e in kv[1])):
    faces = []
    for e in entries:
        for i in e["faces"]:
            p, fi = rows[i][0], rows[i][1]
            b = bbox.get((p, fi))
            if b:
                faces.append({"p": p, "x": b[0], "y": b[1], "w": b[2], "h": b[3], "from": e["from"], "sim": e["sim"]})
    review["persons"].append({"label": nm, "moved_faces": faces, "clusters": [
        {"from": e["from"], "sim": e["sim"], "size": len(e["faces"])} for e in entries]})
json.dump(review, open(f"{OUT}/review_index.json", "w"), separators=(",", ":"))
json.dump(assign_log, open(f"{OUT}/assign_log.json", "w"), indent=1)
print("moved faces total:", sum(len(pp["moved_faces"]) for pp in review["persons"]))
print("top named:", [(l, len(m)) for l, m in order[:14]])
print("REBUILD DONE", f"{time.time()-t0:.0f}s", flush=True)
