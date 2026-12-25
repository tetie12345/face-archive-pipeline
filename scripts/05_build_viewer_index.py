#!/usr/bin/env python3
"""Build face_index.json (the web viewer's data file) from the named cluster
TSV + faces.tsv. Requires 04_cluster_and_name.py to have produced
face_clusters_named_avg.tsv (label  size  score  path  faceindex rows).

Usage: python3 05_build_viewer_index.py
Env: FACE_OUT (default ~/face-data)
"""
import os, json, collections

OUT = os.environ.get("FACE_OUT", os.path.expanduser("~/face-data"))

bbox = {}
with open(f"{OUT}/faces.tsv") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == 8:
            bbox[(p[0], int(p[1]))] = [int(p[2]), int(p[3]), int(p[4]), int(p[5]), float(p[6])]

clusters = collections.defaultdict(list)
with open(f"{OUT}/face_clusters_named_avg.tsv") as f:
    for line in f:
        label, size, score, path, fi = line.rstrip("\n").split("\t")
        clusters[label].append((path, int(fi)))
order = sorted(clusters.items(), key=lambda kv: -len(kv[1]))

idx = {"persons": [{"label": nm, "faces": [{"p": p, "x": b[0], "y": b[1], "w": b[2], "h": b[3], "s": b[4]}
        for p, fi in members if (b := bbox.get((p, fi)))]} for nm, members in order]}
with open(f"{OUT}/face_index.json", "w") as f:
    json.dump(idx, f, separators=(",", ":"))
print(f"indexed {sum(len(p['faces']) for p in idx['persons'])} faces in {len(order)} persons -> {OUT}/face_index.json")
