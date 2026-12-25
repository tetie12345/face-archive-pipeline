import cv2, random, os, collections, sys
import numpy as np
random.seed(7)
OUT = "/home/FlorisTabak/.hermes/cache/scratch"
PDIR = f"{OUT}/cluster_previews"
os.makedirs(PDIR, exist_ok=True)

THRESH = sys.argv[1] if len(sys.argv) > 1 else "0.55"
NC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
PER = 10

# bbox lookup
bbox = {}
with open(f"{OUT}/faces.tsv") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == 8:
            bbox[(p[0], int(p[1]))] = tuple(int(v) for v in p[2:6])

clusters = collections.defaultdict(list)
with open(f"{OUT}/face_clusters_named_t{THRESH}.tsv") as f:
    for line in f:
        label, size, score, path, fi = line.rstrip("\n").split("\t")
        if int(size) >= 300:
            clusters[label].append((path, int(fi), float(score)))
tops = sorted(clusters.items(), key=lambda kv: -len(kv[1]))[:NC]
print("clusters:", [(l, len(m)) for l, m in tops], flush=True)

def load_img(path):
    if path.lower().endswith((".cr2", ".crw")):
        import rawpy
        with rawpy.imread(path) as raw:
            img = raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return cv2.imread(path)

for label, members in tops:
    picks = random.sample(members, min(PER, len(members)))
    tiles = []
    for path, fi, score in picks:
        bb = bbox.get((path, fi))
        if not bb: continue
        x, y, w, h = bb
        img = load_img(path)
        if img is None: continue
        H, W = img.shape[:2]
        m = int(0.35 * max(w, h))
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(W, x + w + m), min(H, y + h + m)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0: continue
        crop = cv2.resize(crop, (160, 160))
        cv2.putText(crop, os.path.basename(path)[:22], (2, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255,255,255), 1)
        tiles.append(crop)
    if not tiles: continue
    while len(tiles) % 5: tiles.append(np.zeros((160,160,3), np.uint8))
    rows = [np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)]
    sheet = np.vstack(rows)
    out = f"{PDIR}/{label}_t{THRESH}.jpg"
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", out, flush=True)
print("PREVIEWS DONE", flush=True)
