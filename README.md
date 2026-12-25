# Face Archive Pipeline

Sort a messy multi-decade family photo/video archive, find every face in it,
cluster the faces by person, name the persons, and browse the result in a
local web viewer — entirely offline, on your own machine, using open
InsightFace models (buffalo_l).

Built (and battle-tested) on one real archive: **~62,000 photos + ~1,500
Canon RAW (.CR2) files → 103,386 faces → ~30 named persons**.

> ⚠️ **The code in this repo is AI-generated.** See
> [AI-DISCLAIMER.md](AI-DISCLAIMER.md) before using it.

---

## The pipeline

```
messy drive ──► 01_sort_media ──► sorted tree (YYYY/MM folders, deduped copies)
                    │
                    ▼
        02_face_scan_jpg / 03_face_scan_raw        (InsightFace buffalo_l, CPU)
                    │
                    ▼
                faces.tsv  (path · bbox · 512-d embedding, resumable)
                    │
                    ▼
        04_cluster_and_name.py <sim-threshold>     (single-link → avg-link split
                    │                               → apply names.csv → NN auto-merge)
                    ▼
        face_clusters_named_avg.tsv + face_index.json + review_index.json
                    │
                    ▼
        06_serve_viewer.py  ──►  http://127.0.0.1:8765
                                 /  = browse by person
                                 /review.html = audit the auto-merges
```

## Install

Python 3.11+ (developed on 3.14) with:

```bash
pip install -r requirements.txt
```

You also need **ffprobe** (part of ffmpeg) on your PATH for video dates.
InsightFace downloads the buffalo_l model pack (~300 MB) on first run into
`$FACE_OUT/insightface_home`.

Everything runs on CPU. Reference machine: Ryzen 9 / 16 cores → **~8.5
photos/s** for JPEGs (~2h15m for 62k photos), **~1.3/s** for RAWs (rawpy
decode dominates).

## Usage

All scripts take their paths from `FACE_BASE` (the sorted photo tree) and
`FACE_OUT` (working dir for faces.tsv, models, viewer data). Both scripts and
viewer default to the values used for the original archive; override with env
vars:

```bash
export FACE_BASE="/path/to/sorted/photos"
export FACE_OUT="$HOME/face-data"
```

| step | command | what it does |
|---|---|---|
| sort | `python3 scripts/01_sort_media.py SRC DEST [--move]` | copies (never moves by default) every photo/video into `DEST/YYYY/MM-month/…`, deduped by SHA-256, renamed `YYYY-MM-DD_NNNNNN_<folder>_<orig>`. Undated → `Onbekend/`. Writes `sort_log.csv`. |
| scan faces | `python3 scripts/02_face_scan_jpg.py 10` | 10 CPU workers, resumable, writes `faces.tsv` |
| scan RAW | `python3 scripts/03_face_scan_raw.py 10` | same for `.CR2`/`.CRW` via rawpy |
| cluster + name | `python3 scripts/04_cluster_and_name.py 0.60` | full deterministic rebuild (see below); `names.csv` next to it maps `Person_NN → name` |
| build viewer data | `python3 scripts/05_build_viewer_index.py` | writes `face_index.json` |
| browse | `python3 scripts/06_serve_viewer.py` | http://127.0.0.1:8765 |
| audit merges | open `http://127.0.0.1:8765/review.html` | ✕ rejects a whole auto-merged cluster → `merges_rejected.json` |

### Naming people

After the first clustering, every cluster is labelled `Person_NN` (NN =
rank by face count). Put your names in `names.csv` next to
`04_cluster_and_name.py`:

```csv
Person_NN,name
Person_01,Kiki
Person_02,Roosje
```

- Same-name clusters **merge automatically** (the model fragments people
  across years/quality; humans merge them back).
- Clusters that are *not a person* (backs of heads, motion blur) can be
  deleted by adding their label to the `DELETE` set in `04_cluster_and_name.py`.

### Auto-merge tuning

`04_cluster_and_name.py <threshold>` assigns every leftover cluster to the
named person whose *nearest face* is within cosine similarity `<threshold>`
of one of its faces. Practical scale from the reference archive:

| threshold | faces auto-moved | notes |
|---|---|---|
| 0.65 | 10,652 (10%) | conservative |
| 0.60 | 13,397 (13%) | good balance |
| 0.55 | ~20,000 | aggressive — review before trusting |

**Every auto-moved face is auditable** in `review.html`: yellow box on the
face that moved, source file, similarity, and one ✕ per source cluster.
Rejections are logged to `merges_rejected.json`; re-running 04 with the
rejections present un-merges them.

## Hard-won lessons (read before tuning)

1. **Single-linkage clustering chains.** Cosine threshold 0.45 put 61% of all
   faces into one "person". Lowering the threshold makes it *worse*
   (0.38 → 81%!). The fix is two-stage: single-linkage at a high threshold
   (0.65) for macro-groups, then **average-linkage** agglomerative
   (cosine distance 0.42) to split every group > 300 faces. That produced
   visually verified, coherent people.
2. **Nearest-neighbor matching, not centroids.** The centroid of a
   multi-year person cluster sits far from every actual face (sim < 0.4!).
   Matching each candidate face against a sample of the person's real faces
   works.
3. **`.CR2` is uppercase.** Lowercase your extension filters.
4. **Zero-face photos vanish on resume.** faces.tsv only stores rows for
   photos that produced ≥1 face or an error, so a resumed scan re-does
   zero-face photos. Harmless, just slower.
5. **macOS `._*` AppleDouble files** are junk that cv2 can't read — they're
   filtered by the `._` check in the scanners.
6. **Lazy-loading kills grids.** `loading="lazy"` images in auto-height grid
   cells never load (0-height rows, never intersect the viewport). The viewer
   eagerly loads cached 1100px thumbs instead.
7. **Label formats must match.** `Person_01` (zero-padded < 100) vs
   `Person_1` silently breaks the name mapping.

## Viewer

- Left sidebar: all persons sorted by face count, with search.
- Per person: every photo they appear in, **one tile per photo** (default),
  with blue rectangles around their detected faces.
- Click for full resolution (RAWs are decoded to JPEG on first view and
  cached in `rawjpeg_cache/`).
- Thumbnails are served from a cached 1100px JPEG (~100 KB) so scrolling
  stays fast even on a USB drive.

## Privacy

This pipeline is designed for **your own archive on your own machine**: no
cloud, no upload, no telemetry — the viewer binds to 127.0.0.1 only. Face
recognition of family members is legal for personal use in most
jurisdictions, but don't point it at other people's photos without their
consent, and don't publish your `faces.tsv`/`face_index.json` (they contain
biometric embeddings and your folder structure).

## Data produced

| file | contents |
|---|---|
| `faces.tsv` | one row per detected face: path, bbox, score, base64 512-d embedding (~300 MB for 100k faces) |
| `face_clusters_named_avg.tsv` | final clusters: `label  size  score  path  face_index` |
| `face_index.json` | viewer data (labels + faces + bboxes) |
| `review_index.json` / `assign_log.json` | every auto-merge and where it came from |
| `merges_rejected.json` | your ✕ rejections from review.html |
| `names.csv` | your person labels (the only file you must keep safe) |
