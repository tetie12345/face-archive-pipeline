#!/usr/bin/env python3
"""Same as 02_face_scan_jpg.py but for Canon RAW files (.CR2/.CRW), decoded
with rawpy. Appends to the same faces.tsv so everything clusters together.
NOTE: RAW files are typically `.CR2` UPPERCASE — always lower() extensions.

Usage: python3 03_face_scan_raw.py [workers=10]
"""
import os, sys, time, base64
import numpy as np
from multiprocessing import Pool

BASE = os.environ.get("FACE_BASE", "/run/media/FlorisTabak/Seagate Expansion Drive")
OUT = os.environ.get("FACE_OUT", os.path.expanduser("~/face-data"))
FACES_TSV = os.path.join(OUT, "faces.tsv")
LOG = os.path.join(OUT, "face_scan_log.txt")
EXTS = ('.cr2', '.crw')
MINFACE = 40

app = None
def init_worker():
    global app
    import onnxruntime
    if not getattr(onnxruntime.InferenceSession.__init__, "_threadcapped", False):
        _orig_init = onnxruntime.InferenceSession.__init__
        def _init(self, *a, **kw):
            so = kw.get("sess_options") or onnxruntime.SessionOptions()
            so.intra_op_num_threads = 2
            kw["sess_options"] = so
            return _orig_init(self, *a, **kw)
        _init._threadcapped = True
        onnxruntime.InferenceSession.__init__ = _init
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=os.path.join(OUT, "insightface_home"),
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with open(LOG, "a") as f: f.write(line + "\n")
    print(line, flush=True)

def process(path):
    try:
        import rawpy, cv2
        with rawpy.imread(path) as raw:
            img = raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        faces = app.get(img)
        lines = []
        for i, f in enumerate(faces):
            x, y, fw, fh = f.bbox
            if fw < MINFACE or fh < MINFACE:
                continue
            emb = f.normed_embedding.astype(np.float32)
            b = base64.b64encode(emb.tobytes()).decode()
            lines.append(f"{path}\t{i}\t{int(x)}\t{int(y)}\t{int(fw)}\t{int(fh)}\t{f.det_score:.3f}\t{b}\n")
        return "".join(lines)
    except Exception as e:
        return f"{path}\tERR:{type(e).__name__}:{e}\n"

def collect_paths():
    paths = []
    for root, dirs, fs in os.walk(BASE):
        for fn in fs:
            if fn.lower().endswith(EXTS) and not fn.startswith('._'):
                paths.append(os.path.join(root, fn))
    return paths

def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    os.makedirs(OUT, exist_ok=True)
    paths = collect_paths()
    done = set()
    if os.path.exists(FACES_TSV):
        with open(FACES_TSV) as f:
            for line in f:
                done.add(line.split('\t', 1)[0])
    need = [p for p in paths if p not in done]
    log(f"scan(RAW): {len(paths)} raw files total, {len(done)} done, {len(need)} to scan")
    if not need: return
    t0 = time.time(); n = 0
    with open(FACES_TSV, "a") as out, Pool(workers, initializer=init_worker) as pool:
        for res in pool.imap_unordered(process, need, chunksize=4):
            out.write(res); n += 1
            if n % 200 == 0:
                out.flush()
                rate = n / (time.time() - t0)
                left = (len(need) - n) / max(rate, 0.1) / 60
                log(f"scanned {n}/{len(need)} ({time.time()-t0:.0f}s, {rate:.1f}/s, ~{left:.0f} min left)")
    log(f"scan(RAW) DONE in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
