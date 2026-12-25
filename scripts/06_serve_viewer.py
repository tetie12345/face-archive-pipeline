import http.server, urllib.parse, os, io, threading, json
from http.server import ThreadingHTTPServer

SCRATCH = "/home/FlorisTabak/.hermes/cache/scratch"
BASE = "/run/media/FlorisTabak/Seagate Expansion Drive"
CACHE = os.path.join(SCRATCH, "rawjpeg_cache")
os.makedirs(CACHE, exist_ok=True)
_lock = threading.Lock()

def cr2_to_jpeg(src):
    """Decode a Canon RAW to a cached JPEG (max 2200px)."""
    import rawpy, cv2
    h = str(abs(hash(src)))
    dst = os.path.join(CACHE, h + ".jpg")
    if os.path.exists(dst):
        return dst
    with _lock:
        if os.path.exists(dst):
            return dst
        with rawpy.imread(src) as raw:
            img = raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        H, W = img.shape[:2]
        sc = 2200 / max(H, W)
        if sc < 1:
            img = cv2.resize(img, (int(W*sc), int(H*sc)))
        cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return dst

def resized(src, maxpx=1100):
    """Serve a cached downscaled JPEG for large images."""
    import cv2
    h = str(abs(hash(src))) + f"_{maxpx}"
    dst = os.path.join(CACHE, h + ".jpg")
    if os.path.exists(dst):
        return dst
    with _lock:
        if os.path.exists(dst):
            return dst
        img = cv2.imread(src)
        if img is None:
            return None
        H, W = img.shape[:2]
        sc = maxpx / max(H, W)
        if sc < 1:
            img = cv2.resize(img, (int(W*sc), int(H*sc)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dst

class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=os.path.join(SCRATCH, "faceviewer"), **kw)

    def log_message(self, *a): pass
    def do_POST(self):
        if self.path == "/reject":
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            rp = os.path.join(SCRATCH, "merges_rejected.json")
            with _lock:
                data = []
                if os.path.exists(rp):
                    with open(rp) as f: data = json.load(f)
                data.append(body)
                with open(rp, "w") as f: json.dump(data, f, indent=1)
            self.send_response(200); self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_error(404)


    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/review_index.json":
            self.send_file(os.path.join(SCRATCH, "review_index.json"))
            return
        if u.path == "/index.json":
            self.send_file(os.path.join(SCRATCH, "face_index.json"))
            return
        if u.path == "/img":
            q = urllib.parse.parse_qs(u.query)
            path = q.get("path", [""])[0]
            if not (path.startswith(BASE) and os.path.isfile(path)):
                self.send_error(404)
                return
            if path.lower().endswith((".cr2", ".crw")):
                try:
                    path = cr2_to_jpeg(path)
                except Exception:
                    self.send_error(500)
                    return
            full = "full" in q
            if not full:
                try:
                    rp = resized(path)
                    if rp:
                        path = rp
                except Exception:
                    pass
            ctype = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else \
                    "image/png" if path.endswith(".png") else \
                    "image/bmp" if path.endswith(".bmp") else "application/octet-stream"
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def send_file(self, path):
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
