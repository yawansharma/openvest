"""Stand-alone server for the /review page only (port 8080), for when the main nav service is stopped (e.g. while the Hailo is busy with an offline job)."""
import os, sys, http.server, urllib.parse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav import review
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, ctype, body): self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); path, q = u.path, u.query; kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x)
        if path in ("/", "/review"): self.send(200, "text/html; charset=utf-8", review.PAGE.encode())
        elif path == "/comparison" or path.startswith("/comparison/"):
            name = "index.html" if path in ("/comparison", "/comparison/") else path[len("/comparison/"):]; fp = review.comparison_file(name)
            self.send(200, review.COMPARISON_TYPES.get(os.path.splitext(fp)[1], "application/octet-stream"), open(fp, "rb").read()) if fp else self.send(404, "text/plain", b"no such file")
        elif path == "/review/index": self.send(200, "application/json", review.index_json(kv.get("mode", "raw")))
        elif path == "/review/img":
            fp = review.image_path(kv.get("w", ""), kv.get("f", ""), kv.get("mode", "raw"))
            if not fp: return self.send(404, "text/plain", b"no such image")
            self.send(200, "image/jpeg", open(fp, "rb").read())
        elif path == "/review/neural":
            jp = review.neural_jpeg(kv.get("w", ""), kv.get("i", ""), kv.get("plain") == "1"); self.send(200, "image/jpeg", jp) if jp else self.send(404, "text/plain", b"no neural map")
        elif path == "/review/depth":
            fp = review.depth_tile(kv.get("w", ""), kv.get("i", ""), kv.get("m", "")); self.send(200, "image/jpeg", open(fp, "rb").read()) if fp else self.send(404, "text/plain", b"no depth map")
        elif path == "/review/gt": self.send(200 if review.set_gt(kv.get("w", ""), kv.get("i", ""), kv.get("v", "")) else 400, "text/plain", b"ok")
        elif path == "/review/mark": self.send(200 if review.set_mark(kv.get("w", ""), kv.get("i", ""), kv.get("truth", "")) else 400, "text/plain", b"ok")
        elif path == "/rec/frame":
            import re; d, c, i = kv.get("dir", ""), kv.get("cam", ""), kv.get("i", "")
            if not (re.fullmatch(r"[A-Za-z0-9_-]+", d) and c in ("left", "right") and re.fullmatch(r"\d{1,6}", i)): return self.send(400, "text/plain", b"bad")
            fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks", d, c, f"{int(i):06d}.jpg")
            self.send(200, "image/jpeg", open(fp, "rb").read()) if os.path.exists(fp) else self.send(404, "text/plain", b"no frame")
        else: self.send(404, "text/plain", b"not found")
http.server.ThreadingHTTPServer(("0.0.0.0", 8080), H).serve_forever()
