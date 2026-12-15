"""List / extract members of a remote zip via HTTP range requests. Usage: remote_zip.py URL [member DEST]"""
import io, sys, zipfile, urllib.request

class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
            self.url = r.geturl()
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]; return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        import time
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=300) as r: data = r.read()
                break
            except Exception as e:
                print(f"retry {attempt + 1} after {e}", file=sys.stderr, flush=True); time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError("range request failed 8 times")
        self.pos += len(data); return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

f = io.BufferedReader(HttpFile(sys.argv[1]), buffer_size=16 << 20)
z = zipfile.ZipFile(f)
if len(sys.argv) == 2:
    for i in z.infolist(): print(f"{i.file_size/1e6:10.1f} MB  {i.compress_size/1e6:10.1f} MB  {i.filename}")
elif sys.argv[2].endswith("/"):  # every file under a prefix into the directory argv[3], keeping the relative paths
    import os
    for i in z.infolist():
        if i.filename.startswith(sys.argv[2]) and not i.is_dir() and "__MACOSX" not in i.filename and i.file_size < 50e6:
            dst = os.path.join(sys.argv[3], i.filename[len(sys.argv[2]):]); os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            with z.open(i) as src, open(dst, "wb") as out: out.write(src.read())
            print("extracted", i.filename)
else:
    with z.open(sys.argv[2]) as src, open(sys.argv[3], "wb") as dst:
        while chunk := src.read(1 << 22): dst.write(chunk)
    print("extracted", sys.argv[2])
