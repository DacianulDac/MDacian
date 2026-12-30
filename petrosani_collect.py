"""Collect real geographic data for Petrosani without freezing Blender.

Blender: Scripting tab > Run Script. Progress: status bar, and 3D View > press N > Petrosani tab.
Command line (Python with numpy): python petrosani_collect.py
Finished downloads are kept, so running the script again resumes where it stopped.
The worker thread never touches bpy; only the timer on the main thread does."""
import json, math, os, re, struct, time, zlib, datetime, queue, threading, traceback
import http.client, urllib.request, urllib.parse, urllib.error
import numpy as np
try:
    import bpy
except ImportError:
    bpy = None

ROOT = os.environ.get("PETROSANI_PROJECT") or os.path.join(os.path.expanduser("~"), "PETROSANI_PROJECT")
FOLDERS = ["Blender", "Assets", "Textures", "Terrain", "GIS_Data/raw", "GIS_Data/processed", "LiDAR",
           "References/KartaView", "References/Mapillary", "Scripts", "Exports", "Documentation"]
def P(*a): return os.path.join(ROOT, *a)

RELATION = 10493444                      # OSM boundary relation "Municipiul Petrosani"
AREA = f"area({3600000000 + RELATION})->.a;"
LAYERS = {
    "boundary":  f"rel({RELATION});",
    "buildings": AREA + '(way["building"](area.a);relation["building"](area.a););',
    "roads":     AREA + 'way["highway"](area.a);',
    "railway":   AREA + 'way["railway"](area.a);',
    "water":     AREA + '(way["waterway"](area.a);way["natural"="water"](area.a);relation["natural"="water"](area.a););',
    "areas":     AREA + '(way["landuse"](area.a);way["leisure"](area.a);way["natural"="wood"](area.a);'
                        'relation["landuse"](area.a);relation["natural"="wood"](area.a););',
}
SERVERS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
           "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
DEM = "Copernicus_DSM_COG_10_N45_00_E023_00_DEM"
DEM_URL = f"https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/{DEM}/{DEM}.tif"
# Way counts read from Overpass on 2026-12-23, used as a sanity check
BASELINE = {"buildings": 5913, "roads": 2127, "railway": 127}

# ---------- Progress and networking (no bpy here) ----------
STAGES = ["OSM boundary", "Buildings", "Roads", "Railway", "Waterways", "Land use",
          "Copernicus elevation", "KartaView", "Mapillary", "Processing"]
KARTAVIEW_URL = "https://api.kartaview.org/2.0/photo/?"
MAPILLARY_URL = "https://graph.mapillary.com/images?"
BACKOFF = 5          # seconds; grows with each retry

class Cancelled(Exception):
    pass

class Failed(Exception):
    pass

def clean(text):
    return re.sub(r"access_token=[^&\s']+", "access_token=***", str(text))

class Reporter:
    """Thread-safe: the worker only puts messages on a queue."""
    def __init__(self):
        self.q, self.cancel = queue.Queue(), threading.Event()
    def stage(self, name, state, detail="", fraction=None):
        self.q.put(("stage", name, state, clean(detail), fraction))
    def log(self, text):
        self.q.put(("log", clean(text)))
    def check(self):
        if self.cancel.is_set(): raise Cancelled()
    def sleep(self, seconds):
        if self.cancel.wait(seconds): raise Cancelled()

def save(path, body):
    with open(path + ".part", "wb") as f:
        f.write(body)
    os.replace(path + ".part", path)

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def dump(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

def open_url(url, data=None, timeout=30, headers=None):
    h = {"User-Agent": "PetrosaniMapProject/0.3", **(headers or {})}
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout)

def read_all(response, rep, on_bytes=None, limit_seconds=600):
    """Read in chunks so that Cancel works and a trickling server cannot hang the job."""
    total = int(response.headers.get("Content-Length") or 0)
    chunks, got, start = [], 0, time.monotonic()
    while True:
        rep.check()
        chunk = response.read1(65536)
        if not chunk: break
        chunks.append(chunk); got += len(chunk)
        if on_bytes: on_bytes(got, total)
        if time.monotonic() - start > limit_seconds: raise Failed("download too slow")
    if total and got < total: raise Failed(f"connection cut off at {got} of {total} bytes")
    return b"".join(chunks)

def fetch(url, rep, tries=3, timeout=30):
    """Small requests (photo services). 4xx errors other than 429 are not retried."""
    for attempt in range(tries):
        rep.check()
        try:
            with open_url(url, timeout=timeout) as r:
                return read_all(r, rep, limit_seconds=120)
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code != 429 or attempt == tries - 1: raise
        except (OSError, http.client.HTTPException, Failed):
            if attempt == tries - 1: raise
        rep.sleep(BACKOFF * (attempt + 1))

def overpass(stage, name, body, rep, tries=6):
    path = P("GIS_Data/raw", name + ".json")
    if os.path.exists(path):
        try:
            js = load_json(path)
            js["elements"]
            rep.stage(stage, "done", f"cached, {len(js['elements'])} elements", 1.0)
            return js
        except (ValueError, KeyError):
            rep.log(f"{name}: saved file is damaged, downloading again")
    data = urllib.parse.urlencode({"data": f"[out:json][timeout:90];{body}out body geom;"}).encode()
    error = ""
    for attempt in range(tries):
        rep.check()
        server = SERVERS[attempt % len(SERVERS)]
        host = urllib.parse.urlparse(server).netloc
        note = f"attempt {attempt+1}/{tries}, {host}"
        rep.stage(stage, "running", note + ": waiting for server")
        try:
            with open_url(server, data, timeout=100) as r:
                raw = read_all(r, rep, lambda got, total: rep.stage(
                    stage, "running", f"{note}: {got/1e6:.1f} MB received", got/total if total else None))
            js = json.loads(raw)
            if "remark" in js: raise Failed(js["remark"])
            if not js["elements"] and name in ("boundary", "buildings", "roads"): raise Failed("empty result")
            save(path, raw)
            rep.stage(stage, "done", f"{len(js['elements'])} elements, {len(raw)/1e6:.1f} MB", 1.0)
            return js
        except Cancelled:
            raise
        except Exception as e:
            error = str(e)[:200]
            rep.log(f"{stage}: {host} failed ({error})")
            if attempt < tries - 1:
                wait = BACKOFF * (attempt + 1)
                rep.stage(stage, "running", f"{note} failed; retrying in {wait} s")
                rep.sleep(wait)
    raise Failed(f"no server delivered it after {tries} attempts. Last error: {error}")

# ---------- Elevation download with byte-range resume ----------
def download_dem(rep, tries=5):
    stage, path = "Copernicus elevation", P("Terrain", DEM + ".tif")
    part = path + ".part"
    if os.path.exists(path): return path
    error = ""
    for attempt in range(tries):
        rep.check()
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            rep.stage(stage, "running", f"attempt {attempt+1}/{tries}: connecting")
            with open_url(DEM_URL, headers={"Range": f"bytes={have}-"} if have else None, timeout=30) as r:
                if r.status != 206: have = 0          # server sent the whole file
                length = int(r.headers.get("Content-Length") or 0)
                total, got = have + length if length else 0, have
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        rep.check()
                        chunk = r.read1(65536)
                        if not chunk: break
                        f.write(chunk); got += len(chunk)
                        rep.stage(stage, "running", f"{got/1e6:.1f} of {total/1e6:.1f} MB" if total else f"{got/1e6:.1f} MB",
                                  got/total if total else None)
            if total and got < total: raise Failed(f"connection cut off at {got} of {total} bytes")
            os.replace(part, path)
            return path
        except Cancelled:
            raise
        except Exception as e:
            error = str(e)[:200]
            if isinstance(e, urllib.error.HTTPError) and e.code == 416: os.remove(part)
            rep.log(f"{stage}: {error}")
            if attempt < tries - 1: rep.sleep(BACKOFF * (attempt + 1))
    raise Failed(f"elevation download failed after {tries} attempts: {error}. The partial file is kept.")

# ---------- GeoJSON (WGS84 lon/lat, values unchanged from OSM) ----------
def line(geom): return [[p["lon"], p["lat"]] for p in geom if p]

def join_rings(segments):
    rings, open_count, segs = [], 0, [s for s in segments if len(s) > 1]
    while segs:
        ring = segs.pop()
        while ring[0] != ring[-1]:
            for i, s in enumerate(segs):
                if ring[-1] == s[0]:    ring = ring + s[1:]
                elif ring[-1] == s[-1]: ring = ring + s[::-1][1:]
                else: continue
                segs.pop(i); break
            else:
                break
        if ring[0] == ring[-1] and len(ring) >= 4: rings.append(ring)
        else: open_count += 1
    return rings, open_count

def inside(pt, ring):
    x, y, hit = pt[0], pt[1], False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit

def features(elements, polygons):
    out, broken = [], 0
    for e in elements:
        tags = e.get("tags", {})
        base = {"type": "Feature", "id": f"{e['type']}/{e['id']}", "properties": tags}
        if e["type"] == "way":
            c = line(e.get("geometry", []))
            if len(c) < 2: broken += 1; continue
            closed = len(c) >= 4 and c[0] == c[-1]
            if polygons == "buildings" and not closed: broken += 1; continue
            poly = closed and (polygons == "buildings" or (polygons and "highway" not in tags and "waterway" not in tags))
            base["geometry"] = {"type": "Polygon", "coordinates": [c]} if poly else {"type": "LineString", "coordinates": c}
            out.append(base)
        elif e["type"] == "relation":
            members = [m for m in e.get("members", []) if m["type"] == "way" and m.get("geometry")]
            outers, b1 = join_rings([line(m["geometry"]) for m in members if m.get("role") != "inner"])
            inners, b2 = join_rings([line(m["geometry"]) for m in members if m.get("role") == "inner"])
            broken += b1 + b2
            if not outers: broken += 1; continue
            base["geometry"] = {"type": "MultiPolygon",
                "coordinates": [[o] + [i for i in inners if inside(i[0], o)] for o in outers]}
            out.append(base)
    return out, broken

def points(f):
    g = f["geometry"]; c = g["coordinates"]
    if g["type"] == "LineString": return c
    if g["type"] == "Polygon": return [p for r in c for p in r]
    return [p for poly in c for r in poly for p in r]

def km(f):
    if f["geometry"]["type"] != "LineString": return 0.0
    c = f["geometry"]["coordinates"]
    return sum(math.hypot((b[0]-a[0]) * 111.32 * math.cos(math.radians(a[1])), (b[1]-a[1]) * 111.13)
               for a, b in zip(c, c[1:]))

# ---------- Elevation: minimal GeoTIFF reader (tiled, deflate, float32) ----------
def read_geotiff(path):
    with open(path, "rb") as f: buf = f.read()
    e = "<" if buf[:2] == b"II" else ">"
    size = {1: 1, 2: 1, 3: 2, 4: 4, 12: 8}; code = {3: "H", 4: "I", 12: "d"}
    ifd = struct.unpack(e + "I", buf[4:8])[0]
    tags = {}
    for i in range(struct.unpack(e + "H", buf[ifd:ifd+2])[0]):
        o = ifd + 2 + 12 * i
        tag, typ, n = struct.unpack(e + "HHI", buf[o:o+8])
        if typ not in code: continue
        total = size[typ] * n
        at = o + 8 if total <= 4 else struct.unpack(e + "I", buf[o+8:o+12])[0]
        tags[tag] = struct.unpack(e + code[typ] * n, buf[at:at+total])
    w, h, tw, th = tags[256][0], tags[257][0], tags[322][0], tags[323][0]
    comp, pred = tags[259][0], tags.get(317, (1,))[0]
    if tags[258][0] != 32 or comp not in (1, 8, 32946) or pred not in (1, 3):
        raise ValueError(f"Unsupported GeoTIFF (compression {comp}, predictor {pred})")
    img = np.zeros((h, w), np.float32)
    across = (w + tw - 1) // tw
    for i, (off, n) in enumerate(zip(tags[324], tags[325])):
        raw = buf[off:off+n]
        if comp != 1: raw = zlib.decompress(raw)
        if pred == 3:
            b = np.cumsum(np.frombuffer(raw, np.uint8).reshape(th, tw * 4), axis=1, dtype=np.uint8)
            tile = b.reshape(th, 4, tw).transpose(0, 2, 1).reshape(th, tw * 4).copy().view(">f4")
        else:
            tile = np.frombuffer(raw, e + "f4").reshape(th, tw)
        y, x = (i // across) * th, (i % across) * tw
        img[y:y+th, x:x+tw] = tile[:h-y, :w-x]
    keys = tags.get(34735, ())
    area = any(keys[k] == 1025 and keys[k+3] == 1 for k in range(4, len(keys) - 3, 4))
    sx, sy = tags[33550][0], tags[33550][1]
    i0, j0, _, x0, y0 = tags[33922][:5]
    half = 0.5 if area else 0.0
    return img, x0 + (half - i0) * sx, y0 - (half - j0) * sy, sx, sy   # centre of pixel (0,0)

def crop_dem(path, bbox, margin=0.01):
    try:
        img, lon0, lat0, dx, dy = read_geotiff(path)
    except Exception as e:
        os.replace(path, path + ".bad")
        raise Failed(f"elevation file could not be read ({e}). Run again to download it afresh.")
    w, s, e, n = bbox
    c0 = max(0, int((w - margin - lon0) / dx)); c1 = min(img.shape[1], int((e + margin - lon0) / dx) + 2)
    r0 = max(0, int((lat0 - n - margin) / dy)); r1 = min(img.shape[0], int((lat0 - s + margin) / dy) + 2)
    z = img[r0:r1, c0:c1].astype("<f4")
    save(P("GIS_Data/processed", "dem.bin"), z.tobytes())
    meta = {"rows": z.shape[0], "cols": z.shape[1], "lon0": lon0 + c0*dx, "lat0": lat0 - r0*dy,
            "dlon": dx, "dlat": dy, "source": "Copernicus DEM GLO-30 (surface model, EGM2008)"}
    dump(P("GIS_Data/processed", "dem.json"), meta)
    return z, meta

def cells(buildings):
    seen = set()
    for f in buildings:
        lon, lat = points(f)[0]
        seen.add((int(lat // 0.006), int(lon // 0.0085)))
    return sorted(seen)

# ---------- Street-level references (optional, cached per map cell) ----------
def cell_cache(folder, grid, stage, rep, query):
    """Run query(i, j) once per cell. Stops after 5 failures in a row. Returns (items, note)."""
    os.makedirs(P(folder, "cells"), exist_ok=True)
    items, failed, in_row = {}, 0, 0
    for k, (i, j) in enumerate(grid):
        rep.check()
        rep.stage(stage, "running", f"area {k+1} of {len(grid)}, {len(items)} photos", k/len(grid))
        path = P(folder, "cells", f"{i}_{j}.json")
        try:
            if os.path.exists(path):
                found = load_json(path)
            else:
                found = query(i, j)
                dump(path, found)
            in_row = 0
        except Cancelled:
            raise
        except Exception as e:
            failed += 1; in_row += 1
            rep.log(f"{stage}: area {k+1} failed ({str(e)[:150]})")
            if in_row >= 5:
                return list(items.values()), f"stopped after 5 failures in a row at area {k+1} of {len(grid)}"
            continue
        items.update({p["id"]: p for p in found})
    note = f"{failed} areas failed; run again to retry them" if failed else "ok"
    return list(items.values()), note

def kartaview(grid, rep, max_thumbs=200):
    stage = "KartaView"
    def query(i, j):
        found = []
        for page in range(1, 11):
            q = urllib.parse.urlencode({"lat": (i+.5)*0.006, "lng": (j+.5)*0.0085, "radius": 500,
                                        "itemsPerPage": 100, "page": page})
            res = json.loads(fetch(KARTAVIEW_URL + q, rep))["result"]
            found += [{"id": p["id"], "lat": float(p["lat"]), "lon": float(p["lng"]), "heading": p.get("heading"),
                       "date": p.get("shotDate"), "thumb": p.get("imageThUrl") or p.get("fileurlTh")}
                      for p in res.get("data") or []]
            if not res.get("hasMoreData"): return found
        rep.log(f"KartaView: cell {i},{j} has more than 10 pages; the rest were not indexed")
        return found
    items, note = cell_cache("References/KartaView", grid, stage, rep, query)
    dump(P("References/KartaView", "index.json"), items)
    step = max(1, len(items) // max_thumbs)
    chosen, errors, in_row = items[::step][:max_thumbs], 0, 0
    for k, p in enumerate(chosen):
        rep.check()
        rep.stage(stage, "running", f"thumbnail {k+1} of {len(chosen)}", k/len(chosen))
        path = P("References/KartaView", f"{p['id']}.jpg")
        if not p["thumb"] or os.path.exists(path): continue
        try:
            save(path, fetch(p["thumb"], rep, tries=2, timeout=20)); in_row = 0
        except Cancelled:
            raise
        except Exception as e:
            errors += 1; in_row += 1
            rep.log(f"KartaView thumbnail: {str(e)[:150]}")
            if in_row >= 5: break
    if errors: note += f"; {errors} thumbnails failed"
    return len(items), note

def mapillary(grid, rep):
    token = os.environ.get("MAPILLARY_TOKEN", "")
    tf = P("Documentation", "mapillary_token.txt")
    if not token and os.path.exists(tf):
        with open(tf, encoding="utf-8-sig") as f: token = f.read().strip()
    if not token: return None, "skipped: no access token"
    def query(i, j):
        q = urllib.parse.urlencode({"access_token": token, "limit": 2000,
            "bbox": f"{j*0.0085},{i*0.006},{(j+1)*0.0085},{(i+1)*0.006}",
            "fields": "id,captured_at,compass_angle,computed_geometry,thumb_1024_url"})
        found = json.loads(fetch(MAPILLARY_URL + q, rep))["data"]
        if len(found) >= 2000: rep.log(f"Mapillary: cell {i},{j} hit the 2000 photo limit")
        return found
    items, note = cell_cache("References/Mapillary", grid, "Mapillary", rep, query)
    dump(P("References/Mapillary", "index.json"), items)
    return len(items), note

# ---------- The job (runs in the worker thread) ----------
def collect(rep):
    for d in FOLDERS: os.makedirs(P(*d.split("/")), exist_ok=True)
    keys = dict(zip(LAYERS, STAGES))          # boundary, buildings, roads, railway, water, areas
    raw, problems = {}, []
    for name, q in LAYERS.items():
        try:
            raw[name] = overpass(keys[name], name, q, rep)
        except Failed as e:
            rep.stage(keys[name], "failed", str(e)); problems.append(keys[name])
    dem_path = None
    try:
        dem_path = download_dem(rep)
        rep.stage("Copernicus elevation", "done", f"{os.path.getsize(dem_path)/1e6:.1f} MB on disk", 1.0)
    except Failed as e:
        rep.stage("Copernicus elevation", "failed", str(e)); problems.append("Copernicus elevation")
    if problems:
        raise Failed("Required data is missing: " + ", ".join(problems) + ". Run the script again to resume.")
    rep.stage("Processing", "running", "converting to GeoJSON")
    data, broken, counts = {}, {}, {}
    for name, js in raw.items():
        mode = "buildings" if name == "buildings" else name in ("water", "areas", "boundary")
        data[name], broken[name] = features(js["elements"], mode)
        counts[name] = len(data[name])
        rep.check()
        dump(P("GIS_Data/processed", name + ".geojson"),
             {"type": "FeatureCollection", "attribution": "(c) OpenStreetMap contributors, ODbL", "features": data[name]})
    if not data["buildings"] or not data["boundary"]:
        raise SystemExit("Buildings or boundary are empty; check GIS_Data/raw.")
    every = [p for n in ("buildings", "roads", "railway", "boundary") for f in data[n] for p in points(f)]
    lons, lats = [p[0] for p in every], [p[1] for p in every]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    origin_path = P("GIS_Data/processed", "origin.json")
    if not os.path.exists(origin_path):          # fixed once, so later phases stay aligned
        first = [points(f)[0] for f in data["buildings"]]
        dump(origin_path, {"lon": float(np.median([p[0] for p in first])), "lat": float(np.median([p[1] for p in first])),
                           "note": "median building position; 1 Blender unit = 1 m; +X east, +Y north"})
    rep.stage("Processing", "running", "cropping elevation", 0.5)
    z, meta = crop_dem(dem_path, bbox)
    covered = (meta["lon0"] <= bbox[0] and meta["lon0"] + meta["dlon"]*(meta["cols"]-1) >= bbox[2]
               and meta["lat0"] >= bbox[3] and meta["lat0"] - meta["dlat"]*(meta["rows"]-1) <= bbox[1])
    valid = np.isfinite(z) & (z > -100) & (z < 3000)

    grid = cells(data["buildings"])
    refs = {}
    for stage, func in (("KartaView", kartaview), ("Mapillary", mapillary)):
        try:
            refs[stage] = func(grid, rep)
            count, note = refs[stage]
            state = "skipped" if count is None else "done" if note == "ok" else "warning"
            rep.stage(stage, state, note if count is None else f"{count} photos; {note}", 1.0)
        except Cancelled:
            raise
        except Exception as e:                    # optional data must not stop the run
            refs[stage] = (None, f"failed: {str(e)[:150]}")
            rep.stage(stage, "warning", refs[stage][1])
    (kv, kv_note), (mp, mp_note) = refs["KartaView"], refs["Mapillary"]
    rep.stage("Processing", "running", "writing report", 0.9)
    b = data["buildings"]
    has = lambda k: sum(1 for f in b if k in f["properties"])
    checks = {
        "elevation covers all features": bool(covered),
        "elevation values plausible": bool(valid.all()),
        "no duplicate buildings": len({f["id"] for f in b}) == len(b),
        "coordinates near Petrosani": 23.0 < bbox[0] and bbox[2] < 23.9 and 45.1 < bbox[1] and bbox[3] < 45.8,
    }
    for n, base in BASELINE.items():
        ways = sum(1 for f in data[n] if f["id"].startswith("way/"))
        checks[f"{n} ways within 10% of baseline ({ways} vs {base})"] = abs(ways - base) <= 0.1 * base
    lidar = os.listdir(P("LiDAR"))
    lines = ["# Petrosani data collection report", f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}", "",
        "## Features", *[f"- {n}: {c} (unusable geometries skipped: {broken[n]})" for n, c in counts.items()],
        f"- buildings with height tag: {has('height')}", f"- buildings with building:levels tag: {has('building:levels')}",
        f"- road length: {sum(map(km, data['roads'])):.1f} km", f"- railway length: {sum(map(km, data['railway'])):.1f} km",
        "", "## Elevation", f"- source: {meta['source']}", f"- grid: {meta['cols']} x {meta['rows']} samples",
        f"- range: {z[valid].min():.0f} to {z[valid].max():.0f} m" if valid.any() else "- no valid samples",
        f"- 1 m LiDAR files in LiDAR/: {len(lidar)} (not processed by this script)",
        "", "## Street references", f"- KartaView photos indexed: {kv} ({kv_note})", f"- Mapillary photos indexed: {mp} ({mp_note})",
        "", "## Checks", *[f"- {'PASS' if v else 'FAIL'}: {k}" for k, v in checks.items()],
        "", f"Bounding box (W,S,E,N): {bbox}", "CRS: WGS84 (EPSG:4326). Blender uses a local east/north frame."]
    save(P("Documentation", "collection_report.md"), "\n".join(lines).encode("utf-8"))
    for l in lines: rep.log(l)
    bad = [k for k, v in checks.items() if not v]
    rep.stage("Processing", "warning" if bad else "done",
              f"{len(bad)} checks FAILED; see collection_report.md" if bad else "all checks passed", 1.0)

def run_job(rep):
    """Thread entry point: every outcome ends in exactly one 'end' message."""
    try:
        collect(rep)
        rep.q.put(("end", "done", "Finished. See Documentation/collection_report.md"))
    except Cancelled:
        rep.q.put(("end", "cancelled", "Cancelled. Finished downloads are kept."))
    except Failed as e:
        rep.q.put(("end", "failed", str(e)))
    except Exception as e:
        rep.log(traceback.format_exc())
        rep.q.put(("end", "failed", f"{type(e).__name__}: {e}"))

# ---------- Main thread: state, console, Blender interface ----------
class Job:
    def __init__(self):
        self.rep = Reporter()
        self.stages = {s: ["waiting", "", 0.0] for s in STAGES}
        self.current, self.started, self.stage_started = "", time.monotonic(), time.monotonic()
        self.result, self.message, self.printed = None, "", {}
        self.thread = threading.Thread(target=run_job, args=(self.rep,), daemon=True)

    def drain(self):
        """Apply queued messages. Called on the main thread only."""
        while True:
            try: m = self.rep.q.get_nowait()
            except queue.Empty: return
            if m[0] == "log":
                print(m[1])
            elif m[0] == "end":
                self.result, self.message = m[1], m[2]
                print(f"[{m[1].upper()}] {m[2]}")
            else:
                _, name, state, detail, fraction = m
                if state == "running" and self.current != name:
                    self.current, self.stage_started = name, time.monotonic()
                done = state in ("done", "warning", "skipped", "failed")
                old = self.stages[name][2]
                self.stages[name] = [state, detail, 1.0 if done else old if fraction is None else fraction]
                if done or time.monotonic() - self.printed.get(name, 0) > 3:
                    self.printed[name] = time.monotonic()
                    print(f"[{STAGES.index(name)+1}/{len(STAGES)}] {name}: {state} {detail}")

    def overall(self):
        return sum(s[2] for s in self.stages.values()) / len(STAGES)

    def summary(self):
        if self.result: return f"Petrosani {self.result}: {self.message}"
        if self.rep.cancel.is_set(): return "Petrosani: cancelling, waiting for the current request to stop"
        left = sum(1 for s in self.stages.values() if s[0] in ("waiting", "running"))
        detail = self.stages[self.current][1] if self.current else "starting"
        return (f"Petrosani {self.overall():.0%} | {self.current or 'Starting'}: {detail} "
                f"({time.monotonic()-self.stage_started:.0f} s) | {left} stages left")

KEY = "petrosani_job"

def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in ("VIEW_3D", "STATUSBAR"): area.tag_redraw()

def status(text):
    for ws in bpy.data.workspaces:
        ws.status_text_set(text)

def poll():
    """bpy.app.timers callback: returns the next delay, or None to stop."""
    job = bpy.app.driver_namespace.get(KEY)
    if job is None: return None
    try:
        job.drain()
        if not job.result and not job.thread.is_alive() and job.rep.q.empty():
            job.result, job.message = "failed", "worker stopped unexpectedly; see the console"
        status(job.summary())
        redraw()
        if job.result:
            if job.result == "failed": popup(job.message)
            bpy.app.timers.register(lambda: status(None), first_interval=15)
            return None
    except Exception:
        traceback.print_exc()            # a drawing problem must not stop progress updates
        if job.result: return None
    return 0.25

def popup(message):
    def draw(menu, context):
        for i in range(0, len(message), 90): menu.layout.label(text=message[i:i+90])
    try:
        wm = bpy.context.window_manager
        with bpy.context.temp_override(window=wm.windows[0]):
            wm.popup_menu(draw, title="Petrosani collection failed", icon="ERROR")
    except Exception:
        pass                              # the panel and console still show the message

def start():
    job = bpy.app.driver_namespace.get(KEY)
    if job and job.thread.is_alive():
        print("A collection is already running (or still stopping). Wait for it to finish.")
        return job
    job = bpy.app.driver_namespace[KEY] = Job()
    job.thread.start()
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll, first_interval=0.1, persistent=True)
    return job

def register_ui():
    class PETROSANI_OT_start(bpy.types.Operator):
        bl_idname = "petrosani.start"; bl_label = "Start / resume"
        def execute(self, context):
            start(); return {"FINISHED"}

    class PETROSANI_OT_cancel(bpy.types.Operator):
        bl_idname = "petrosani.cancel"; bl_label = "Cancel"
        def execute(self, context):
            job = bpy.app.driver_namespace.get(KEY)
            if job:
                job.rep.cancel.set()
                self.report({"INFO"}, "Cancelling; a request in progress may take a while to stop")
            return {"FINISHED"}

    class PETROSANI_PT_progress(bpy.types.Panel):
        bl_label = "Data collection"; bl_category = "Petrosani"
        bl_space_type = "VIEW_3D"; bl_region_type = "UI"
        def draw(self, context):
            layout, job = self.layout, bpy.app.driver_namespace.get(KEY)
            if job is None:
                layout.operator("petrosani.start"); return
            if hasattr(layout, "progress"):
                layout.progress(factor=job.overall(), text=f"{job.overall():.0%}")
            else:
                layout.label(text=f"Overall: {job.overall():.0%}")
            icons = {"waiting": "RADIOBUT_OFF", "running": "SORTTIME", "done": "CHECKMARK",
                     "warning": "ERROR", "failed": "CANCEL", "skipped": "REMOVE"}
            for name, (state, detail, _) in job.stages.items():
                box = layout.column(align=True)
                box.label(text=f"{name}: {state}", icon=icons[state])
                if state in ("running", "warning", "failed"):
                    for i in range(0, min(len(detail), 135), 45): box.label(text=detail[i:i+45])
            if job.result:
                for i in range(0, min(len(job.message), 180), 45): layout.label(text=job.message[i:i+45])
                layout.operator("petrosani.start")
            else:
                layout.operator("petrosani.cancel")

    for cls in (PETROSANI_OT_start, PETROSANI_OT_cancel, PETROSANI_PT_progress):
        old = getattr(bpy.types, cls.__name__, None)     # running the script twice is safe
        if old: bpy.utils.unregister_class(old)
        bpy.utils.register_class(cls)

def main():
    if bpy and not bpy.app.background:
        register_ui()
        start()
        return
    job = Job(); job.thread.start()          # no interface: wait and print
    try:
        while job.thread.is_alive():
            job.thread.join(0.2); job.drain()
    except KeyboardInterrupt:
        job.rep.cancel.set(); job.thread.join()
    job.drain()
    return job

if __name__ == "__main__":
    main()
