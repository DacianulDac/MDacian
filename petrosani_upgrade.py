"""Petrosani upgrade, pass 1: full-resolution terrain, ground colours, road surfaces, 3D buildings.
Reads GIS_Data/processed only. Builds a NEW scene and saves a NEW file, Blender/petrosani_v2.blend
(a numbered name if it exists). Your earlier .blend files and data are not modified.
Blender is unresponsive while this runs; watch the system console for progress."""
import json, math, os, re, time, zlib
from collections import Counter
import numpy as np
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

ROOT = os.environ.get("PETROSANI_PROJECT") or os.path.join(os.path.expanduser("~"), "PETROSANI_PROJECT")
D = os.path.join(ROOT, "GIS_Data", "processed")
TEXTURE_SIZE = 4096
LEVEL = 3.0
# Road widths in metres used only where OSM has no width tag (estimates)
WIDTH = {"motorway": 11, "trunk": 9, "primary": 8, "secondary": 7, "tertiary": 6.5, "residential": 5.5,
         "unclassified": 5, "living_street": 4.5, "service": 3.5, "pedestrian": 4, "track": 2.8,
         "footway": 1.8, "path": 1.2, "cycleway": 2, "steps": 1.8}

def load(name):
    with open(os.path.join(D, name), encoding="utf-8") as f: return json.load(f)

def say(text): print(f"[upgrade] {text}", flush=True)

def num(v):
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*m?\s*$", str(v))
    return float(m.group(1)) if m else None

def ecef(lon, lat):
    a, e2 = 6378137.0, 6.69437999014e-3
    lo, la = np.radians(lon), np.radians(lat)
    n = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
    return n*np.cos(la)*np.cos(lo), n*np.cos(la)*np.sin(lo), n*(1-e2)*np.sin(la)

class Geo:
    """Same origin and projection as petrosani_import.py, so positions match the old scene."""
    def __init__(self):
        o = load("origin.json"); self.m = load("dem.json")
        self.z = np.fromfile(os.path.join(D, "dem.bin"), "<f4").reshape(self.m["rows"], self.m["cols"])
        self.o = ecef(o["lon"], o["lat"])
        self.lo, self.la = math.radians(o["lon"]), math.radians(o["lat"])
        self.z0 = 0.0; self.z0 = self.height(o["lon"], o["lat"])
    def xy(self, lon, lat):
        dx, dy, dz = (p - q for p, q in zip(ecef(np.asarray(lon), np.asarray(lat)), self.o))
        lo, la = self.lo, self.la
        return (-math.sin(lo)*dx + math.cos(lo)*dy,
                -math.sin(la)*math.cos(lo)*dx - math.sin(la)*math.sin(lo)*dy + math.cos(la)*dz)
    def height(self, lon, lat):
        """Height on the terrain triangles (not bilinear), so draped roads sit on the mesh."""
        m = self.m
        c = np.clip((np.asarray(lon) - m["lon0"]) / m["dlon"], 0, m["cols"] - 1.001)
        r = np.clip((m["lat0"] - np.asarray(lat)) / m["dlat"], 0, m["rows"] - 1.001)
        i, j = r.astype(int), c.astype(int); fr, fc = r - i, c - j
        z = self.z
        a, b, cc, d = z[i, j], z[i+1, j], z[i+1, j+1], z[i, j+1]     # NW, SW, SE, NE
        h = np.where(fr >= fc, a + fr*(b - a) + fc*(cc - b), a + fc*(d - a) + fr*(cc - d))
        return h - self.z0

def rings(f):
    g = f["geometry"]; c = g["coordinates"]
    if g["type"] == "LineString": return [c]
    if g["type"] == "Polygon": return c
    return [r for p in c for r in p]

def bare_ground(geo, features):
    """The elevation model includes roofs and tree crowns. In built-up cells, estimate the ground beneath them.
    This is a filter, not survey data."""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    def win(a, k, f): return f(sw(np.pad(a, k, mode="edge"), (2*k+1, 2*k+1)), axis=(-1, -2))
    m, Z = geo.m, geo.z.astype(float)
    pts = []
    for f in features:
        g = f["geometry"]
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            pts.extend(poly[0])
    a = np.asarray(pts, float)
    built = np.zeros(Z.shape, bool)
    r = np.clip(np.rint((m["lat0"] - a[:, 1]) / m["dlat"]).astype(int), 0, Z.shape[0]-1)
    c = np.clip(np.rint((a[:, 0] - m["lon0"]) / m["dlon"]).astype(int), 0, Z.shape[1]-1)
    built[r, c] = True
    weight = win((win(built.astype(np.float32), 4, np.sum) >= 6).astype(np.float32), 3, np.mean)
    weight = np.clip(win(weight, 3, np.mean) * 1.3, 0, 1)
    ground = np.minimum(Z, win(win(Z, 3, np.min), 3, np.max))
    for _ in range(2): ground = win(ground, 2, np.mean)
    geo.z = (Z + np.clip(ground - Z, -9.0, 1.0) * weight).astype(np.float32)
    old_z0, geo.z0 = geo.z0, 0.0
    geo.z0 = geo.height(math.degrees(geo.lo), math.degrees(geo.la))
    say(f"bare-ground filter applied (origin height changed {float(geo.z0 - old_z0):+.1f} m)")

# ---------- Materials ----------
def material(name, rgb, rough=0.9):
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True
    lin = [(c/255) ** 2.2 for c in rgb]
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*lin, 1); b.inputs["Roughness"].default_value = rough
    m.diffuse_color = (*lin, 1)
    return m

def make_object(name, verts, faces, coll, mats=(), mat_index=None):
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces)
    for m in mats: me.materials.append(m)
    if mat_index is not None: me.polygons.foreach_set("material_index", mat_index)
    me.update()
    o = bpy.data.objects.new(name, me); coll.objects.link(o)
    return o

def new_coll(name, parent):
    c = bpy.data.collections.new(name); parent.children.link(c); return c

# ---------- Ground texture from mapped land use ----------
GROUND = {"forest": (48, 76, 40), "wood": (48, 76, 40), "meadow": (122, 138, 72), "grass": (112, 138, 66),
    "farmland": (152, 138, 88), "farmyard": (138, 122, 94), "orchard": (100, 124, 60), "allotments": (108, 126, 68),
    "residential": (132, 128, 104), "industrial": (128, 122, 114), "commercial": (140, 136, 130),
    "retail": (140, 136, 130), "railway": (108, 98, 88), "quarry": (158, 134, 104), "construction": (156, 132, 100),
    "brownfield": (136, 116, 90), "cemetery": (104, 122, 88), "park": (90, 130, 60), "garden": (100, 132, 66),
    "pitch": (110, 140, 80), "reservoir": (54, 82, 102), "basin": (54, 82, 102), "water": (54, 82, 102)}
UNMAPPED = (108, 122, 72)          # neutral grass where OSM maps nothing

def kind_of(p):
    for k in ("natural", "landuse", "leisure"):
        if p.get(k) in GROUND: return p[k]
    return "water" if p.get("water") else None

class Raster:
    def __init__(self, geo):
        m = geo.m
        big = max(m["cols"], m["rows"])
        self.w = max(64, round(TEXTURE_SIZE * m["cols"] / big)); self.h = max(64, round(TEXTURE_SIZE * m["rows"] / big))
        self.lon0, self.lat0 = m["lon0"], m["lat0"]
        self.sx = (self.w - 1) / (m["dlon"] * (m["cols"] - 1)); self.sy = (self.h - 1) / (m["dlat"] * (m["rows"] - 1))
        self.img = np.empty((self.h, self.w, 3), np.uint8); self.img[:] = UNMAPPED   # row 0 = north
    def px(self, ring):
        a = np.asarray(ring, float)
        return (a[:, 0] - self.lon0) * self.sx, (self.lat0 - a[:, 1]) * self.sy
    def polygon(self, rs, colour):
        edges = []
        for r in rs:
            x, y = self.px(r)
            edges.append(np.stack([x[:-1], y[:-1], x[1:], y[1:]], 1))
        x1, y1, x2, y2 = np.concatenate(edges).T
        for row in range(max(0, math.ceil(y1.min())), min(self.h - 1, int(max(y1.max(), y2.max()))) + 1):
            hit = (y1 > row) != (y2 > row)
            xs = np.sort(x1[hit] + (row - y1[hit]) * (x2[hit] - x1[hit]) / (y2[hit] - y1[hit]))
            for a, b in zip(xs[0::2], xs[1::2]):
                i, j = max(0, math.ceil(a)), min(self.w, int(b) + 1)
                if j > i: self.img[row, i:j] = colour
    def line(self, ring, colour, radius):
        x, y = self.px(ring)
        for k in range(len(x) - 1):
            n = int(max(abs(x[k+1]-x[k]), abs(y[k+1]-y[k])) * 2) + 2
            cx = np.linspace(x[k], x[k+1], n); cy = np.linspace(y[k], y[k+1], n)
            for ox in range(-radius, radius + 1):
                for oy in range(-radius, radius + 1):
                    i = np.rint(cx).astype(int) + ox; j = np.rint(cy).astype(int) + oy
                    ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
                    self.img[j[ok], i[ok]] = colour

def ground_texture(geo, areas, water, rail):
    r = Raster(geo)
    def size(f):
        a = np.asarray(rings(f)[0]); return np.ptp(a[:, 0]) * np.ptp(a[:, 1])
    polys = [(f, kind_of(f["properties"])) for f in areas + water if f["geometry"]["type"] != "LineString"]
    for f, k in sorted([p for p in polys if p[1]], key=lambda p: -size(p[0])):   # small areas on top
        g = f["geometry"]
        for part in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            r.polygon(part, GROUND[k])
    for f in rail:
        if f["properties"].get("railway") in ("rail", "narrow_gauge") and "tunnel" not in f["properties"]:
            for ring in rings(f): r.line(ring, GROUND["railway"], 0)
    for f in water:
        p = f["properties"]
        if f["geometry"]["type"] == "LineString" and "tunnel" not in p:
            for ring in rings(f): r.line(ring, GROUND["water"], 1 if p.get("waterway") == "river" else 0)
    rng = np.random.default_rng(1)                     # colour variation only, repeatable
    fine = rng.integers(-7, 8, (r.h, r.w), np.int16)
    broad = np.repeat(np.repeat(rng.integers(-9, 10, (r.h//16+1, r.w//16+1), np.int16), 16, 0), 16, 1)[:r.h, :r.w]
    return np.clip(r.img.astype(np.int16) + (fine + broad)[..., None], 0, 255).astype(np.uint8)

def terrain_material(rgb):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new("petrosani_ground", w, h, alpha=True)
    px = np.ones((h, w, 4), np.float32); px[..., :3] = rgb[::-1] / 255.0
    img.pixels.foreach_set(px.ravel())
    os.makedirs(os.path.join(ROOT, "Textures"), exist_ok=True)
    img.filepath_raw = os.path.join(ROOT, "Textures", "petrosani_ground.png"); img.file_format = "PNG"; img.save()
    img.pack()
    m = material("Ground", UNMAPPED)
    nt = m.node_tree; t = nt.nodes.new("ShaderNodeTexImage"); t.image = img; t.extension = "EXTEND"
    nt.links.new(t.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m

def terrain(geo, mat, coll, chunk=128):
    m, rows, cols = geo.m, geo.m["rows"], geo.m["cols"]
    lon = m["lon0"] + np.arange(cols) * m["dlon"]; lat = m["lat0"] - np.arange(rows) * m["dlat"]
    L, A = np.meshgrid(lon, lat)
    x, y = geo.xy(L, A); z = geo.z - geo.z0
    for r0 in range(0, rows - 1, chunk):
        for c0 in range(0, cols - 1, chunk):
            r1, c1 = min(r0 + chunk, rows - 1), min(c0 + chunk, cols - 1)
            nr, nc = r1 - r0 + 1, c1 - c0 + 1
            sl = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            v = np.stack([x[sl], y[sl], z[sl]], -1).reshape(-1, 3)
            a = (np.arange(nr-1)[:, None] * nc + np.arange(nc-1)[None, :]).ravel()
            f = np.concatenate([np.stack([a, a+nc, a+nc+1], 1), np.stack([a, a+nc+1, a+1], 1)])
            o = make_object(f"terrain_{r0//chunk:02d}_{c0//chunk:02d}", v.tolist(), f.tolist(), coll, [mat])
            gr, gc = np.meshgrid(np.arange(r0, r1+1), np.arange(c0, c1+1), indexing="ij")
            uv = np.stack([gc / (cols-1), 1 - gr / (rows-1)], -1).reshape(-1, 2)
            o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[f.ravel()].astype(np.float32).ravel())
            o.data.polygons.foreach_set("use_smooth", np.ones(len(f), bool))

# ---------- Roads and railway as draped ribbons ----------
def ribbon(geo, ring, width, lift, verts, faces):
    a = np.asarray(ring, float)
    x, y = geo.xy(a[:, 0], a[:, 1])
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    if d[-1] < 0.5: return
    s = np.union1d(np.arange(0, d[-1], 5.0), d)
    lon, lat = np.interp(s, d, a[:, 0]), np.interp(s, d, a[:, 1])
    px, py = geo.xy(lon, lat)
    tx, ty = np.gradient(px), np.gradient(py); n = np.hypot(tx, ty); n[n == 0] = 1
    ox, oy = -ty / n * width / 2, tx / n * width / 2
    # offsets are converted back to degrees to sample terrain height at both edges
    mlon, mlat = 111320 * math.cos(geo.la), 111130
    # level cross-section: both edges share the highest ground under the road, then smoothed along it
    need = np.maximum.reduce([geo.height(lon + k*ox/mlon, lat + k*oy/mlat) for k in (-1, 0, 1)])
    z = need.copy()
    for _ in range(20):
        z[1:-1] = np.maximum(need[1:-1], (z[:-2] + 2*z[1:-1] + z[2:]) / 4)
    zl = zr = z + lift
    base = len(verts)
    for k in range(len(s)):
        verts.append((px[k]+ox[k], py[k]+oy[k], zl[k])); verts.append((px[k]-ox[k], py[k]-oy[k], zr[k]))
    faces += [(base+2*k, base+2*k+1, base+2*k+3, base+2*k+2) for k in range(len(s)-1)]
    # earth banks: where an edge stands above the ground, slope it down so no gap shows
    for sign, z_edge in ((1, zl), (-1, zr)):
        ex, ey = px + sign*ox, py + sign*oy
        elon, elat = lon + sign*ox/mlon, lat + sign*oy/mlat
        drop = np.maximum(z_edge - geo.height(elon, elat), 0.0)
        run = (0.4 + 1.3*drop) / (width/2)
        bx, by = ex + sign*ox*run, ey + sign*oy*run
        bz = np.minimum(geo.height(elon + sign*ox*run/mlon, elat + sign*oy*run/mlat) - 0.08, z_edge - 0.05)
        for k in range(len(s)-1):
            if max(drop[k], drop[k+1]) < 0.3: continue
            b0 = len(verts)
            q = [(ex[k], ey[k], z_edge[k]-0.03), (ex[k+1], ey[k+1], z_edge[k+1]-0.03),
                 (bx[k+1], by[k+1], bz[k+1]), (bx[k], by[k], bz[k])]
            verts.extend(q)
            faces.append((b0, b0+1, b0+2, b0+3) if sign < 0 else (b0+3, b0+2, b0+1, b0))

def roads(geo, features, rail, coll):
    groups, estimated = {}, 0
    for f in features:
        p = f["properties"]; k = p.get("highway", "").replace("_link", "")
        if k not in WIDTH or "tunnel" in p or f["geometry"]["type"] != "LineString": continue
        w = num(p.get("width", ""))
        if w is None: w = WIDTH[k]; estimated += 1
        g = ("footpath" if k in ("footway", "path", "steps", "cycleway", "pedestrian")
             else "dirt" if k == "track" or p.get("surface") in ("dirt", "ground", "gravel", "unpaved") else "asphalt")
        ribbon(geo, f["geometry"]["coordinates"], w, {"asphalt": .35, "dirt": .28, "footpath": .42}[g],
               *groups.setdefault(g, ([], [])))
    for f in rail:
        p = f["properties"]
        if p.get("railway") in ("rail", "narrow_gauge") and "tunnel" not in p and f["geometry"]["type"] == "LineString":
            ribbon(geo, f["geometry"]["coordinates"], 3.0, .45, *groups.setdefault("railway", ([], [])))
    colours = {"asphalt": (70, 70, 72), "dirt": (140, 116, 86), "footpath": (150, 146, 138), "railway": (84, 70, 60)}
    for g, (v, f) in groups.items():
        make_object("roads_" + g, v, f, coll, [material("Surface_" + g, colours[g])])
    return estimated

# ---------- Buildings ----------
def footprint(geo, f):
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    out = []
    for poly in polys:
        loops = []
        for k, ring in enumerate(poly):
            a = np.asarray(ring[:-1], float)
            x, y = geo.xy(a[:, 0], a[:, 1])
            pts = np.stack([x, y], 1)
            area = np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
            if (area < 0) != (k > 0): pts, a = pts[::-1], a[::-1]       # outer CCW, holes CW
            loops.append((pts, a, abs(area) / 2))
        out.append(loops)
    return out

def box(pts):
    """Smallest oriented rectangle: (area, long, short, long axis, centre)."""
    best = None
    for i in range(len(pts)):
        e = pts[(i+1) % len(pts)] - pts[i]; l = np.hypot(*e)
        if l < 0.01: continue
        u = e / l; v = np.array([-u[1], u[0]])
        a, b = pts @ u, pts @ v
        la, lb = np.ptp(a), np.ptp(b)
        if best is None or la*lb < best[0]:
            c = u * (a.max()+a.min())/2 + v * (b.max()+b.min())/2
            best = (la*lb, la, lb, u, c) if la >= lb else (la*lb, lb, la, v, c)
    return best or (0, 0, 0, np.array([1., 0]), pts.mean(0))

def estimate(p, area, long, short, neighbours, industrial, seed):
    """Guessed height for a building with no height data. Returns (metres, rule)."""
    k = p.get("building", "yes")
    if k in ("garage", "garages", "shed", "hut", "roof", "kiosk", "service", "carport") or area < 45: return 3.0, "small structure"
    if k in ("industrial", "warehouse", "hangar", "manufacture") or (industrial and area >= 250): return 7.0, "industrial"
    if k == "apartments": return 5*LEVEL, "apartments, 5 storeys"
    if k in ("church", "cathedral", "chapel"): return 11.0, "church"
    house = (3.2 if seed % 100 < 45 else 5.6), "house, 1-2 storeys"
    if k in ("house", "detached", "bungalow") or area < 220: return house
    if len(neighbours) >= 3: return float(np.median(neighbours)), "median of nearby tagged blocks"
    if area >= 300 and 9 <= short <= 22 and long >= 2*short: return 5*LEVEL, "long block shape, 5 storeys"
    return 6.5, "other large building"

def inside(pt, ring):
    x, y = pt; a = np.asarray(ring)
    x1, y1, x2, y2 = a[:-1, 0], a[:-1, 1], a[1:, 0], a[1:, 1]
    h = (y1 > y) != (y2 > y)
    return int(np.sum(x < x1[h] + (y - y1[h]) * (x2[h]-x1[h]) / (y2[h]-y1[h]))) % 2 == 1

def buildings(geo, features, areas, coll):
    items = []
    for f in features:
        parts = footprint(geo, f); pts, ll, area = max((p[0] for p in parts), key=lambda t: t[2])
        _, long, short, axis, centre = box(pts)
        p = f["properties"]; h = num(p.get("height", "")); source = "osm_height_tag"
        if h is None:
            lv = num(p.get("building:levels", ""))
            h, source = (lv*LEVEL, "from_osm_levels") if lv else (None, "estimated")
        items.append(dict(f=f, parts=parts, pts=pts, ll=ll, area=area, long=long, short=short, axis=axis,
                          c=centre, h=h or None, source=source if h else "estimated"))
    cells = {}
    for it in items:
        if it["h"] and it["area"] >= 300:
            cells.setdefault((int(it["c"][0]//150), int(it["c"][1]//150)), []).append(it)
    industrial = [r[0] for f in areas if f["properties"].get("landuse") == "industrial"
                  for r in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon"
                            else f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [])]
    walls = [material(f"Wall_{i}", c, .85) for i, c in enumerate(
        [(214, 205, 186), (222, 214, 200), (200, 178, 150), (206, 196, 166), (188, 188, 184), (216, 190, 168)])]
    roofs = [material(f"Roof_{n}", c, .7) for n, c in (("red", (164, 62, 48)), ("terracotta", (168, 96, 66)),
                                                       ("brown", (112, 72, 58)), ("grey", (128, 128, 130)))]
    sectors, stats = {}, Counter()
    for it in items:
        f, p = it["f"], it["f"]["properties"]; seed = zlib.crc32(f["id"].encode())
        h, rule = it["h"], it["source"]
        if h is None:
            cx, cy = int(it["c"][0]//150), int(it["c"][1]//150)
            near = [o["h"] for i in (-1, 0, 1) for j in (-1, 0, 1) for o in cells.get((cx+i, cy+j), [])]
            ind = any(inside(it["ll"].mean(0), r) for r in industrial)
            h, rule = estimate(p, it["area"], it["long"], it["short"], near, ind, seed)
        stats[it["source"] if it["source"] != "estimated" else "estimated: " + rule] += 1
        lls = np.concatenate([l[1] for part in it["parts"] for l in part])
        under = geo.height(lls[:, 0], lls[:, 1])
        ground = float(under.min())
        # floor near the typical ground, so uphill walls are not more than half covered
        floor = max(float(np.median(under)), float(under.max()) - 0.5*h)
        gable = (len(it["parts"]) == 1 and len(it["parts"][0]) == 1 and len(it["pts"]) <= 6
                 and it["area"] >= 0.85 * it["long"] * it["short"] and it["short"] <= 24
                 and p.get("roof:shape") != "flat" and h > 3.0 and not rule.startswith("industrial"))
        rise = min(it["short"] * 0.28, 3.2, h * 0.4) if gable else 0.0
        eave = floor + h - rise
        big = h >= 9
        wall_i = seed % 6
        roof_i = [0, 1, 0, 1, 2, 3][(seed >> 8) % 6] if gable else 3
        verts, faces, mats = [], [], []
        for part in it["parts"]:
            loops = [[Vector((x, y, 0)) for x, y in l[0]] for l in part]
            for loop in loops:
                base = len(verts); n = len(loop)
                verts += [(v.x, v.y, ground - 0.5) for v in loop] + [(v.x, v.y, eave) for v in loop]
                for i in range(n):
                    j = (i+1) % n
                    faces.append((base+i, base+j, base+n+j, base+n+i)); mats.append(0)
            if gable:
                u, c, half = it["axis"], it["c"], it["long"] / 2
                loop = loops[0]; n = len(loop)
                top = len(verts); verts += [(v.x, v.y, eave) for v in loop]
                t = [float(np.clip((np.array([v.x, v.y]) - c) @ u, -half, half)) for v in loop]
                t = [math.copysign(half, s) if abs(abs(s)-half) < 1.0 else s for s in t]
                ridge = len(verts)
                verts += [(c[0]+u[0]*s, c[1]+u[1]*s, eave+rise) for s in t]
                for i in range(n):
                    j = (i+1) % n
                    if abs(t[i]-t[j]) < 0.5:          # gable end wall
                        faces.append((top+i, top+j, ridge+i)); mats.append(0)
                    else:
                        faces.append((top+i, top+j, ridge+j, ridge+i)); mats.append(1)
            else:
                flat = [v for l in loops for v in l]; base = len(verts)
                verts += [(v.x, v.y, eave) for v in flat]
                for tri in tessellate_polygon(loops):
                    a, b, c = (flat[i] for i in tri)
                    faces.append(tuple(base+i for i in (tri if (b-a).cross(c-a).z >= 0 else tri[::-1]))); mats.append(1)
        key = (int(it["c"][0]//1000), int(it["c"][1]//1000))
        if key not in sectors: sectors[key] = new_coll(f"V2_SECTOR_{key[0]:+03d}_{key[1]:+03d}", coll)
        o = make_object("bld_" + f["id"].replace("/", "_"), verts, faces, sectors[key],
                        [walls[wall_i], roofs[roof_i]], mats)
        o["osm_id"] = f["id"]; o["height_m"] = round(h, 2); o["height_source"] = it["source"]
        o["height_rule"] = rule if it["source"] == "estimated" else ""
        o["roof"] = "gabled (assumed)" if gable else "flat (assumed)"
        o["building"] = p.get("building", "yes")
    return stats

def main():
    t = time.time()
    geo = Geo()
    data = {n: load(n + ".geojson")["features"] for n in ("buildings", "roads", "railway", "water", "areas")}
    bare_ground(geo, data["buildings"])
    scene = bpy.data.scenes.new("PETROSANI_V2"); bpy.context.window.scene = scene
    top = new_coll("V2_PETROSANI", scene.collection)
    say("ground texture"); mat = terrain_material(ground_texture(geo, data["areas"], data["water"], data["railway"]))
    say("terrain"); terrain(geo, mat, new_coll("V2_TERRAIN", top))
    say("roads and railway"); guessed = roads(geo, data["roads"], data["railway"], new_coll("V2_ROADS", top))
    say(f"{len(data['buildings'])} buildings")
    stats = buildings(geo, data["buildings"], data["areas"], new_coll("V2_BUILDINGS", top))
    sun = bpy.data.objects.new("V2_Sun", bpy.data.lights.new("V2_Sun", "SUN"))
    sun.data.energy = 3.5; sun.data.color = (1, .94, .84); sun.rotation_euler = (math.radians(52), 0, math.radians(-35))
    top.objects.link(sun)
    cam = bpy.data.objects.new("V2_Camera", bpy.data.cameras.new("V2_Camera"))
    cam.location = (0, -900, float(geo.height(math.degrees(geo.lo), math.degrees(geo.la))) + 420)
    cam.rotation_euler = (math.radians(68), 0, 0); cam.data.lens = 32; cam.data.clip_end = 100000
    top.objects.link(cam); scene.camera = cam
    w = bpy.data.worlds.new("V2_Sky"); w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (.35, .52, .8, 1); bg.inputs["Strength"].default_value = .7
    scene.world = w
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                sp = area.spaces.active; sp.clip_start, sp.clip_end = 1.0, 100000; sp.shading.type = "MATERIAL"
    for d in ("Blender", "Documentation"): os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    out, k = os.path.join(ROOT, "Blender", "petrosani_v2.blend"), 2
    while os.path.exists(out):
        out = os.path.join(ROOT, "Blender", f"petrosani_v2_{k}.blend"); k += 1
    bpy.ops.wm.save_as_mainfile(filepath=out, copy=True)
    report = ["# Upgrade pass 1", f"Buildings: {len(data['buildings'])}",
              *[f"- {k}: {v}" for k, v in stats.most_common()],
              f"Road ways using an estimated width: {guessed}", "Roof shapes and colours are assumed, not measured.",
              f"Saved: {out}", f"Run time: {time.time()-t:.0f} s"]
    with open(os.path.join(ROOT, "Documentation", "upgrade_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    say("\n".join(report))

if __name__ == "__main__":
    main()
