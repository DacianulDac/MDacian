"""Import the collected Petrosani data into Blender (4.x or newer). Run after petrosani_collect.py.
Only real data is built: buildings without a height or levels tag stay flat footprints."""
import json, math, os, re
import numpy as np
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

ROOT = os.environ.get("PETROSANI_PROJECT") or os.path.join(os.path.expanduser("~"), "PETROSANI_PROJECT")
D = os.path.join(ROOT, "GIS_Data", "processed")
TERRAIN_STEP = 2        # 1 = every elevation sample (heavier)
LEVEL_HEIGHT = 3.0      # metres per storey, an estimate used only for building:levels

def load(name):
    with open(os.path.join(D, name), encoding="utf-8") as f: return json.load(f)

def ecef(lon, lat):
    a, e2 = 6378137.0, 6.69437999014e-3
    lo, la = math.radians(lon), math.radians(lat)
    n = a / math.sqrt(1 - e2 * math.sin(la) ** 2)
    return (n*math.cos(la)*math.cos(lo), n*math.cos(la)*math.sin(lo), n*(1-e2)*math.sin(la))

class Geo:
    def __init__(self):
        o = load("origin.json"); self.m = load("dem.json")
        self.z = np.fromfile(os.path.join(D, "dem.bin"), "<f4").reshape(self.m["rows"], self.m["cols"])
        self.o = ecef(o["lon"], o["lat"])
        lo, la = math.radians(o["lon"]), math.radians(o["lat"])
        self.east = (-math.sin(lo), math.cos(lo), 0.0)
        self.north = (-math.sin(la)*math.cos(lo), -math.sin(la)*math.sin(lo), math.cos(la))
        self.z0 = self.height(o["lon"], o["lat"])
    def height(self, lon, lat):
        m = self.m
        c = min(max((lon - m["lon0"]) / m["dlon"], 0), m["cols"] - 1.001)
        r = min(max((m["lat0"] - lat) / m["dlat"], 0), m["rows"] - 1.001)
        i, j = int(r), int(c); fr, fc = r - i, c - j
        q = self.z[i:i+2, j:j+2]
        return float((q[0,0]*(1-fc) + q[0,1]*fc)*(1-fr) + (q[1,0]*(1-fc) + q[1,1]*fc)*fr)
    def xy(self, lon, lat):
        d = [p - q for p, q in zip(ecef(lon, lat), self.o)]
        return (sum(a*b for a, b in zip(d, self.east)), sum(a*b for a, b in zip(d, self.north)))
    def xyz(self, lon, lat, lift=0.0):
        x, y = self.xy(lon, lat)
        return (x, y, self.height(lon, lat) - self.z0 + lift)

def collection(name, parent):
    c = parent.children.get(name)
    if c is None:
        c = bpy.data.collections.new(name); parent.children.link(c)
    return c

def wipe(c):
    for child in list(c.children): wipe(child)
    for o in list(c.objects): bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(c)

def add(name, data, coll, props):
    obj = bpy.data.objects.new(name, data); coll.objects.link(obj)
    for k, v in props.items(): obj[k[:60]] = str(v)
    return obj

def mesh(name, verts, faces, edges=()):
    me = bpy.data.meshes.new(name); me.from_pydata(verts, list(edges), faces); me.update()
    return me

def terrain(geo, coll):
    m = geo.m
    rows = list(range(0, m["rows"], TERRAIN_STEP)); cols = list(range(0, m["cols"], TERRAIN_STEP))
    if rows[-1] != m["rows"] - 1: rows.append(m["rows"] - 1)
    if cols[-1] != m["cols"] - 1: cols.append(m["cols"] - 1)
    verts = []
    for i in rows:
        for j in cols:
            x, y = geo.xy(m["lon0"] + j*m["dlon"], m["lat0"] - i*m["dlat"])
            verts.append((x, y, float(geo.z[i, j]) - geo.z0))
    n = len(cols)
    faces = [(r*n+c, (r+1)*n+c, (r+1)*n+c+1, r*n+c+1) for r in range(len(rows)-1) for c in range(n-1)]
    add("Terrain_preview_GLO30", mesh("terrain", verts, faces), coll, {"source": m["source"]})

def number(text):
    hit = re.match(r"\s*(\d+(?:\.\d+)?)\s*(m)?\s*$", str(text))
    return float(hit.group(1)) if hit else None

def building(geo, f, root):
    p = f["properties"]
    h, source = number(p.get("height", "")), "OSM height"
    if h is None:
        lv = number(p.get("building:levels", ""))
        h, source = (lv * LEVEL_HEIGHT, "estimated from OSM levels") if lv else (0.0, "unknown: footprint only")
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    verts, faces = [], []
    lon, lat = polys[0][0][0]
    ground = min(geo.height(*pt) for poly in polys for ring in poly for pt in ring) - geo.z0
    for poly in polys:
        loops = [[Vector((*geo.xy(*pt), 0.0)) for pt in ring[:-1]] for ring in poly]
        flat = [v for loop in loops for v in loop]
        base = len(verts); n = len(flat)
        tris = tessellate_polygon(loops)
        verts += [(v.x, v.y, ground + h) for v in flat]
        for t in tris:
            a, b, c = (flat[i] for i in t)
            up = (b - a).cross(c - a).z >= 0
            faces.append(tuple(base + i for i in (t if up else t[::-1])))
        if h:
            verts += [(v.x, v.y, ground) for v in flat]
            start = 0
            for k, loop in enumerate(loops):
                size = len(loop)
                area = sum(loop[i].x*loop[(i+1)%size].y - loop[(i+1)%size].x*loop[i].y for i in range(size))
                flip = (area < 0) != (k > 0)          # keep wall normals outward
                for i in range(size):
                    a, b = base+start+i, base+start+(i+1) % size
                    if flip: a, b = b, a
                    faces.append((a+n, b+n, b, a))
                start += size
    x, y = geo.xy(lon, lat)
    sector = collection(f"SECTOR_{math.floor(x/1000):+03d}_{math.floor(y/1000):+03d}", root)
    add(f["id"], mesh(f["id"], verts, faces), sector, {**p, "height_source": source, "osm_id": f["id"]})

def lines(geo, f, coll, lift):
    g = f["geometry"]
    if g["type"] == "LineString": rings = [g["coordinates"]]
    elif g["type"] == "Polygon": rings = g["coordinates"]
    else: rings = [r for poly in g["coordinates"] for r in poly]
    cu = bpy.data.curves.new(f["id"], "CURVE"); cu.dimensions = "3D"
    for ring in rings:
        pts = [ring[0]]
        for a, b in zip(ring, ring[1:]):          # add points every ~10 m so lines follow terrain
            steps = max(1, int(math.dist(geo.xy(*a), geo.xy(*b)) // 10))
            pts += [[a[0]+(b[0]-a[0])*k/steps, a[1]+(b[1]-a[1])*k/steps] for k in range(1, steps+1)]
        s = cu.splines.new("POLY"); s.points.add(len(pts) - 1)
        for i, pt in enumerate(pts): s.points[i].co = (*geo.xyz(*pt, lift=lift), 1.0)
    add(f["id"], cu, coll, {**f["properties"], "osm_id": f["id"]})

def main():
    geo = Geo()
    scene = bpy.context.scene.collection
    old = scene.children.get("PETROSANI")
    if old: wipe(old)
    top = collection("PETROSANI", scene)
    terrain(geo, collection("TERRAIN", top))
    buildings = collection("BUILDINGS", top)
    for f in load("buildings.geojson")["features"]: building(geo, f, buildings)
    for layer, name, lift in (("roads", "ROADS", .5), ("railway", "RAILWAY", .7), ("water", "WATER", .3),
                              ("areas", "LAND_AREAS", .2), ("boundary", "BOUNDARY", 2.0)):
        coll = collection(name, top)
        for f in load(layer + ".geojson")["features"]: lines(geo, f, coll, lift)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D": area.spaces.active.clip_end = 100000
    os.makedirs(os.path.join(ROOT, "Blender"), exist_ok=True)
    out = os.path.join(ROOT, "Blender", "petrosani_data.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out, copy=True)
    print("Imported", len(buildings.all_objects), "buildings. Saved", out)

if __name__ == "__main__":
    main()
