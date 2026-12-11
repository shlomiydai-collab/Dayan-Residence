# -*- coding: utf-8 -*-
"""
build_ultrarealistic_assets.py — Apartment 23 · ultra-realistic furniture pipeline (Blender 5.x, bpy)
====================================================================================================

Run from the project root (headless):

    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --factory-startup ^
        --python scripts/build_ultrarealistic_assets.py -- [--only sofa,bed_master] [--preview DIR] [--fast]

Per asset the pipeline:
  1. models a HIGH sculpt (Catmull-Clark subdivision, cloth simulations for pillows / throws / duvets,
     piping along cushion seams, fabric creases, knit ribs, quilting channels, grooves)
  2. derives the LOW game mesh from the same parametric builders (controlled subdivision / decimation;
     hero assets 3k–12k triangles), Smooth-by-Angle + Weighted Normals on hard-surface parts, scale = 1
  3. writes two UV sets
        UVMap (TEXCOORD_0) — box projection in metres, identical to projectUV() in apartment-tour.html, so
                             the style system's tiling linen / oak / stone textures keep their real scale
        AOUV  (TEXCOORD_1) — non-overlapping smart-project atlas for the baked maps
  4. bakes in Cycles (high → low, selected-to-active): Ambient Occlusion + tangent-space Normal, and an AO
     contact-shadow plane under the piece (exported as an RGBA alpha texture matching its real silhouette)
  5. exports assets/models/<name>.glb (Draco geometry, WebP textures) and assets/models/manifest.json

Coordinates: 1 unit = 1 m. Blender is Z-up with the front of every piece facing −Y; the glTF exporter converts
to Y-up, so in three.js the front faces +Z — exactly the local frame of the procedural builders in the tour.
Material slots carry fixed semantic names (mat_sofa_fabric, mat_wood_furniture, mat_stone_top …); the tour
maps each name to its style-controlled material at runtime and keeps the baked aoMap / normalMap.
"""

import bpy
import bmesh
import json
import math
import os
import random
import sys
import tempfile
import time

import numpy as np
from mathutils import Euler, Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

# ---------------------------------------------------------------------------------------------- CLI
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'assets', 'models')
ARGV = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def _arg(name, default=None):
    if name in ARGV:
        i = ARGV.index(name)
        if i + 1 < len(ARGV) and not ARGV[i + 1].startswith('--'):
            return ARGV[i + 1]
        return True
    return default


ONLY = {s for s in str(_arg('--only', '') or '').split(',') if s}
PREVIEW_DIR = _arg('--preview')
FAST = bool(_arg('--fast', False))
TMP = tempfile.mkdtemp(prefix='apt23_bake_')
RNG = random.Random(23)
LOG = []


def log(*a):
    msg = ' '.join(str(x) for x in a)
    LOG.append(msg)
    print('[apt23]', msg, flush=True)


# ------------------------------------------------------------------------------------ math helpers
def clamp(v, a, b):
    return a if v < a else b if v > b else v


def sstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def rrect(w, h, r, n=6):
    """Rounded rectangle outline (CCW) centred on the origin, list of (x, y)."""
    r = min(r, w / 2 - 1e-4, h / 2 - 1e-4)
    pts = []
    for cx, cy, a0 in ((w / 2 - r, -h / 2 + r, -90), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    return pts


def superellipse(a, b, e, n, front_pinch=0.0):
    """Superellipse outline (CCW). front_pinch narrows the −Y half (egg / saddle shapes)."""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        c, s = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(c) ** (2 / e), c)
        y = b * math.copysign(abs(s) ** (2 / e), s)
        if y < 0:
            x *= 1 - front_pinch * (-y / b) ** 2
        pts.append((x, y))
    return pts


def catmull(points, per_seg=8, closed=False):
    """Catmull–Rom spline through 3-D control points → dense list of Vectors."""
    P = [Vector(p) for p in points]
    out = []
    n = len(P)
    rng_ = range(n) if closed else range(n - 1)
    for i in rng_:
        p0 = P[(i - 1) % n] if closed else P[max(i - 1, 0)]
        p1 = P[i]
        p2 = P[(i + 1) % n] if closed else P[min(i + 1, n - 1)]
        p3 = P[(i + 2) % n] if closed else P[min(i + 2, n - 1)]
        for k in range(per_seg):
            t = k / per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(P[-1].copy())
    return out


def resample(path, step, closed=False):
    """Uniform arc-length resampling of a polyline (keeps piping / tubes evenly tessellated)."""
    P = [Vector(p) for p in path]
    if closed:
        P = P + [P[0]]
    seg = [(P[i + 1] - P[i]).length for i in range(len(P) - 1)]
    total = sum(seg)
    n = max(4, int(round(total / step)))
    out, acc, j = [], 0.0, 0
    for k in range(n if closed else n + 1):
        d = total * k / n
        while j < len(seg) - 1 and acc + seg[j] < d:
            acc += seg[j]
            j += 1
        t = 0 if seg[j] < 1e-9 else (d - acc) / seg[j]
        out.append(P[j].lerp(P[j + 1], clamp(t, 0, 1)))
    return out


def smooth_path(path, it=2, closed=True):
    P = [Vector(p) for p in path]
    n = len(P)
    for _ in range(it):
        Q = []
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                Q.append(P[i])
                continue
            Q.append((P[(i - 1) % n] + 2 * P[i] + P[(i + 1) % n]) / 4)
        P = Q
    return P


# ------------------------------------------------------------------------------- scene helpers
def scene():
    return bpy.context.scene


def reset_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.textures, bpy.data.curves,
                 bpy.data.node_groups, bpy.data.cameras, bpy.data.lights):
        for b in list(coll):
            coll.remove(b)
    sc = scene()
    sc.frame_start, sc.frame_end = 1, 250
    sc.frame_set(1)
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.scale_length = 1.0
    if sc.world is None:
        sc.world = bpy.data.worlds.new('World')
    sc.world.color = (0.8, 0.8, 0.8)


def link(ob):
    scene().collection.objects.link(ob)
    return ob


def select_only(objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def remove(ob):
    me = ob.data if ob.type == 'MESH' else None
    bpy.data.objects.remove(ob, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


# ------------------------------------------------------------------------------------- materials
# Preview / fallback looks only (the tour replaces every slot with its style-driven material).
MATS = {
    'mat_sofa_fabric': ((0.70, 0.62, 0.52), 0.95, 0.0),
    'mat_chair_fabric': ((0.86, 0.83, 0.77), 1.0, 0.0),
    'mat_pillow_accent': ((0.58, 0.30, 0.18), 0.95, 0.0),
    'mat_pillow_accent2': ((0.52, 0.56, 0.46), 0.95, 0.0),
    'mat_pillow_velvet': ((0.62, 0.40, 0.27), 0.70, 0.0),
    'mat_pillow_euro': ((0.74, 0.66, 0.55), 0.95, 0.0),
    'mat_pillow_lumbar': ((0.86, 0.83, 0.77), 1.0, 0.0),
    'mat_pillow_terra': ((0.66, 0.42, 0.30), 0.95, 0.0),
    'mat_pillow_white': ((0.93, 0.92, 0.89), 0.95, 0.0),
    'mat_throw_knit': ((0.80, 0.75, 0.66), 1.0, 0.0),
    'mat_wood_furniture': ((0.50, 0.35, 0.21), 0.55, 0.0),
    'mat_metal_detail': ((0.80, 0.60, 0.34), 0.32, 1.0),
    'mat_metal_black': ((0.025, 0.024, 0.023), 0.5, 0.35),
    'mat_stone_top': ((0.80, 0.74, 0.65), 0.35, 0.0),
    'mat_stone_base': ((0.80, 0.74, 0.65), 0.45, 0.0),
    'mat_bed_linen': ((0.90, 0.88, 0.84), 0.95, 0.0),
    'mat_bed_frame': ((0.74, 0.66, 0.55), 0.95, 0.0),
    'mat_headboard': ((0.74, 0.66, 0.55), 0.95, 0.0),
    'mat_duvet': ((0.92, 0.90, 0.86), 0.95, 0.0),
    'mat_leather': ((0.42, 0.24, 0.13), 0.45, 0.0),
    'mat_ceramic': ((0.93, 0.92, 0.90), 0.10, 0.0),
    'mat_ceramic_matte': ((0.76, 0.70, 0.62), 0.60, 0.0),
    'mat_lamp_shade': ((0.92, 0.88, 0.80), 0.95, 0.0),
    'mat_bulb': ((1.0, 0.95, 0.85), 0.20, 0.0),
    'mat_opal_glass': ((0.95, 0.93, 0.88), 0.35, 0.0),
    'mat_cord': ((0.02, 0.02, 0.02), 0.60, 0.0),
    'mat_curtain_sheer': ((0.93, 0.91, 0.86), 0.90, 0.0),
    'mat_curtain_linen': ((0.78, 0.71, 0.60), 0.95, 0.0),
    'mat_curtain_blackout': ((0.80, 0.74, 0.65), 0.95, 0.0),
    'mat_espresso_body': ((0.90, 0.88, 0.84), 0.35, 0.1),
    'mat_steel': ((0.78, 0.78, 0.76), 0.25, 1.0),
    'mat_gauge_face': ((0.93, 0.92, 0.90), 0.50, 0.0),
    'mat_seat': ((0.93, 0.92, 0.90), 0.45, 0.0),
    'mat_glass_smoked': ((0.22, 0.17, 0.14), 0.08, 0.0),
    'mat_crystal': ((0.95, 0.97, 0.96), 0.05, 0.0),
    'mat_wheel': ((0.04, 0.04, 0.04), 0.60, 0.0),
    'mat_contact_shadow': ((0.0, 0.0, 0.0), 1.0, 0.0),
}


def get_mat(name):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    col, rough, metal = MATS.get(name, ((0.8, 0.8, 0.8), 0.5, 0.0))
    b = m.node_tree.nodes.get('Principled BSDF')
    if b:
        b.inputs['Base Color'].default_value = (*col, 1)
        b.inputs['Roughness'].default_value = rough
        b.inputs['Metallic'].default_value = metal
    m.diffuse_color = (*col, 1)
    return m


# ------------------------------------------------------------------------------------- mesh core
def new_obj(name, verts, faces, mat=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(f) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    ob = link(bpy.data.objects.new(name, me))
    if mat:
        ob.data.materials.append(get_mat(mat))
    return ob


def fix_normals(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return ob


def get_co(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get('co', a)
    return a.reshape(-1, 3).astype(np.float64)


def set_co(ob, P):
    ob.data.vertices.foreach_set('co', np.asarray(P, np.float32).ravel())
    ob.data.update()


def get_nrm(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertex_normals.foreach_get('vector', a)
    return a.reshape(-1, 3).astype(np.float64)


def get_attr(ob, name):
    at = ob.data.attributes.get(name)
    if at is None:
        return None
    a = np.empty(len(at.data), np.float32)
    at.data.foreach_get('value', a)
    return a.astype(np.float64)


def set_attr(ob, name, vals):
    at = ob.data.attributes.get(name) or ob.data.attributes.new(name, 'FLOAT', 'POINT')
    at.data.foreach_set('value', np.asarray(vals, np.float32))


def apply_mods(ob):
    """Bake the modifier stack into the mesh (depsgraph evaluation — no operator context needed)."""
    if not ob.modifiers:
        return ob
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data
    mats = list(old.materials)
    ob.modifiers.clear()
    ob.data = me
    if not me.materials:
        for m in mats:
            me.materials.append(m)
    me.name = ob.name
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return ob


def subdivide(ob, levels):
    if levels > 0:
        m = ob.modifiers.new('sub', 'SUBSURF')
        m.levels = m.render_levels = levels
        m.quality = 3
        apply_mods(ob)
    return ob


def transform(ob, loc=(0, 0, 0), rot=(0, 0, 0), scale=None, order='XYZ'):
    M = Matrix.Translation(Vector(loc)) @ Euler(rot, order).to_matrix().to_4x4()
    if scale is not None:
        S = Matrix.Diagonal(Vector((*scale, 1.0))) if hasattr(scale, '__len__') else Matrix.Scale(scale, 4)
        M = M @ S
    ob.data.transform(M)
    ob.data.update()
    return ob


def dup(ob, name):
    c = ob.copy()
    c.data = ob.data.copy()
    c.name = name
    link(c)
    return c


def join(objs, name):
    objs = [o for o in objs if o is not None]
    if not objs:
        return None
    for o in objs:
        apply_mods(o)
    select_only(objs, objs[0])
    if len(objs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    ob.data.name = name
    return ob


def tri_count(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def decimate_to(ob, target):
    t = tri_count(ob)
    if t > target:
        m = ob.modifiers.new('dec', 'DECIMATE')
        m.ratio = max(0.02, target / t)
        m.use_collapse_triangulate = False
        apply_mods(ob)
    return ob


def weighted_normals(ob, angle=40):
    select_only([ob])
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle), keep_sharp_edges=True)
    m = ob.modifiers.new('wn', 'WEIGHTED_NORMAL')
    m.keep_sharp = True
    m.weight = 50
    apply_mods(ob)
    return ob


def solidify(ob, t, offset=1.0, rim=True, even=True):
    m = ob.modifiers.new('sol', 'SOLIDIFY')
    m.thickness = t
    m.offset = offset
    m.use_even_offset = even
    if not even:
        m.thickness_clamp = 0.6          # cloth: no spikes at tight folds
    m.use_quality_normals = True
    m.use_rim = rim
    apply_mods(ob)
    return ob


# --------------------------------------------------------------------------------- generators
def axis_lines(h, b, n):
    n = max(1, int(n))
    if b <= 1e-6 or 2 * b >= 2 * h - 1e-6:
        return list(np.linspace(-h, h, n + 1))
    return [-h] + list(np.linspace(-h + b, h - b, n + 1)) + [h]


def grid_box(name, size, center=(0, 0, 0), b=(0.02, 0.02, 0.02), n=(2, 2, 2), mat=None, tag=None):
    """Quad box with optional support loops at distance b from every edge (Catmull–Clark → rounded box
    with ≈ b edge radius). tag(x, y, z, hx, hy, hz) → float stored as the 'seam' point attribute."""
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    X, Y, Z = axis_lines(hx, b[0], n[0]), axis_lines(hy, b[1], n[1]), axis_lines(hz, b[2], n[2])
    verts, index, faces = [], {}, []

    def vid(p):
        k = (round(p[0], 6), round(p[1], 6), round(p[2], 6))
        i = index.get(k)
        if i is None:
            i = index[k] = len(verts)
            verts.append(p)
        return i

    def face_grid(A, Bv, mk, flip):
        for i in range(len(A) - 1):
            for j in range(len(Bv) - 1):
                q = [vid(mk(A[i], Bv[j])), vid(mk(A[i + 1], Bv[j])), vid(mk(A[i + 1], Bv[j + 1])), vid(mk(A[i], Bv[j + 1]))]
                faces.append(q[::-1] if flip else q)

    face_grid(X, Y, lambda a, c: (a, c, hz), False)
    face_grid(X, Y, lambda a, c: (a, c, -hz), True)
    face_grid(Y, Z, lambda a, c: (hx, a, c), False)
    face_grid(Y, Z, lambda a, c: (-hx, a, c), True)
    face_grid(Z, X, lambda a, c: (c, hy, a), False)
    face_grid(Z, X, lambda a, c: (c, -hy, a), True)
    tags = [tag(x, y, z, hx, hy, hz) for (x, y, z) in verts] if tag else None
    verts = [(x + center[0], y + center[1], z + center[2]) for (x, y, z) in verts]
    ob = new_obj(name, verts, faces, mat)
    if tags is not None:
        set_attr(ob, 'seam', tags)
    return ob


def lathe(name, prof, segs=32, mat=None, rfun=None, close_top=True, close_bottom=True):
    """Surface of revolution around Z. prof = [(r, z), …] bottom → top; r ≈ 0 collapses to the axis.
    rfun(theta, z, r) may modulate the radius (ribs, lobes, twist)."""
    verts, faces, rings = [], [], []
    for (r, z) in prof:
        if r < 1e-6:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
            continue
        ring = []
        for k in range(segs):
            t = 2 * math.pi * k / segs
            rr = rfun(t, z, r) if rfun else r
            ring.append(len(verts))
            verts.append((math.cos(t) * rr, math.sin(t) * rr, z))
        rings.append(ring)
    for a, b in zip(rings[:-1], rings[1:]):
        if len(a) == 1 and len(b) == 1:
            continue
        if len(a) == 1:
            for k in range(segs):
                faces.append((a[0], b[k], b[(k + 1) % segs]))
        elif len(b) == 1:
            for k in range(segs):
                faces.append((a[k], a[(k + 1) % segs], b[0]))
        else:
            for k in range(segs):
                faces.append((a[k], a[(k + 1) % segs], b[(k + 1) % segs], b[k]))
    if close_bottom and len(rings[0]) > 1:
        faces.append(tuple(reversed(rings[0])))
    if close_top and len(rings[-1]) > 1:
        faces.append(tuple(rings[-1]))
    return fix_normals(new_obj(name, verts, faces, mat))


def loft(name, rings, mat=None, closed=True, cap0=True, cap1=True):
    """Skin consecutive 3-D rings (equal vertex counts). Caps are n-gons (triangulated on export)."""
    m = len(rings[0])
    verts = [tuple(p) for r in rings for p in r]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(m if closed else m - 1):
            j2 = (j + 1) % m
            faces.append((i * m + j, i * m + j2, (i + 1) * m + j2, (i + 1) * m + j))
    if closed and cap0:
        faces.append(tuple(reversed(range(m))))
    if closed and cap1:
        faces.append(tuple(range((len(rings) - 1) * m, len(rings) * m)))
    return fix_normals(new_obj(name, verts, faces, mat))


def sweep(name, path, section, closed=False, mat=None, cap=True):
    """Sweep a 2-D section along a 3-D path with rotation-minimising frames.
    section(t) → list of (u, v) in the (normal, binormal) plane; t ∈ [0, 1] along the path."""
    P = [Vector(p) for p in path]
    n = len(P)
    T = []
    for i in range(n):
        if closed:
            t = P[(i + 1) % n] - P[(i - 1) % n]
        else:
            t = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]
        T.append(t.normalized())
    up = Vector((0, 0, 1)) if abs(T[0].z) < 0.95 else Vector((1, 0, 0))
    N = [(up - T[0] * up.dot(T[0])).normalized()]
    for i in range(1, n):
        b = N[-1] - T[i] * N[-1].dot(T[i])
        N.append(b.normalized() if b.length > 1e-9 else N[-1])
    if closed:   # distribute the holonomy twist so the loop closes without a seam
        b = N[-1] - T[0] * N[-1].dot(T[0])
        b.normalize()
        ang = math.atan2(T[0].dot(b.cross(N[0])), b.dot(N[0]))
        for i in range(n):
            N[i] = Matrix.Rotation(ang * i / n, 3, T[i]) @ N[i]
    rings = []
    for i in range(n):
        Bn = T[i].cross(N[i])
        sec = section(i / (n if closed else max(1, n - 1)))
        rings.append([P[i] + N[i] * u + Bn * v for (u, v) in sec])
    m = len(rings[0])
    verts = [tuple(p) for r in rings for p in r]
    faces = []
    for i in range(n if closed else n - 1):
        a, b2 = i, (i + 1) % n
        for j in range(m):
            faces.append((a * m + j, a * m + (j + 1) % m, b2 * m + (j + 1) % m, b2 * m + j))
    if cap and not closed:
        faces.append(tuple(reversed(range(m))))
        faces.append(tuple(range((n - 1) * m, n * m)))
    return fix_normals(new_obj(name, verts, faces, mat))


def circle(r, n=8):
    return [(math.cos(2 * math.pi * k / n) * r, math.sin(2 * math.pi * k / n) * r) for k in range(n)]


def tube(name, path, r, mat, segs=10, closed=False, per_seg=None, cap=True, rfun=None):
    pts = catmull(path, per_seg or 6, closed) if per_seg else [Vector(p) for p in path]
    return sweep(name, pts, (lambda t: circle(rfun(t) if rfun else r, segs)), closed=closed, mat=mat, cap=cap)


def piping_from_seam(ob, name, r, mat, split_axis=2, push=0.4, step=0.008, segs=6):
    """Piping cords along the 'seam' attribute loop(s) of a cushion / pillow (HIGH only — baked into AO+N)."""
    s = get_attr(ob, 'seam')
    if s is None:
        return []
    P = get_co(ob)
    pts = P[s > 0.985]
    if len(pts) < 8:
        return []
    c = P.mean(axis=0)
    groups = [pts] if split_axis is None else [pts[pts[:, split_axis] >= c[split_axis]], pts[pts[:, split_axis] < c[split_axis]]]
    out = []
    for gi, g in enumerate(groups):
        if len(g) < 8:
            continue
        gc = g.mean(axis=0)
        # order around the loop in its own best-fit plane
        u, sv, vt = np.linalg.svd(g - gc)
        ax1, ax2, nrm = vt[0], vt[1], vt[2]
        ang = np.arctan2((g - gc) @ ax2, (g - gc) @ ax1)
        g = g[np.argsort(ang)]
        loop = []
        for p in g:
            d = p - gc
            d = d - nrm * (d @ nrm)
            ln = np.linalg.norm(d)
            loop.append(Vector(p + (d / ln) * r * push if ln > 1e-9 else p))
        loop = smooth_path(resample(loop, step, closed=True), it=2, closed=True)
        out.append(sweep('%s_pipe%d' % (name, gi), loop, lambda t: circle(r, segs), closed=True, mat=mat))
    return out


# ---------------------------------------------------------------------------- cloth simulation
def run_sim(ob, frames):
    sc = scene()
    for f in range(1, frames + 1):
        sc.frame_set(f)
    apply_mods(ob)
    sc.frame_set(1)
    return ob


def cloth_mod(ob, frames, quality=6, mass=0.25, tension=12, compression=12, shear=6, bending=0.3, gravity=1.0,
              pressure=None, air=1.0, self_col=False, min_dist=0.004):
    m = ob.modifiers.new('cloth', 'CLOTH')
    s = m.settings
    s.quality = quality
    s.mass = mass
    s.tension_stiffness = tension
    s.compression_stiffness = compression
    s.shear_stiffness = shear
    s.bending_stiffness = bending
    s.air_damping = air
    s.effector_weights.gravity = gravity
    if pressure is not None:
        s.use_pressure = True
        s.uniform_pressure_force = pressure
    c = m.collision_settings
    c.use_collision = True
    c.distance_min = min_dist
    c.collision_quality = 4
    c.use_self_collision = self_col
    if self_col:
        c.self_distance_min = 0.004
    m.point_cache.frame_start = 1
    m.point_cache.frame_end = frames
    return m


def add_colliders(objs, friction=6.0, thick=0.003):
    mods = []
    for o in objs:
        m = o.modifiers.new('collision', 'COLLISION')
        o.collision.thickness_outer = thick
        o.collision.cloth_friction = friction
        o.collision.damping = 0.6
        mods.append((o, m))
    return mods


def remove_colliders(mods):
    for o, m in mods:
        o.modifiers.remove(m)


def sim_pillow(name, w, h, t0, mat, pressure=2.0, frames=12, res=0.02, seed=1, piping=True):
    """Throw / bed pillow: a flat closed box inflated by cloth pressure → soft volume, pinched corners and
    natural tension wrinkles. Lies in the XY plane (thickness along Z), centred at the origin."""
    W, H = w * 1.06, h * 1.06
    nx, ny = max(8, int(W / res)), max(8, int(H / res))
    ob = grid_box(name, (W, H, t0), b=(0, 0, 0), n=(nx, ny, 2), mat=mat,
                  tag=lambda x, y, z, hx, hy, hz: 1.0 if abs(z) < 1e-7 else 0.0)
    R = random.Random(seed)
    P = get_co(ob)
    P[:, 2] += np.array([R.uniform(-0.0012, 0.0012) for _ in range(len(P))]) * (np.abs(P[:, 2]) > 1e-6)
    set_co(ob, P)
    cloth_mod(ob, frames, quality=5, mass=0.2, tension=10, compression=10, shear=5, bending=0.25, gravity=0.0,
              pressure=pressure, air=1.0)
    run_sim(ob, frames)
    P = get_co(ob)
    set_co(ob, P - P.mean(axis=0))
    return ob


def cloth_drop(name, w, l, res, matrix, colliders, frames, mat, bending=0.08, mass=0.18, friction=6.0,
               tension=14, shear=5, quality=8, self_col=False, floor=True):
    """Rectangular cloth dropped under gravity onto collider meshes (throws, duvets, folded sheets)."""
    nx, ny = max(4, int(w / res)), max(4, int(l / res))
    verts, faces = [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            verts.append((-w / 2 + w * i / nx, -l / 2 + l * j / ny, 0.0))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    ob = new_obj(name, verts, faces, mat)
    V = np.array(verts)
    set_attr(ob, 'kx', V[:, 0])
    set_attr(ob, 'ky', V[:, 1])
    ob.data.transform(matrix)
    ob.data.update()
    fl = new_obj('floor_col', [(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [(0, 1, 2, 3)]) if floor else None
    mods = add_colliders(colliders + ([fl] if fl else []), friction)
    cloth_mod(ob, frames, quality=quality, mass=mass, tension=tension, compression=tension, shear=shear,
              bending=bending, gravity=1.0, air=1.0, self_col=self_col, min_dist=0.004)
    run_sim(ob, frames)
    remove_colliders(mods)
    if fl:
        remove(fl)
    return ob


# ----------------------------------------------------------------------------- surface details
def _noise_field(P, fn):
    out = np.empty(len(P))
    for i, p in enumerate(P):
        out[i] = fn(Vector(p))
    return out


def detail_fabric(ob, amp=0.0010, crease=0.0016, freq=11.0, seed=0):
    """Soft upholstery: low-frequency undulation + ridged-noise creases (valleys) along vertex normals."""
    P, N = get_co(ob), get_nrm(ob)
    o1, o2, o3 = Vector((seed * 3.1, 1.7, 5.3)), Vector((9.2, seed * 1.3, 2.2)), Vector((4.4, 7.7, seed * 2.9))

    def f(p):
        n1 = noise.noise(p * freq + o1)
        n2 = noise.noise(p * freq * 2.9 + o2)
        cr = (1.0 - abs(noise.noise(p * freq * 0.7 + o3))) ** 7
        return amp * n1 + amp * 0.35 * n2 - crease * cr

    set_co(ob, P + N * _noise_field(P, f)[:, None])
    return ob


def detail_knit(ob, amp=0.0022, pitch=0.024, attr='kx'):
    """Chunky knit: rounded ribs every `pitch` metres across the original cloth grid + fibre fuzz."""
    P, N = get_co(ob), get_nrm(ob)
    k = get_attr(ob, attr)
    if k is None:
        k = P[:, 0]
    rib = np.abs(np.sin(np.pi * k / pitch)) ** 0.7
    fuzz = _noise_field(P, lambda p: noise.noise(p * 90.0))
    set_co(ob, P + N * (amp * (rib - 0.5) + 0.00025 * fuzz)[:, None])
    return ob


def detail_quilt(ob, amp=0.006, pitch=0.25, attr='ky', puff=0.003):
    """Duvet channel quilting: stitched valleys every `pitch` metres, puffed between."""
    P, N = get_co(ob), get_nrm(ob)
    k = get_attr(ob, attr)
    if k is None:
        k = P[:, 1]
    ph = (k / pitch) % 1.0
    valley = np.exp(-((ph - 0.5) / 0.045) ** 2)
    bump = np.sin(np.pi * ph) * puff
    wr = _noise_field(P, lambda p: noise.noise(p * 9.0)) * 0.0012
    set_co(ob, P + N * (-amp * valley + bump + wr)[:, None])
    return ob


def detail_leather(ob, amp=0.00035):
    P, N = get_co(ob), get_nrm(ob)
    set_co(ob, P + N * (_noise_field(P, lambda p: noise.noise(p * 160.0)) * amp)[:, None])
    return ob


def detail_grooves(ob, axis, pitch, depth, width=0.0025, offset=0.0, mask=None):
    """Regular V-grooves (fluting / reveals / channel stitching) along an axis."""
    P, N = get_co(ob), get_nrm(ob)
    x = (P[:, axis] - offset) / pitch
    d = np.abs(x - np.round(x)) * pitch
    g = np.exp(-(d / width) ** 2) * depth
    if mask is not None:
        g *= mask(P)
    set_co(ob, P - N * g[:, None])
    return ob


# ------------------------------------------------------------------------------- build container
class Build:
    """Collects LOW and HIGH parts. part(f) calls the builder twice: f(False) → low, f(True) → high."""

    def __init__(self):
        self.lo, self.hi = [], []

    def part(self, f, flat_normal=False):
        """flat_normal: the HIGH only smooths the LOW's own profile (a lathe or loft at higher density), so a
        normal map would add nothing but bake noise on its rims — the part keeps AO and a flat normal map."""
        lo = f(False)
        hi = f(True)
        lo = [o for o in (lo if isinstance(lo, list) else [lo]) if o is not None]
        hi = [o for o in (hi if isinstance(hi, list) else [hi]) if o is not None]
        for o in lo:
            o['flat_normal'] = int(flat_normal)
        self.lo.extend(lo)
        self.hi.extend(hi)
        return lo, hi

    def add(self, lo=(), hi=()):
        self.lo.extend([o for o in lo if o is not None])
        self.hi.extend([o for o in hi if o is not None])

    def cloth(self, base, lo_tris, detail=None, extra_hi=(), hi_sub=1, thick=0.0, offset=0.0):
        """LOW = decimated sim result, HIGH = subdivided + surface detail; optional solidify on both."""
        lo = dup(base, base.name + '_lo')
        decimate_to(lo, lo_tris)
        hi = dup(base, base.name + '_hi')
        subdivide(hi, hi_sub)
        if detail:
            detail(hi)
        if thick:
            solidify(lo, thick, offset, even=False)
            solidify(hi, thick, offset, even=False)
        self.lo.append(lo)
        self.hi.append(hi)
        self.hi.extend([o for o in extra_hi if o is not None])
        remove(base)
        return lo, hi


# ------------------------------------------------------------------------------ shared builders
def cushion(name, size, center, mat, b=0.04, n=(5, 6, 2), crown=0.015, bulge=0.008, dents=(), sub=2,
            piping=False, pipe_r=0.0045, rot=None, sag_front=0.0, seed=0):
    """Box cushion with crowned top/bottom, bulging boxing strip, optional seat dents and piping on both
    rims. Built analytically so the LOW and HIGH versions share the exact same surface."""
    def tag(x, y, z, hx, hy, hz):
        on_rim = abs(abs(z) - hz) < 1e-6 and (abs(abs(x) - hx) < 1e-6 or abs(abs(y) - hy) < 1e-6)
        return 1.0 if on_rim else 0.0

    ob = grid_box(name, size, (0, 0, 0), b=(b, b, b * 0.9), n=n, mat=mat, tag=tag)
    subdivide(ob, sub)
    P = get_co(ob)
    hx, hy, hz = np.abs(P).max(axis=0)
    u, v, t = np.clip(P[:, 0] / hx, -1, 1), np.clip(P[:, 1] / hy, -1, 1), np.clip(P[:, 2] / hz, -1, 1)
    cu, cv = 1 - u * u, 1 - v * v
    P[:, 2] += np.sign(t) * crown * cu * cv * np.abs(t) ** 2 * np.where(t > 0, 1.0, 0.45)
    side = 1 - t * t
    P[:, 0] += np.sign(u) * bulge * side * cv * np.abs(u) ** 2
    P[:, 1] += np.sign(v) * bulge * side * cu * np.abs(v) ** 2 * np.where(v < 0, 1.25, 1.0)
    if sag_front:
        P[:, 2] -= sag_front * sstep(0.2, 1.0, -v) * np.clip(t, 0, 1)
    for (dx, dy, r, depth) in dents:
        g = np.exp(-((P[:, 0] - dx) ** 2 + (P[:, 1] - dy) ** 2) / (2 * r * r))
        P[:, 2] -= depth * g * sstep(-0.3, 1.0, t)
    R = random.Random(seed)
    o = Vector((R.uniform(0, 50), R.uniform(0, 50), R.uniform(0, 50)))
    if sub >= 2:
        P += get_nrm(ob) * _noise_field(P, lambda p: noise.noise(p * 4.0 + o) * 0.0015)[:, None]
    set_co(ob, P)
    parts = [ob]
    if piping:   # welt cord on both rims, snapped onto the final (deformed) surface
        s = b * 0.22
        for zs in (1, -1):
            rim = [(x, y, zs * (size[2] / 2 - s)) for (x, y) in rrect(size[0] - 2 * s, size[1] - 2 * s, b * 0.9, 6)]
            p = pipe_on(ob, rim, pipe_r, mat, '%s_pipe%d' % (name, zs))
            if p:
                parts.append(p)
    for p in parts:
        if rot:
            transform(p, rot=rot)
        transform(p, loc=center)
    return parts


def rounded_slab(name, w, d, h, z0, mat, r_plan=0.03, edge=0.004, chamfer=0.0, n=8, center=(0, 0)):
    """Plank / table-top: rounded-rectangle plan, eased top edge, optional 45° under-chamfer (knife edge)."""
    rings = []
    def ring(off, z):
        return [(center[0] + x, center[1] + y, z) for (x, y) in rrect(w - 2 * off, d - 2 * off, max(0.002, r_plan - off), n)]
    rings.append(ring(edge, z0 + h))
    rings.append(ring(edge * 0.3, z0 + h - edge * 0.3))
    rings.append(ring(0, z0 + h - edge))
    if chamfer > 0:
        rings.append(ring(0, z0 + h - max(edge * 2, h - chamfer)))
        rings.append(ring(chamfer, z0))
    else:
        rings.append(ring(0, z0 + edge))
        rings.append(ring(edge, z0))
    rings.reverse()
    return loft(name, rings, mat)


def tapered_leg(name, x, y, h, r_top, r_bot, mat, hi, splay=(0.0, 0.0), z0=0.0, square=False):
    segs = 24 if hi else 10
    if square:
        segs = 4
    prof = [(0, 0), (r_bot, 0), (r_bot * 1.0, h * 0.02)]
    for k in range(1, 6):
        f = k / 5
        prof.append((r_bot + (r_top - r_bot) * f, h * (0.02 + 0.96 * f)))
    prof += [(r_top * 0.96, h), (0, h)]
    ob = lathe(name, prof, segs, mat, rfun=(lambda t, z, r: r * 1.0) if not square else None)
    if square:
        transform(ob, rot=(0, 0, math.pi / 4))
    P = get_co(ob)
    k = 1 - P[:, 2] / h
    P[:, 0] += splay[0] * k
    P[:, 1] += splay[1] * k
    P[:, 0] += x
    P[:, 1] += y
    P[:, 2] += z0
    set_co(ob, P)
    return ob


# --------------------------------------------------------------------------------- UV + baking
def box_uv(ob, layer='UVMap'):
    """Box projection in metres in three.js axes (X = x, Y = z, Z = −y) — same rule as projectUV()."""
    me = ob.data
    uv = me.uv_layers.get(layer) or me.uv_layers.new(name=layer)
    n = len(me.polygons)
    fn = np.empty(n * 3, np.float32)
    me.polygons.foreach_get('normal', fn)
    fn = fn.reshape(-1, 3)
    lt = np.empty(n, np.int32)
    me.polygons.foreach_get('loop_total', lt)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', lv)
    face_of = np.repeat(np.arange(n), lt)
    co = get_co(ob)[lv]
    X, Y, Z = co[:, 0], co[:, 2], -co[:, 1]
    ax, ay, az = np.abs(fn[:, 0]), np.abs(fn[:, 2]), np.abs(fn[:, 1])
    mode = np.where((ay >= ax) & (ay >= az), 0, np.where(ax >= az, 1, 2))[face_of]
    u = np.where(mode == 0, X, np.where(mode == 1, Z, X))
    v = np.where(mode == 0, Z, Y)
    uv.data.foreach_set('uv', np.stack([u, 1.0 - v], axis=1).astype(np.float32).ravel())
    return uv


def atlas_uv(ob, layer='AOUV', angle=62, margin=0.006):
    """Non-overlapping atlas for the baked maps. Meshes that carry 'au'/'av' point attributes (curtain
    panels, flat sheets) use them as a clean parametric layout; everything else gets Smart UV Project.
    Islands are then packed with uniform texel density."""
    me = ob.data
    lay = me.uv_layers.get(layer) or me.uv_layers.new(name=layer)
    me.uv_layers.active = lay
    au, av = get_attr(ob, 'au'), get_attr(ob, 'av')
    select_only([ob])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    if au is not None and av is not None:
        bpy.ops.object.mode_set(mode='OBJECT')
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', lv)
        lay.data.foreach_set('uv', np.stack([au[lv], av[lv]], 1).astype(np.float32).ravel())
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
    else:
        bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=margin, area_weight=0.0,
                                 correct_aspect=True, scale_to_bounds=False)
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin=margin)
    except Exception as e:  # pragma: no cover
        log('pack_islands skipped:', e)
    bpy.ops.object.mode_set(mode='OBJECT')
    return lay


def gauss_blur(a, sigma):
    if sigma <= 0:
        return a
    r = max(1, int(sigma * 3))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    p = np.pad(a, ((r, r), (0, 0)), mode='edge')
    a = sum(k[i] * p[i:i + a.shape[0]] for i in range(2 * r + 1))
    p = np.pad(a, ((0, 0), (r, r)), mode='edge')
    return sum(k[i] * p[:, i:i + a.shape[1]] for i in range(2 * r + 1))


def img_get(img):
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)


def img_set(img, a):
    img.pixels.foreach_set(np.ascontiguousarray(a, np.float32).ravel())
    img.update()


def save_png(img, name):
    path = os.path.join(TMP, name + '.png')
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    return path


def set_bake_target(objs, img, uv='AOUV'):
    nodes = []
    for ob in objs:
        for m in ob.data.materials:
            nt = m.node_tree
            n = nt.nodes.get('__bake') or nt.nodes.new('ShaderNodeTexImage')
            n.name = '__bake'
            n.image = img
            nt.nodes.active = n
            nodes.append(n)
        if uv and ob.data.uv_layers.get(uv):
            ob.data.uv_layers.active = ob.data.uv_layers[uv]
    return nodes


def clear_bake_nodes(objs):
    for ob in objs:
        for m in ob.data.materials:
            n = m.node_tree.nodes.get('__bake')
            if n:
                m.node_tree.nodes.remove(n)


def gltf_output_group():
    g = bpy.data.node_groups.get('glTF Material Output')
    if g:
        return g
    g = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    g.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    g.interface.new_socket('Thickness', in_out='INPUT', socket_type='NodeSocketFloat')
    return g


def wire_export_material(m, ao_img, n_img, uv='AOUV'):
    nt = m.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = uv
    t_ao = nt.nodes.new('ShaderNodeTexImage')
    t_ao.image = ao_img
    nt.links.new(uvn.outputs['UV'], t_ao.inputs['Vector'])
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(t_ao.outputs['Color'], sep.inputs['Color'])
    grp = nt.nodes.new('ShaderNodeGroup')
    grp.node_tree = gltf_output_group()
    nt.links.new(sep.outputs[0], grp.inputs['Occlusion'])
    t_n = nt.nodes.new('ShaderNodeTexImage')
    t_n.image = n_img
    nt.links.new(uvn.outputs['UV'], t_n.inputs['Vector'])
    nm = nt.nodes.new('ShaderNodeNormalMap')
    nm.space = 'TANGENT'
    nm.uv_map = uv
    nt.links.new(t_n.outputs['Color'], nm.inputs['Color'])
    if bsdf:
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])


def bake(kind, lo, hi=None, samples=64, margin=8, extrusion=0.015, ray=0.04, cage=None):
    sc = scene()
    bs = sc.render.bake
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    bs.margin = margin
    bs.margin_type = 'EXTEND'
    bs.use_clear = False          # images are pre-filled (white AO / flat normal) so missed rays stay neutral
    if hi is not None:
        select_only((list(hi) if isinstance(hi, (list, tuple)) else [hi]) + [lo], lo)
        bs.use_selected_to_active = True
        bs.use_cage = cage is not None
        bs.cage_object = cage
        bs.cage_extrusion = extrusion
        bs.max_ray_distance = ray
    else:
        select_only([lo], lo)
        bs.use_selected_to_active = False
    if kind == 'NORMAL':
        bs.normal_space = 'TANGENT'
        bs.normal_r, bs.normal_g, bs.normal_b = 'POS_X', 'POS_Y', 'POS_Z'
    bpy.ops.object.bake(type=kind, margin=margin)


# ------------------------------------------------------------------------- per-part bake helpers
def world_co(ob):
    P = get_co(ob)
    M = np.array(ob.matrix_world)
    return P @ M[:3, :3].T + M[:3, 3]


def pair_parts(lo_parts, hi_parts, samples=300):
    """Owner of every HIGH object = the LOW part whose surface it hugs (median nearest distance).
    Works for 1:1 pairs and for HIGH-only extras such as piping cords and welts."""
    lbv = []
    for o in lo_parts:
        Pw = world_co(o)
        bvh = BVHTree.FromPolygons(Pw.tolist(), [tuple(p.vertices) for p in o.data.polygons])
        lbv.append((bvh, Pw.min(0) - 0.06, Pw.max(0) + 0.06))
    rng = np.random.default_rng(7)
    owner = []
    for h in hi_parts:
        P = world_co(h)
        S = P if len(P) <= samples else P[rng.choice(len(P), samples, replace=False)]
        lo_, hi_ = P.min(0), P.max(0)
        best, bd = 0, 1e9
        for i, (bvh, a, b) in enumerate(lbv):
            if np.any(hi_ < a) or np.any(lo_ > b):
                continue
            d = []
            for p in S:
                r = bvh.find_nearest(Vector(p))
                d.append(r[3] if r[0] is not None else 9.0)
            d = float(np.median(d))
            if d < bd:
                best, bd = i, d
        owner.append(best)
    return owner


def part_thickness(o, samples=700):
    """Wall thickness of a closed LOW part: rays shot inward from its own faces until they leave the far
    side (8th percentile → the thin rims, tapered ends and pinched corners decide)."""
    Pw = world_co(o)
    polys = [tuple(p.vertices) for p in o.data.polygons]
    if not polys:
        return 1.0
    bvh = BVHTree.FromPolygons(Pw.tolist(), polys)
    R3 = np.array(o.matrix_world)[:3, :3]
    idx = np.arange(len(polys))
    if len(idx) > samples:
        idx = np.random.default_rng(3).choice(idx, samples, replace=False)
    d = []
    for i in idx:
        p = o.data.polygons[int(i)]
        n = Vector(R3 @ np.array(p.normal))
        if n.length < 1e-9:
            continue
        n.normalize()
        c = Vector(Pw[list(p.vertices)].mean(0))
        hit = bvh.ray_cast(c - n * 2e-4, -n, 0.5)
        d.append(hit[3] + 2e-4 if hit[0] is not None else 0.5)
    return float(np.percentile(d, 8)) if d else 1.0


def bake_groups(lo_parts, pad, ext):
    """Greedy colouring: parts in one group are farther apart than the cage reach, so they can share a
    bake pass without any ray ever reaching a neighbour's HIGH surface. Parts only share a pass when their
    cage extrusion is in the same octave (the pass uses the smallest one)."""
    boxes = []
    for o in lo_parts:
        Pw = world_co(o)
        boxes.append((Pw.min(0) - pad, Pw.max(0) + pad))
    band = [int(round(math.log2(e / 0.002))) for e in ext]
    groups = []
    for i, (a, b) in enumerate(boxes):
        for g in groups:
            if band[g[0]] == band[i] and all(np.any(b < boxes[j][0]) or np.any(a > boxes[j][1]) for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def adaptive_cage(sub, hs, e_min=0.003, e_max=0.03, margin=0.003, probe=0.05, e_u_max=0.02, e_u_floor=0.006):
    """Bake reach for one group. Probes from every LOW vertex, edge midpoint and face centre along the averaged
    normal:
      need = how far decimation pulled the LOW inside the HIGH (winding count along the ray, so embedded
             piping cords and welts are handled);
      cap  = half the gap to the next layer that the LOW itself also has (folded duvet flap, throw over an
             arm, the facing wall of a concave corner) — measured to that layer's HIGH entry and its LOW
             surface, whichever is nearer. HIGH-only extras (piping cords) never cap: they are meant to be
             projected onto the LOW.
    Returns (cage object with per-vertex push, its max push, the uniform split-normal extrusion that clears the
    deepest need, share of samples where that uniform reach would pierce a layer)."""
    verts, polys, off = [], [], 0
    for h in hs:
        P = world_co(h)
        verts.extend(P.tolist())
        polys.extend(tuple(off + i for i in p.vertices) for p in h.data.polygons)
        off += len(P)
    bvh = BVHTree.FromPolygons(verts, polys)
    me = sub.data
    nv = len(me.vertices)
    Pw = world_co(sub)
    lbvh = BVHTree.FromPolygons(Pw.tolist(), [tuple(p.vertices) for p in me.polygons])
    N = np.empty(nv * 3, np.float32)
    me.vertex_normals.foreach_get('vector', N)
    R3 = np.array(sub.matrix_world)[:3, :3]
    N = N.reshape(-1, 3) @ R3.T
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    need = np.zeros(nv)
    cap = np.full(nv, e_max)

    def probe_at(p, n, owners):
        nv_ = Vector(n)
        # HIGH crossings: entry +1, exit −1; past the last one the ray is in free air
        o, t, hits = Vector(p), 0.0, []
        for _ in range(10):
            hit = bvh.ray_cast(o, nv_, probe - t)
            if hit[0] is None:
                break
            t += hit[3]
            hits.append((t, 1 if hit[1].dot(nv_) < 0 else -1))
            o = hit[0] + nv_ * 2e-5
            t += 2e-5
        free_at, nxt = 0.0, None
        if hits:
            w = -sum(dl for _, dl in hits)
            free_at = 0.0 if w <= 0 else None
            for th, dl in hits:
                if free_at is not None:
                    if dl > 0:
                        nxt = th
                        break
                    continue
                w += dl
                if w <= 0:
                    free_at = th
            if free_at is None:
                free_at = hits[-1][0]
        # the LOW's own next layer along the same ray (skip grazing self-hits)
        o, t, t_low = Vector(p), 0.0, None
        for _ in range(4):
            hit = lbvh.ray_cast(o, nv_, probe - t)
            if hit[0] is None:
                break
            t += hit[3]
            if t > 0.002:
                t_low = t
                break
            o = hit[0] + nv_ * 2e-5
        c = e_max
        if t_low is not None:
            c = 0.5 * t_low
            if nxt is not None and t_low <= nxt + 0.015:
                c = min(c, free_at + 0.5 * (nxt - free_at))
        for v in owners:
            need[v] = max(need[v], free_at)
            cap[v] = min(cap[v], c)

    for v in range(nv):
        probe_at(Pw[v] + N[v] * 1e-4, N[v], (v,))
    for e in me.edges:
        a, b = e.vertices
        n = N[a] + N[b]
        ln = np.linalg.norm(n)
        if ln > 1e-6:
            probe_at(0.5 * (Pw[a] + Pw[b]) + n / ln * 1e-4, n / ln, (a, b))
    for p in me.polygons:
        vs = list(p.vertices)
        n = N[vs].sum(0)
        ln = np.linalg.norm(n)
        if ln > 1e-6:
            probe_at(Pw[vs].mean(0) + n / ln * 1e-4, n / ln, vs)
    e_u = float(np.clip(need.max() + 0.004, max(0.006, e_u_floor), e_u_max))
    pierced = float((cap < e_u).mean())
    # layered parts: just clear the HIGH, stay below half of any layer gap, and keep the push small elsewhere
    # (a large push folds the cage over itself at tight cloth corners)
    push = np.where(need > 0, np.minimum(need + margin, np.maximum(cap, need + 0.0008)), np.minimum(cap, 2 * e_min))
    push = np.clip(push, 0.0008, e_max)
    cage = link(sub.copy())
    cage.data = sub.data.copy()
    cage.name = sub.name + '_cage'
    Mi = np.linalg.inv(np.array(sub.matrix_world))
    Q = Pw + N * push[:, None]
    Q = Q @ Mi[:3, :3].T + Mi[:3, 3]
    cage.data.vertices.foreach_set('co', Q.astype(np.float32).ravel())
    cage.data.update()
    cage.hide_render = True
    return cage, float(push.max()), e_u, pierced


def lo_subset(lo, keep, name):
    """Copy of the final LOW mesh holding only the faces of the given parts (same UVs, same custom normals)."""
    o = link(lo.copy())
    o.data = lo.data.copy()
    o.name = name
    o.hide_render = False                # the source LOW is render-hidden while the groups bake
    ids = np.empty(len(o.data.polygons), np.int32)
    o.data.attributes['part'].data.foreach_get('value', ids)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.faces.ensure_lookup_table()
    kill = [bm.faces[i] for i in np.nonzero(~np.isin(ids, sorted(keep)))[0]]
    if kill:
        bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(o.data)
    bm.free()
    return o


SENTINEL = np.array([1.0, 0.0, 1.0, 1.0])     # magenta: "no bake pass wrote this texel" (never a valid AO / unit normal)


def dilate_sentinel(a, fill, iters=10):
    unw = (a[..., 0] > 0.99) & (a[..., 1] < 0.01) & (a[..., 2] > 0.99)
    v = ~unw
    rgb = a[..., :3].astype(np.float64).copy()
    for _ in range(iters):
        if v.all():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(v.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            sv = np.roll(v, (dy, dx), (0, 1))
            acc += np.roll(rgb, (dy, dx), (0, 1)) * sv[..., None]
            cnt += sv
        new = ~v & (cnt > 0)
        rgb[new] = acc[new] / cnt[new][:, None]
        v = v | new
    rgb[~v] = fill
    out = np.empty(a.shape)
    out[..., :3] = rgb
    out[..., 3] = 1.0
    return out, float(unw.mean())


# ------------------------------------------------------------------------------- finalize asset
MANIFEST = {}
GLTF_KEYS = None


def export_glb(objs, path):
    global GLTF_KEYS
    if GLTF_KEYS is None:
        GLTF_KEYS = {p.identifier: p for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
    kw = dict(filepath=path, export_format='GLB', use_selection=True, export_apply=True, export_yup=True,
              export_texcoords=True, export_normals=True, export_tangents=False, export_materials='EXPORT',
              export_image_format='WEBP', export_image_quality=90, export_extras=True,
              export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=7,
              export_draco_position_quantization=14, export_draco_normal_quantization=10,
              export_draco_texcoord_quantization=12, export_cameras=False, export_lights=False)
    if 'export_vertex_color' in GLTF_KEYS:
        items = [e.identifier for e in GLTF_KEYS['export_vertex_color'].enum_items]
        if 'NONE' in items:
            kw['export_vertex_color'] = 'NONE'
    kw = {k: v for k, v in kw.items() if k == 'filepath' or k in GLTF_KEYS}
    select_only(objs, objs[0])
    bpy.ops.export_scene.gltf(**kw)


def finalize(name, B, budget, tex=512, ao_dist=0.12, contact=True, contact_dist=0.42, contact_margin=0.24,
             ao_samples=96, shadow_res=256, floor_z=0.0, notes='', smooth_angle=60, extrusion=0.02, ray=0.06):
    t0 = time.time()
    sc = scene()
    lo_parts = [o for o in B.lo if o is not None]
    hi_parts = [o for o in B.hi if o is not None]
    for o in lo_parts + hi_parts:
        apply_mods(o)
    for i, o in enumerate(lo_parts):          # part id survives join + decimate → per-part bake subsets
        at = o.data.attributes.get('part') or o.data.attributes.new('part', 'INT', 'FACE')
        at.data.foreach_set('value', np.full(len(o.data.polygons), i, np.int32))
    owner = pair_parts(lo_parts, hi_parts)
    flat_n = [bool(o.get('flat_normal', 0)) for o in lo_parts]
    # the cage always extrudes outward by the full distance (the ray origin must clear the HIGH surface even
    # where decimation pulled the LOW inward); each part's wall thickness only limits how deep the inward
    # search may go, so a missed HIGH surface can never be replaced by the far wall of a thin sheet
    thick = [part_thickness(o) for o in lo_parts]
    ext = [extrusion for _ in lo_parts]
    groups = bake_groups(lo_parts, max(extrusion, ray) + 0.01, ext)
    lo = join(lo_parts, name)
    tris0 = tri_count(lo)
    decimate_to(lo, budget)
    weighted_normals(lo, smooth_angle)          # Smooth-by-Angle + Weighted Normal (face area), scale stays 1
    hi_tris = sum(tri_count(h) for h in hi_parts)
    select_only(hi_parts)
    bpy.ops.object.shade_smooth()
    # UVs: UVMap (metres) + AOUV (atlas). Remove stray layers first so the order is deterministic.
    for lay in list(lo.data.uv_layers):
        lo.data.uv_layers.remove(lay)
    box_uv(lo, 'UVMap')
    atlas_uv(lo, 'AOUV')
    # ---- floor / contact plane (occluder for the furniture AO, and its own contact-shadow bake)
    plane = None
    if contact:
        P = get_co(lo)
        x0, y0 = P[:, 0].min() - contact_margin, P[:, 1].min() - contact_margin
        x1, y1 = P[:, 0].max() + contact_margin, P[:, 1].max() + contact_margin
        z = floor_z + 0.0015
        plane = new_obj('contact_shadow', [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)],
                        'mat_contact_shadow')
        uvl = plane.data.uv_layers.new(name='UVMap')
        uvl.data.foreach_set('uv', np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32))
    occluder = None
    if not contact and floor_z is not None:
        P = get_co(lo)
        x0, y0, x1, y1 = P[:, 0].min() - 0.3, P[:, 1].min() - 0.3, P[:, 0].max() + 0.3, P[:, 1].max() + 0.3
        occluder = new_obj('occluder', [(x0, y0, floor_z), (x1, y0, floor_z), (x1, y1, floor_z), (x0, y1, floor_z)],
                           [(0, 1, 2, 3)], 'mat_contact_shadow')
    size = tex if not FAST else max(256, tex // 2)
    samples = ao_samples if not FAST else 16
    ao_img = bpy.data.images.new(name + '_ao', size, size, alpha=False)
    ao_img.colorspace_settings.name = 'Non-Color'
    n_img = bpy.data.images.new(name + '_normal', size, size, alpha=False)
    n_img.colorspace_settings.name = 'Non-Color'
    img_set(ao_img, np.broadcast_to(SENTINEL, (size, size, 4)))
    img_set(n_img, np.broadcast_to(SENTINEL, (size, size, 4)))
    tmp_img = bpy.data.images.new(name + '_ao_try', size, size, alpha=False)
    tmp_img.colorspace_settings.name = 'Non-Color'
    sc.world.light_settings.distance = ao_dist
    # the LOW mesh must not occlude the HIGH surface it is baked from (it sits ~1 mm outside it)
    vis = ('visible_camera', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_shadow',
           'visible_volume_scatter')
    for k in vis:
        setattr(lo, k, False)
    # Cycles' AO rays ignore the ray-visibility flags of a non-active object, and the bake target below is a
    # per-group copy, so the full LOW mesh must leave the render entirely (it sits ~1 mm in front of every
    # concave HIGH surface and would shade chair backs and shell interiors black)
    lo.hide_render = True
    cage_stats = []
    # Per-group bake: each LOW part maps only onto its own HIGH parts (no cross-part hits where a pillow rests
    # on a seat or a cushion touches a back), while every HIGH part stays in the scene as an AO occluder.
    for gi, members in enumerate(groups):
        keep = set(members)
        hs = [h for h, ow in zip(hi_parts, owner) if ow in keep]
        if not hs:
            continue
        sub = lo_subset(lo, keep, '%s_bake%d' % (name, gi))
        for k in vis:
            setattr(sub, k, False)
        t_g = min(thick[i] for i in members)
        r_g = min(ray, max(0.004, 0.5 * t_g))       # search inward at most half a wall: never into the far side
        cage, e_c, e_u, pierced = adaptive_cage(sub, hs, e_max=extrusion * 1.5, e_u_max=extrusion,
                                                e_u_floor=min(extrusion, 0.45 * t_g))
        # two candidate reaches: one uniform extrusion along the LOW's split normals (crisp rims, piping) and the
        # per-vertex cage (stacked cloth layers). Each bakes the group's normals into a scratch map (1 sample,
        # cheap); a ray that started inside a HIGH layer lands on a back face and leaves a texel tilted past
        # ~75°, so the candidate with fewer of those wins and also bakes the AO.
        cands = [(None, e_u, 'ext %.1f mm' % (e_u * 1000)), (cage, e_c, 'cage')]
        res = []
        for cg, e_g, tag in cands:
            img_set(tmp_img, np.broadcast_to(SENTINEL, (size, size, 4)))
            set_bake_target([sub], tmp_img)
            bake('NORMAL', sub, hs, samples=1, margin=0, extrusion=0.0 if cg else e_g, ray=e_g + r_g, cage=cg)
            a_ = img_get(tmp_img).copy()
            cov = ~((a_[..., 0] > 0.99) & (a_[..., 1] < 0.01) & (a_[..., 2] > 0.99))
            res.append((int((cov & (a_[..., 2] < 0.62)).sum()), a_, cov))
        k = 0 if res[0][0] <= res[1][0] * 1.05 + 4 else 1
        cg, e_g, tag = cands[k]
        cage_stats.append((tag, res[0][0], res[1][0]))
        Nn = img_get(n_img).copy()
        if all(flat_n[i] for i in members):
            Nn[res[k][2]] = (0.5, 0.5, 1.0, 1.0)
            cage_stats[-1] = cage_stats[-1] + ('flat normal',)
        else:
            Nn[res[k][2]] = res[k][1][res[k][2]]
        img_set(n_img, Nn)
        set_bake_target([sub], ao_img)
        bake('AO', sub, hs, samples=samples, margin=0, extrusion=0.0 if cg else e_g, ray=e_g + r_g, cage=cg)
        clear_bake_nodes([sub])
        remove(cage)
        remove(sub)
    for k in vis:
        setattr(lo, k, True)
    lo.hide_render = False
    # post: fill texels no ray reached + 10 px island padding, light denoise of the AO, normals raw
    nn, miss_n = dilate_sentinel(img_get(n_img), (0.5, 0.5, 1.0))
    img_set(n_img, nn)
    a, miss_a = dilate_sentinel(img_get(ao_img), (1.0, 1.0, 1.0))
    g = gauss_blur(a[..., 0].astype(np.float64), 0.8 if size >= 1024 else 0.6)
    a[..., 0] = a[..., 1] = a[..., 2] = np.clip(g, 0, 1)
    a[..., 3] = 1
    img_set(ao_img, a)
    ao_stats = (float(g.mean()), float(np.percentile(g, 5)))
    save_png(ao_img, name + '_ao')
    save_png(n_img, name + '_normal')
    c_img = None
    if plane is not None:
        cs = shadow_res if not FAST else 128
        c_img = bpy.data.images.new(name + '_contact', cs, cs, alpha=True)
        c_img.colorspace_settings.name = 'sRGB'
        img_set(c_img, np.ones((cs, cs, 4)))
        for h in hi_parts:
            h.hide_render = True
        sc.world.light_settings.distance = contact_dist
        set_bake_target([plane], c_img, uv=None)
        bake('AO', plane, None, samples=max(32, samples // 2), margin=2)
        clear_bake_nodes([plane])
        for h in hi_parts:
            h.hide_render = False
        c = img_get(c_img)[..., 0].astype(np.float64)
        alpha = np.clip((1.0 - c) * 1.35, 0, 1)
        alpha = gauss_blur(alpha, 1.6 if cs >= 256 else 1.0)
        yy, xx = np.mgrid[0:cs, 0:cs] / (cs - 1)
        edge = np.minimum.reduce([xx, 1 - xx, yy, 1 - yy])
        alpha *= sstep(0.0, 0.16, edge)
        out = np.zeros((cs, cs, 4))
        out[..., 3] = np.clip(alpha, 0, 1)
        img_set(c_img, out)
        save_png(c_img, name + '_contact')
        cm = plane.data.materials[0]
        nt = cm.node_tree
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = c_img
        b = nt.nodes.get('Principled BSDF')
        if b:
            nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
            nt.links.new(t.outputs['Alpha'], b.inputs['Alpha'])
        try:
            cm.surface_render_method = 'BLENDED'
        except Exception:
            pass
    for m in lo.data.materials:
        wire_export_material(m, ao_img, n_img)
    if occluder:
        remove(occluder)
    lo.data.uv_layers.active = lo.data.uv_layers['UVMap']
    lo.data.uv_layers['UVMap'].active_render = True
    # strip helper attributes
    for nm_ in ('seam', 'kx', 'ky'):
        at = lo.data.attributes.get(nm_)
        if at:
            lo.data.attributes.remove(at)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + '.glb')
    export_glb([lo] + ([plane] if plane else []), path)
    P = get_co(lo)
    info = {
        'file': 'assets/models/%s.glb' % name,
        'triangles': tri_count(lo),
        'triangles_before_budget': tris0,
        'high_poly_triangles': hi_tris,
        'materials': [m.name for m in lo.data.materials],
        'maps': {'aoMap': size, 'normalMap': size, 'contactShadow': (c_img.size[0] if c_img else 0)},
        'ao_mean_p5': [round(ao_stats[0], 3), round(ao_stats[1], 3)],
        'bake_groups': len(groups),
        'bake_reach': cage_stats,
        'bytes': os.path.getsize(path),
        'bbox_three': {'min': [round(P[:, 0].min(), 3), round(P[:, 2].min(), 3), round(-P[:, 1].max(), 3)],
                       'max': [round(P[:, 0].max(), 3), round(P[:, 2].max(), 3), round(-P[:, 1].min(), 3)]},
        'seconds': round(time.time() - t0, 1),
        'notes': notes,
    }
    MANIFEST[name] = info
    log('%-15s %6d tris (hi %7d)  maps %d²  %7.1f KB  %.1fs' % (name, info['triangles'], hi_tris, size,
                                                                info['bytes'] / 1024, info['seconds']))
    if PREVIEW_DIR:
        render_preview(name, lo, plane, ao_img)
    return lo


def render_preview(name, lo, plane, ao_img):
    """Quick Cycles still: preview colours × baked AO, normal map on — to eyeball every asset."""
    sc = scene()
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    for o in sc.objects:           # only the exported LOW mesh: the HIGH source would z-fight with it
        if o is not lo and o.type == 'MESH':
            o.hide_render = True
    for m in lo.data.materials:    # diffuse preview: preview colour x baked AO, baked normal map (no glossy noise)
        nt = m.node_tree
        col = MATS.get(m.name, ((0.8, 0.8, 0.8), 0.5, 0.0))[0]
        for n in list(nt.nodes):
            if n.type != 'TEX_IMAGE' and n.type != 'UVMAP' and n.type != 'NORMAL_MAP':
                nt.nodes.remove(n)
        tex_ao = next((n for n in nt.nodes if n.type == 'TEX_IMAGE' and n.image == ao_img), None)
        nmap = next((n for n in nt.nodes if n.type == 'NORMAL_MAP'), None)
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        d = nt.nodes.new('ShaderNodeBsdfDiffuse')
        mul = nt.nodes.new('ShaderNodeMix')
        mul.data_type = 'RGBA'
        mul.blend_type = 'MULTIPLY'
        mul.inputs['Factor'].default_value = 1.0
        mul.inputs[6].default_value = (*col, 1)
        uvn = nt.nodes.new('ShaderNodeUVMap')
        uvn.uv_map = 'AOUV'
        if tex_ao:
            nt.links.new(uvn.outputs['UV'], tex_ao.inputs['Vector'])
            nt.links.new(tex_ao.outputs['Color'], mul.inputs[7])
        for tn in nt.nodes:
            if tn.type == 'TEX_IMAGE' and tn is not tex_ao:
                nt.links.new(uvn.outputs['UV'], tn.inputs['Vector'])
        if nmap:
            nmap.uv_map = 'AOUV'
        nt.links.new(mul.outputs[2], d.inputs['Color'])
        if nmap:
            nt.links.new(nmap.outputs['Normal'], d.inputs['Normal'])
        if m.name in ('mat_bulb', 'mat_opal_glass', 'mat_lamp_shade'):
            em = nt.nodes.new('ShaderNodeEmission')
            em.inputs[0].default_value = (*col, 1)
            nt.links.new(em.outputs[0], out.inputs[0])
        else:
            nt.links.new(d.outputs[0], out.inputs[0])
    floor = new_obj('pv_floor', [(-20, -20, -0.001), (20, -20, -0.001), (20, 20, -0.001), (-20, 20, -0.001)], [(0, 1, 2, 3)])
    fm = bpy.data.materials.new('pv_floor')
    fm.diffuse_color = (0.55, 0.5, 0.45, 1)
    try:
        fm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.6, 0.56, 0.5, 1)
    except Exception:
        pass
    floor.data.materials.append(fm)
    P = get_co(lo)
    c = Vector(((P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, (P[:, 2].min() + P[:, 2].max()) / 2))
    ext = float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), np.ptp(P[:, 2])))
    cam_d = bpy.data.cameras.new('pv_cam')
    cam_d.lens = 50
    cam = link(bpy.data.objects.new('pv_cam', cam_d))
    dirv = Vector((0.62, -1.0, 0.55)).normalized()
    cam.location = c + dirv * ext * 1.55
    cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sun_d = bpy.data.lights.new('pv_sun', 'SUN')
    sun_d.energy = 3.0
    sun_d.angle = math.radians(6)
    sun = link(bpy.data.objects.new('pv_sun', sun_d))
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-35))
    area_d = bpy.data.lights.new('pv_area', 'AREA')
    area_d.energy = 300 * ext
    area_d.size = 3 * ext
    area = link(bpy.data.objects.new('pv_area', area_d))
    area.location = c + Vector((-1.2, -1.5, 1.4)) * ext
    area.rotation_euler = (c - area.location).to_track_quat('-Z', 'Y').to_euler()
    sc.world.color = (0.35, 0.33, 0.31)
    sc.render.resolution_x, sc.render.resolution_y = 900, 640
    sc.cycles.samples = 96
    sc.cycles.use_denoising = False    # the denoiser smears fabric micro-detail into fake blotches; keep the raw look
    sc.render.film_transparent = False
    for vt in ('AgX', 'Filmic', 'Standard'):
        try:
            sc.view_settings.view_transform = vt
            break
        except Exception:
            continue
    if plane:
        plane.hide_render = True
    sc.render.filepath = os.path.join(PREVIEW_DIR, name + '.png')
    bpy.ops.render.render(write_still=True)
    for o in (floor, cam, sun, area):
        remove(o) if o.type == 'MESH' else bpy.data.objects.remove(o, do_unlink=True)
    if plane:
        plane.hide_render = False


# =================================================================================================
#                                        ASSET HELPERS
# =================================================================================================
def pipe_on(surface, pts, r, mat, name, push=0.3, step=0.006, closed=True, segs=6):
    """Sweep a round cord (piping / welt / seam) along a path snapped onto a surface (BVH nearest)."""
    bvh = BVHTree.FromObject(surface, bpy.context.evaluated_depsgraph_get())
    out = []
    for p in resample(pts, step, closed):
        loc, nrm, _i, _d = bvh.find_nearest(Vector(p))
        if loc is not None:
            out.append(loc + nrm * r * push)
    if len(out) < 4:
        return None
    out = smooth_path(out, 2, closed)
    return sweep(name, out, lambda t: circle(r, segs), closed=closed, mat=mat, cap=not closed)


def ubox(name, size, center, b, n, mat, hi, lo_sub=1, hi_sub=3, deform=None, detail=None):
    """Upholstered / soft box: grid box with support loops → Catmull–Clark (low 0–1, high 2–3 levels)."""
    ob = grid_box(name, size, (0, 0, 0), b=b, n=n, mat=mat)
    subdivide(ob, hi_sub if hi else lo_sub)
    if deform:
        set_co(ob, deform(get_co(ob)))
    if hi and detail:
        detail(ob)
    transform(ob, loc=center)
    return ob


def bbox(objs):
    P = np.concatenate([get_co(o) for o in objs])
    return P.min(axis=0), P.max(axis=0)


def settle(objs, rot=(0, 0, 0), ref=None, x=None, y=None, z=None, ymax=None, ymin=None, zmin=None):
    """Rotate parts, then translate so the reference parts' bbox meets the given targets."""
    for o in objs:
        transform(o, rot=rot)
    mn, mx = bbox(ref or objs)
    c = (mn + mx) / 2
    d = [0.0, 0.0, 0.0]
    if x is not None:
        d[0] = x - c[0]
    if y is not None:
        d[1] = y - c[1]
    if ymax is not None:
        d[1] = ymax - mx[1]
    if ymin is not None:
        d[1] = ymin - mn[1]
    if z is not None:
        d[2] = z - c[2]
    if zmin is not None:
        d[2] = zmin - mn[2]
    for o in objs:
        transform(o, loc=d)
    return objs


def pillow(B, name, w, h, t, mat, rot, place, pressure=1.8, seed=1, piping=True, lo_tris=560, crease=0.0013):
    """Cloth-pressure pillow scaled to (w, h, t), placed with settle(). Piping only on HIGH (baked)."""
    base = sim_pillow(name, w, h, t * 0.58, mat, pressure=pressure, seed=seed)
    P = get_co(base)
    ext = P.max(0) - P.min(0)
    set_co(base, P * np.array([w / ext[0], h / ext[1], t / ext[2]]))
    rim = None
    if piping:
        s = get_attr(base, 'seam')
        R = get_co(base)[s > 0.5]
        rim = [Vector(p) for p in R[np.argsort(np.arctan2(R[:, 1], R[:, 0]))]]
    lo = dup(base, name + '_lo')
    decimate_to(lo, lo_tris)
    hi = dup(base, name + '_hi')
    subdivide(hi, 1)
    detail_fabric(hi, 0.0006, crease, 15.0, seed)
    his = [hi]
    if rim:
        p = pipe_on(hi, rim, 0.0042, mat, name + '_pipe', push=0.15, step=0.007)
        if p:
            his.append(p)
    remove(base)
    settle([lo] + his, rot, ref=[lo], **place)
    B.add([lo], his)
    return lo, his


def lean_rot(lean, roll=0.0, yaw=0.0):
    """three.js pillow (rx = -lean, ry = yaw, rz = roll) → Blender Euler for a flat XY pillow standing up."""
    return (math.radians(90) - lean, -roll, yaw)


def prof_dense(prof, per=4):
    """Smooth a lathe profile (r, z) with Catmull–Rom, keeping the axis end points."""
    if per <= 1:
        return list(prof)
    pts = catmull([(r, z, 0) for (r, z) in prof], per, False)
    return [(max(0.0, p.x), p.y) for p in pts]


def offset_poly(pts, d):
    """Inset (d>0) / outset a CCW polygon along averaged edge normals (convex shapes)."""
    n = len(pts)
    out = []
    for i in range(n):
        p0, p1, p2 = Vector(pts[i - 1]), Vector(pts[i]), Vector(pts[(i + 1) % n])
        e1, e2 = (p1 - p0).normalized(), (p2 - p1).normalized()
        n1, n2 = Vector((e1.y, -e1.x)), Vector((e2.y, -e2.x))
        nn = (n1 + n2).normalized()
        out.append(tuple(p1 - nn * d))
    return out


def plan_slab(name, pts, h, z0, mat, edge=0.004, chamfer=0.0):
    """Slab with an arbitrary convex plan outline, eased top edge, optional knife-edge under-chamfer."""
    def ring(off, z):
        return [(x, y, z) for (x, y) in (offset_poly(pts, off) if off else pts)]
    rings = [ring(edge, z0 + h), ring(edge * 0.3, z0 + h - edge * 0.3), ring(0, z0 + h - edge)]
    if chamfer > 0:
        rings += [ring(0, z0 + h - max(edge * 2, h - chamfer)), ring(chamfer, z0)]
    else:
        rings += [ring(0, z0 + edge), ring(edge, z0)]
    rings.reverse()
    return loft(name, rings, mat)


def arc_shell(name, radius, a0, a1, zbot, ztop_fn, th, mat, hi, cy=0.0, r_top=0.05, r_bot=0.02, end=0.07, lo_n=26):
    """Upholstered wall swept along a horizontal arc (barrel chairs, curved chair backs). Height varies
    with ztop_fn(t); both ends close in a soft rounded nose."""
    n = 72 if hi else lo_n
    zmax = max(ztop_fn(i / 20) for i in range(21))
    zmid = (zbot + zmax) / 2
    path = [(math.cos(a0 + (a1 - a0) * i / n) * radius, cy + math.sin(a0 + (a1 - a0) * i / n) * radius, zmid)
            for i in range(n + 1)]
    cseg = 5 if hi else 3

    def section(t):
        top = ztop_fn(t) - zmid
        bot = zbot - zmid
        hv = th / 2
        e = min(t, 1 - t)
        s = 1.0 if e >= end else max(0.5, math.sqrt(max(0.0, 1 - (1 - e / end) ** 2)))   # blunt rounded nose, never a knife edge
        uc = (top + bot) / 2
        pts = []
        # rounded rectangle in (u = vertical, v = radial): top corners r_top, bottom corners r_bot
        # counter-clockwise in (u, v): each corner centre paired with its own outward quadrant
        # (top-outer 0–90°, bottom-outer 90–180°, bottom-inner 180–270°, top-inner 270–360°)
        for (cu, cv, rr, a0_) in ((top - r_top, hv - r_top, r_top, 0), (bot + r_bot, hv - r_bot, r_bot, 90),
                                  (bot + r_bot, -hv + r_bot, r_bot, 180), (top - r_top, -hv + r_top, r_top, 270)):
            for k in range(cseg + 1):
                a = math.radians(a0_ + 90 * k / cseg)
                pts.append((cu + math.cos(a) * rr, cv + math.sin(a) * rr))
        return [((u - uc) * s + uc, v * s) for (u, v) in pts]

    return sweep(name, path, section, closed=False, mat=mat, cap=True)


# =================================================================================================
#                                           ASSETS
#   Blender frame: x = right, y = back (front of every piece faces −Y), z = up; origin = floor centre
#   of the original procedural group in apartment-tour.html (three.js: X = x, Y = z, Z = −y).
# =================================================================================================
def FAB(seed):
    return lambda o: detail_fabric(o, 0.0006, 0.0009, 14.0, seed)


def build_sofa():
    B = Build()
    F, WD, BR = 'mat_sofa_fabric', 'mat_wood_furniture', 'mat_metal_detail'

    def legs(hi):
        out = []
        for x in (-0.97, 0.0, 0.97):
            for y in (-0.37, 0.37):
                out.append(tapered_leg('leg', x, y, 0.064, 0.024, 0.017, WD, hi, z0=0.016))
                fe = lathe('ferrule', [(0, 0), (0.0182, 0), (0.0192, 0.003), (0.0192, 0.015), (0.017, 0.0165), (0, 0.0165)],
                           20 if hi else 10, BR)
                out.append(transform(fe, loc=(x, y, 0)))
        return out
    B.part(legs)
    B.part(lambda hi: ubox('base', (1.84, 0.95, 0.30), (0, 0, 0.23), (0.04, 0.04, 0.04), (6, 3, 1), F, hi,
                           detail=FAB(1)))

    def arm_shape(P):
        hx, hy, hz = np.abs(P).max(0)
        u, v, t = P[:, 0] / hx, P[:, 1] / hy, P[:, 2] / hz
        P[:, 2] += 0.010 * (1 - u ** 2) * sstep(0.3, 1.0, t)
        P[:, 0] *= 1 - 0.05 * sstep(-0.3, -1.0, t)
        P[:, 1] -= 0.006 * (1 - u ** 2) * (1 - t ** 2) * sstep(0.6, 1.0, -v)
        return P
    arms = {}
    for sx in (-1, 1):
        lo, hi = B.part(lambda hi, sx=sx: ubox('arm', (0.20, 0.95, 0.54), (sx * 1.00, 0, 0.35), (0.07, 0.05, 0.085),
                                               (2, 4, 3), F, hi, deform=arm_shape, detail=FAB(2 + sx)))
        arms[sx] = lo[0]
        s = 0.012
        rim = [(sx * 1.00 + x, -0.475 + s, 0.35 + z) for (x, z) in rrect(0.20 - 2 * s, 0.54 - 2 * s, 0.07, 6)]
        B.add(hi=[pipe_on(hi[0], rim, 0.0045, F, 'arm_welt')])

    def back_shape(P):
        hx, hy, hz = np.abs(P).max(0)
        u, t = P[:, 0] / hx, P[:, 2] / hz
        P[:, 2] += 0.012 * (1 - u ** 2) * sstep(0.4, 1.0, t)
        return P
    B.part(lambda hi: ubox('back', (2.20, 0.24, 0.50), (0, 0.355, 0.55), (0.05, 0.06, 0.08), (8, 2, 3), F, hi,
                           deform=back_shape, detail=FAB(5)))
    seats = []
    dents = [[(0.05, -0.06, 0.13, 0.013)], [(-0.03, -0.03, 0.15, 0.017)], [(0.04, -0.09, 0.12, 0.009)]]
    for i in range(3):
        cx = (i - 1) * 0.60
        lo, hi = B.part(lambda hi, i=i, cx=cx: cushion('seat', (0.594, 0.715, 0.17), (cx, -0.1225, 0.465), F, b=0.045,
                                                        n=(5, 6, 2), crown=0.016, bulge=0.008, dents=dents[i],
                                                        sub=3 if hi else 1, piping=hi, sag_front=0.004, seed=i))
        seats.append(lo[0])
    backs = []
    for i, x in enumerate((-0.60, 0.0, 0.60)):
        lo = cushion('backcushion', (0.585, 0.47, 0.17), (0, 0, 0), F, b=0.05, n=(5, 5, 2), crown=0.026, bulge=0.012,
                     sub=1, piping=False, seed=10 + i)
        hi = cushion('backcushion', (0.585, 0.47, 0.17), (0, 0, 0), F, b=0.05, n=(5, 5, 2), crown=0.026, bulge=0.012,
                     sub=3, piping=True, seed=10 + i)
        settle(lo + hi, lean_rot(0.21, (i - 1) * 0.01, (i - 1) * -0.012), ref=lo[:1], x=x, ymax=0.262, zmin=0.53)
        B.add(lo, hi)
        backs.append(lo[0])
    front = bbox(backs)[0][1]
    for (nm, m, w, h, t, x, rot, sd) in (('pillow_rust', 'mat_pillow_accent', 0.48, 0.46, 0.17, -0.63, lean_rot(0.30, 0.05, 0.22), 21),
                                         ('pillow_sage', 'mat_pillow_accent2', 0.46, 0.44, 0.16, -0.27, lean_rot(0.27, -0.04, -0.08), 22),
                                         ('pillow_velvet', 'mat_pillow_velvet', 0.44, 0.44, 0.16, 0.56, lean_rot(0.29, 0.03, -0.20), 23)):
        pillow(B, nm, w, h, t, m, rot, dict(x=x, ymax=front + 0.075, zmin=0.535), pressure=2.2, seed=sd,
               piping=(m != 'mat_pillow_velvet'), lo_tris=520, crease=0.0008 if 'velvet' in nm else 0.0013)
    # knit throw spilling over the right arm (cloth simulation against the low-poly upholstery)
    M = Matrix.Translation((0.90, -0.25, 0.70)) @ Matrix.Rotation(0.08, 4, 'Z')
    th = cloth_drop('throw', 1.05, 0.42, 0.016 if not FAST else 0.03, M, [arms[1], seats[2]],
                    26, 'mat_throw_knit', bending=0.12, mass=0.30, friction=9.0, tension=16, quality=8)
    B.cloth(th, 1100, detail=lambda o: detail_knit(o, 0.0024, 0.024, 'kx'), thick=0.008, offset=0.0)
    finalize('sofa', B, 11500, tex=1024, notes='hero: cloth-sim pillows + knit throw, piping & welts baked')


SEAT_A, SEAT_B, SEAT_C = 0.243, 0.312, -0.0675     # barrel-chair seat: half width, half depth, centre offset (front = −Y)


def build_armchair():
    B = Build()
    F = 'mat_chair_fabric'
    B.part(lambda hi: lathe('disc', prof_dense([(0, 0), (0.225, 0), (0.238, 0.006), (0.242, 0.02), (0.234, 0.032), (0.222, 0.036), (0, 0.036)], 3 if hi else 1),
                            96 if hi else 40, 'mat_metal_detail'))

    def drum(hi):
        prof = [(0, 0.036), (0.33, 0.036), (0.385, 0.045), (0.40, 0.075), (0.40, 0.29), (0.392, 0.318), (0.37, 0.33), (0, 0.33)]
        ob = lathe('drum', prof_dense(prof, 4 if hi else 1), 128 if hi else 64, F)
        if hi:
            detail_fabric(ob, 0.0007, 0.001, 13.0, 31)
        return ob
    B.part(drum)
    B.part(lambda hi: arc_shell('shell', 0.335, math.radians(90 - 116), math.radians(90 + 116), 0.30,
                                lambda t: 0.555 + 0.065 * math.sin(math.pi * t) ** 0.6, 0.175, F, hi,
                                r_top=0.07, r_bot=0.03, end=0.07, lo_n=44))

    def seat(hi):
        prof = [(0, 0.33), (0.30, 0.33), (0.325, 0.338), (0.336, 0.358), (0.336, 0.418), (0.326, 0.44), (0.30, 0.449), (0.16, 0.456), (0, 0.457)]
        ob = lathe('seat', prof_dense(prof, 5 if hi else 1), 128 if hi else 72, F)
        P = get_co(ob)
        rr = np.hypot(P[:, 0], P[:, 1] + 0.03)
        P[:, 2] -= 0.012 * np.exp(-(rr / 0.15) ** 2) * (P[:, 2] > 0.44)
        # oval seat: sides and back tuck inside the shell's inner face (r 0.2475), front runs out to the drum
        # edge like a real barrel chair — no cushion volume buried inside the upholstered wall
        P[:, 0] *= SEAT_A / 0.336
        P[:, 1] = P[:, 1] * (SEAT_B / 0.336) + SEAT_C
        set_co(ob, P)
        out = [ob]
        if hi:
            detail_fabric(ob, 0.0006, 0.0011, 15.0, 33)
            for z in (0.343, 0.434):
                ring = [(math.cos(a) * SEAT_A, math.sin(a) * SEAT_B + SEAT_C, z) for a in np.linspace(0, 2 * math.pi, 120, endpoint=False)]
                out.append(pipe_on(ob, ring, 0.0045, F, 'seat_pipe'))
        return out
    B.part(seat)
    pillow(B, 'lumbar', 0.38, 0.30, 0.14, 'mat_pillow_terra', lean_rot(0.32), dict(x=0.0, ymax=0.255, zmin=0.43),
           pressure=2.0, seed=41, lo_tris=520)
    finalize('armchair', B, 6000, tex=512, notes='barrel shell + crowned cushion with welts, brass disc base')


def build_coffee_table():
    B = Build()
    top = [(0, 0.355), (0.44, 0.355), (0.458, 0.358), (0.468, 0.366), (0.471, 0.375), (0.468, 0.385), (0.458, 0.392), (0.442, 0.395), (0, 0.395)]
    B.part(lambda hi: lathe('top', prof_dense(top, 4 if hi else 2), 128 if hi else 64, 'mat_stone_top'), flat_normal=True)
    ped = [(0, 0), (0.30, 0), (0.302, 0.01), (0.285, 0.045), (0.245, 0.13), (0.228, 0.20), (0.245, 0.27), (0.285, 0.325), (0.30, 0.355), (0, 0.355)]

    def lobes(t, z, r):
        if r < 0.05:
            return r
        k = float(sstep(0.0, 0.02, z) * sstep(0.355, 0.33, z))
        return r * (1 + 0.075 * k * math.cos(6 * t + 2.4 * z / 0.355 * math.pi))
    B.part(lambda hi: lathe('pedestal', prof_dense(ped, 4 if hi else 2), 144 if hi else 54, 'mat_stone_base', rfun=lobes))
    finalize('coffee_table', B, 3800, tex=512, contact_margin=0.3, notes='bullnose stone disc on twisted fluted pedestal')


def build_dining_table():
    B = Build()
    B.part(lambda hi: rounded_slab('top', 1.80, 0.90, 0.04, 0.72, 'mat_wood_furniture', r_plan=0.06, edge=0.004,
                                   chamfer=0.022, n=12 if hi else 6))

    def legs(hi):
        out = []
        for sx in (-1, 1):
            rings = []
            nz = 18 if hi else 6
            for k in range(nz + 1):
                f = k / nz
                z = 0.012 + (0.72 - 0.012) * f
                wy = 0.46 + (0.64 - 0.46) * f ** 1.6
                wx = 0.075 + 0.015 * f
                rings.append([(sx * 0.62 + x, y, z) for (x, y) in rrect(wx, wy, wx / 2 - 0.001, 8 if hi else 4)])
            out.append(loft('leg', rings, 'mat_wood_furniture'))
            out.append(plan_slab('sabot', [(sx * 0.62 + x, y) for (x, y) in rrect(0.08, 0.465, 0.039, 8 if hi else 4)],
                                 0.012, 0.0, 'mat_metal_detail', edge=0.002))
        return out
    B.part(legs)
    finalize('dining_table', B, 2500, tex=512, contact_margin=0.3, notes='knife-edge oak top, tapered stadium legs on brass sabots')


def build_dining_chair():
    B = Build()
    W, F = 'mat_wood_furniture', 'mat_chair_fabric'

    def legs(hi):
        out = []
        for (x, y, sy) in ((-0.19, -0.17, -0.03), (0.19, -0.17, -0.03), (-0.18, 0.17, 0.035), (0.18, 0.17, 0.035)):
            out.append(tapered_leg('leg', x, y, 0.44, 0.016, 0.011, W, hi, splay=(math.copysign(0.01, x), sy)))
        for sx in (-0.15, 0.15):
            out.append(tapered_leg('post', sx, 0.17, 0.11, 0.012, 0.012, W, hi, z0=0.465))
        return out
    B.part(legs)
    B.part(lambda hi: rounded_slab('seatframe', 0.46, 0.44, 0.03, 0.44, W, r_plan=0.04, edge=0.004, n=8 if hi else 4))
    B.part(lambda hi: cushion('seat', (0.47, 0.45, 0.075), (0, -0.01, 0.5075), F, b=0.032, n=(4, 4, 1), crown=0.012,
                              bulge=0.006, dents=[(0, -0.04, 0.12, 0.008)], sub=3 if hi else 1, piping=hi, seed=51))
    B.part(lambda hi: arc_shell('back', 0.25, 0.42, math.pi - 0.42, 0.53,
                                lambda t: 0.73 + 0.055 * math.sin(math.pi * t) ** 0.8, 0.048, F, hi, cy=-0.03,
                                r_top=0.022, r_bot=0.018, end=0.10))
    finalize('dining_chair', B, 3500, tex=512, contact_margin=0.2, notes='upholstered seat + curved shell back, splayed oak legs')


def build_stool():
    B = Build()
    K, L, W = 'mat_metal_black', 'mat_leather', 'mat_wood_furniture'

    def frame(hi):
        out = []
        sg = 12 if hi else 8
        for sx in (-1, 1):
            for sy in (-1, 1):
                out.append(tube('leg', [(sx * 0.14, sy * 0.12, 0.62), (sx * 0.17, sy * 0.15, 0.0)], 0.011, K, segs=sg))
        ring = [(x, y, 0.26) for (x, y) in rrect(0.335, 0.295, 0.05, 6)]
        out.append(sweep('footrest', resample(ring, 0.01 if hi else 0.03, True), lambda t: circle(0.0085, sg), closed=True,
                         mat='mat_metal_detail'))
        for sx in (-0.15, 0.15):
            out.append(tube('post', [(sx, 0.155, 0.64), (sx, 0.165, 0.76), (sx * 1.02, 0.172, 0.86)], 0.009, K, segs=sg,
                            per_seg=4))
        return out
    B.part(frame)
    B.part(lambda hi: rounded_slab('pan', 0.40, 0.36, 0.03, 0.612, W, r_plan=0.07, edge=0.004, n=8 if hi else 4))

    def seat(hi):
        parts = cushion('seat', (0.385, 0.345, 0.055), (0, 0.004, 0.6695), L, b=0.035, n=(4, 4, 1), crown=0.004,
                        bulge=0.004, dents=[(0, 0.0, 0.11, 0.006)], sub=3 if hi else 1, piping=hi, seed=61)
        if hi:
            detail_leather(parts[0])
        return parts
    B.part(seat)
    B.part(lambda hi: arc_shell('backrest', 0.30, math.radians(90 - 33), math.radians(90 + 33), 0.835,
                                lambda t: 0.905, 0.022, W, hi, cy=-0.13, r_top=0.008, r_bot=0.008, end=0.12))
    finalize('stool', B, 3000, tex=512, contact_margin=0.18, notes='leather saddle with welt, black splayed frame, brass footrest')


def build_espresso():
    B = Build()
    S, K, E = 'mat_steel', 'mat_metal_black', 'mat_espresso_body'

    def body(hi):
        out = [ubox('body', (0.30, 0.34, 0.34), (0, 0, 0.19), (0.03, 0.03, 0.03), (3, 3, 3), E, hi, lo_sub=1, hi_sub=2)]
        for (x, y) in ((-0.12, -0.14), (0.12, -0.14), (-0.12, 0.14), (0.12, 0.14)):
            out.append(transform(lathe('foot', [(0, 0), (0.012, 0), (0.013, 0.018), (0.0, 0.02)], 16 if hi else 8, K), loc=(x, y, 0)))
        out.append(ubox('tray', (0.28, 0.30, 0.008), (0, 0, 0.364), (0.002, 0.002, 0.002), (1, 1, 1), S, hi, lo_sub=0, hi_sub=2))
        for sx in (-0.13, 0.13):
            out.append(ubox('rail', (0.008, 0.30, 0.03), (sx, 0, 0.38), (0.002, 0.003, 0.003), (1, 1, 1), S, hi, lo_sub=0, hi_sub=2))
        out.append(ubox('head', (0.09, 0.06, 0.06), (0, -0.19, 0.27), (0.01, 0.01, 0.01), (1, 1, 1), S, hi, lo_sub=0, hi_sub=2))
        out.append(transform(lathe('group', prof_dense([(0, 0), (0.032, 0), (0.035, 0.012), (0.035, 0.03), (0, 0.03)], 2 if hi else 1), 32 if hi else 14, S), loc=(0, -0.20, 0.21)))
        out.append(tube('handle', [(0, -0.22, 0.225), (0, -0.29, 0.215), (0, -0.36, 0.205)], 0.011, K, segs=12 if hi else 8, per_seg=4))
        drip = ubox('drip', (0.27, 0.13, 0.02), (0, -0.23, 0.03), (0.006, 0.006, 0.004), (2, 1, 1), S, hi, lo_sub=0, hi_sub=2)
        if hi:
            detail_grooves(drip, 1, 0.019, 0.0018, 0.0022, mask=lambda P: (P[:, 2] > 0.035) * 1.0)
        out.append(drip)
        for gx in (-0.075, 0.075):
            bez = lathe('bezel', [(0, 0), (0.03, 0), (0.031, 0.006), (0.027, 0.012), (0.025, 0.012), (0, 0.01)], 32 if hi else 16, S)
            transform(bez, loc=(gx, -0.17, 0.315), rot=(math.radians(90), 0, 0))
            face = lathe('face', [(0, 0), (0.025, 0), (0.025, 0.002), (0, 0.002)], 32 if hi else 16, 'mat_gauge_face')
            transform(face, loc=(gx, -0.178, 0.315), rot=(math.radians(90), 0, 0))
            ndl = grid_box('needle', (0.002, 0.001, 0.018), (gx, -0.181, 0.32), b=(0, 0, 0), n=(1, 1, 1), mat=K)
            out += [bez, face, ndl]
        out.append(tube('wand', [(0.12, -0.17, 0.29), (0.135, -0.23, 0.22), (0.135, -0.25, 0.12)], 0.005, S, segs=10 if hi else 6, per_seg=6))
        lever = ubox('lever', (0.012, 0.012, 0.05), (0, 0, 0), (0.004, 0.004, 0.004), (1, 1, 1), 'mat_metal_detail', hi, lo_sub=0, hi_sub=2)
        transform(lever, rot=(0, 0.3, 0))
        transform(lever, loc=(-0.12, -0.18, 0.29))
        out.append(lever)
        cup = [(0, 0), (0.022, 0), (0.028, 0.012), (0.03, 0.05), (0.027, 0.05), (0.025, 0.014), (0, 0.012)]
        for (x, y, z) in ((0, -0.22, 0.04), (-0.06, 0.03, 0.368), (0.06, 0.03, 0.368)):   # resting on drip tray / cup-warmer tray tops
            out.append(transform(lathe('cup', prof_dense(cup, 2) if hi else cup, 28 if hi else 14, 'mat_ceramic'), loc=(x, y, z)))
        return out
    B.part(body)
    finalize('espresso', B, 4500, tex=512, contact_margin=0.12, contact_dist=0.2, notes='dual-gauge machine, grooved drip tray, steam wand')


def build_pendant():
    B = Build()

    def globe(hi):
        prof = []
        for k in range(15):
            a = -math.pi / 2 + (math.pi * 0.93) * k / 14
            prof.append((0.14 * math.cos(a), 0.14 * math.sin(a)))
        prof = [(0, -0.14)] + prof[1:] + [(0.034, 0.132), (0.03, 0.134), (0, 0.128)]
        return lathe('globe', prof_dense(prof, 3) if hi else prof, 96 if hi else 40, 'mat_opal_glass',
                     rfun=lambda t, z, r: r * (1 + 0.018 * math.cos(24 * t) * (1 - (z / 0.14) ** 2)) if r > 0.02 else r)
    B.part(globe)
    B.part(lambda hi: lathe('collar', prof_dense([(0, 0.125), (0.04, 0.125), (0.043, 0.135), (0.036, 0.165), (0.008, 0.175), (0, 0.175)], 3 if hi else 1), 40 if hi else 18, 'mat_metal_detail'))
    B.part(lambda hi: lathe('cord', [(0, 0.17), (0.003, 0.17), (0.003, 0.88), (0, 0.88)], 8 if hi else 6, 'mat_cord'))
    B.part(lambda hi: lathe('canopy', prof_dense([(0, 0.872), (0.055, 0.872), (0.062, 0.886), (0.062, 0.90), (0, 0.90)], 2 if hi else 1), 48 if hi else 20, 'mat_metal_detail'))
    finalize('pendant_island', B, 2500, tex=512, contact=False, floor_z=None, notes='ribbed opal globe, brass collar & canopy (origin = globe centre)')


def build_nightstand():
    B = Build()
    W, K = 'mat_wood_furniture', 'mat_metal_black'

    def case(hi):
        sub = 2 if hi else 0
        out = [
            ubox('top', (0.44, 0.40, 0.025), (0, 0, 0.5175), (0.004, 0.004, 0.004), (2, 2, 1), W, hi, 0, sub),
            ubox('side', (0.025, 0.40, 0.385), (-0.2075, 0, 0.3125), (0.004, 0.004, 0.004), (1, 2, 2), W, hi, 0, sub),
            ubox('side', (0.025, 0.40, 0.385), (0.2075, 0, 0.3125), (0.004, 0.004, 0.004), (1, 2, 2), W, hi, 0, sub),
            ubox('bottom', (0.39, 0.40, 0.025), (0, 0, 0.1225), (0.003, 0.003, 0.003), (2, 2, 1), W, hi, 0, sub),
            ubox('back', (0.39, 0.015, 0.36), (0, 0.1925, 0.315), (0.002, 0.002, 0.002), (1, 1, 1), W, hi, 0, sub),
            ubox('shelf', (0.39, 0.37, 0.018), (0, 0.01, 0.318), (0.003, 0.003, 0.003), (2, 2, 1), W, hi, 0, sub),
            ubox('drawer', (0.386, 0.022, 0.168), (0, -0.189, 0.418), (0.003, 0.003, 0.003), (2, 1, 2), W, hi, 0, sub),
            ubox('plinth', (0.36, 0.30, 0.11), (0, 0.01, 0.055), (0.004, 0.004, 0.004), (1, 1, 1), K, hi, 0, sub),
        ]
        knob = lathe('knob', prof_dense([(0, 0), (0.009, 0), (0.007, 0.01), (0.016, 0.018), (0.014, 0.024), (0, 0.026)], 3 if hi else 1), 28 if hi else 12, 'mat_metal_detail')
        transform(knob, rot=(math.radians(90), 0, 0))
        transform(knob, loc=(0, -0.2, 0.42))
        out.append(knob)
        return out
    B.part(case)

    def lamp(hi):
        base = [(0, 0), (0.07, 0), (0.09, 0.04), (0.11, 0.135), (0.06, 0.27), (0.025, 0.30), (0, 0.30)]

        def rib(t, z, r):
            return r * (1 + 0.035 * math.cos(16 * t) * float(sstep(0.03, 0.08, z) * sstep(0.28, 0.24, z))) if r > 0.02 else r
        out = [lathe('lampbase', prof_dense(base, 4 if hi else 2), 96 if hi else 32, 'mat_ceramic_matte', rfun=rib),
               lathe('neck', [(0, 0.30), (0.007, 0.30), (0.006, 0.38), (0, 0.38)], 12 if hi else 8, 'mat_metal_detail')]
        shade = lathe('shade', [(0.15, 0.36), (0.1275, 0.56)], 64 if hi else 28, 'mat_lamp_shade', close_top=False, close_bottom=False)
        solidify(shade, 0.003, 0.0, rim=True)
        out.append(shade)
        for (r, z) in ((0.1505, 0.362), (0.128, 0.558)):
            out.append(sweep('ring', [(math.cos(a) * r, math.sin(a) * r, z) for a in np.linspace(0, 2 * math.pi, 64 if hi else 24, endpoint=False)],
                             lambda t: circle(0.0025, 6 if hi else 4), closed=True, mat='mat_metal_detail'))
        out.append(lathe('bulb', prof_dense([(0, 0.375), (0.02, 0.38), (0.035, 0.41), (0.02, 0.44), (0, 0.445)], 2), 20 if hi else 12, 'mat_bulb'))
        for o in out:
            transform(o, loc=(0.10, 0.05, 0.53))
        return out
    B.part(lamp)
    finalize('nightstand', B, 4500, tex=512, contact_margin=0.2, notes='drawer + open niche, recessed plinth, ribbed ceramic reading lamp')


def fold_over(ob, nx, ny, kf, rf):
    """Fold the head end (rows with ky > kf) of a simulated duvet back over itself with a round fold of
    radius rf — the flap rests on the main layer, exactly one duvet thickness above it."""
    P = get_co(ob).reshape(ny + 1, nx + 1, 3)
    ky = get_attr(ob, 'ky').reshape(ny + 1, nx + 1)[:, 0]
    dU = np.gradient(P, axis=1)
    dV = np.gradient(P, axis=0)
    N = np.cross(dU, dV)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    T = dV / np.maximum(np.linalg.norm(dV, axis=2, keepdims=True), 1e-9)
    step = ky[1] - ky[0]

    def row(A, jf):
        jf = clamp(jf, 0, ny - 1e-6)
        j0 = int(math.floor(jf))
        a = jf - j0
        return A[j0] * (1 - a) + A[min(j0 + 1, ny)] * a
    jf = (kf - ky[0]) / step
    Sf, Nf, Tf = row(P, jf), row(N, jf), row(T, jf)
    Q = P.copy()
    for j in range(ny + 1):
        d = ky[j] - kf
        if d <= 0:
            continue
        if d < math.pi * rf:
            th = d / rf
            Q[j] = Sf + Nf * rf * (1 - math.cos(th)) + Tf * rf * math.sin(th)
        else:
            jj = jf - (d - math.pi * rf) / step
            Q[j] = row(P, jj) + row(N, jj) * 2 * rf
    set_co(ob, Q.reshape(-1, 3))
    return ob


def build_bed(name, w, l, head_h, double, budget, tex):
    B = Build()
    FR, HB, LN = 'mat_bed_frame', 'mat_headboard', 'mat_bed_linen'
    B.part(lambda hi: ubox('plinth', (w - 0.12, l - 0.12, 0.07), (0, 0, 0.035), (0.005, 0.005, 0.005), (1, 1, 1), 'mat_metal_black', hi, 0, 2))
    fr_lo, fr_hi = B.part(lambda hi: ubox('frame', (w, l, 0.24), (0, 0, 0.19), (0.03, 0.03, 0.03), (6, 10, 2), FR, hi,
                                          detail=FAB(71) if double else None))
    if double:
        s = 0.008
        B.add(hi=[pipe_on(fr_hi[0], [(x, y, 0.31 - s) for (x, y) in rrect(w - 2 * s, l - 2 * s, 0.03, 6)], 0.0045, FR, 'frame_welt')])
    B.part(lambda hi: ubox('headpanel', (w + 0.06, 0.05, head_h + 0.02), (0, l / 2 + 0.07, 0.07 + (head_h + 0.02) / 2),
                           (0.02, 0.015, 0.02), (4, 1, 3), FR, hi))
    n = max(3, round((w + 0.04) / 0.24))
    cw = (w + 0.04) / n

    def channel_shape(P):
        hx, hy, hz = np.abs(P).max(0)
        u, v, t = P[:, 0] / hx, P[:, 1] / hy, P[:, 2] / hz
        P[:, 1] -= 0.014 * (1 - u ** 2) * sstep(0.0, 1.0, -v) * (1 - t ** 8)
        P[:, 2] += 0.008 * (1 - u ** 2) * sstep(0.5, 1.0, t)
        return P
    for i in range(n):
        x = -(w + 0.04) / 2 + cw * (i + 0.5)
        B.part(lambda hi, x=x, i=i: ubox('channel', (cw + 0.012, 0.10, head_h - 0.04), (x, l / 2 + 0.035, 0.08 + head_h / 2),
                                         (cw * 0.36, 0.03, 0.05), (2, 1, 4), HB, hi, deform=channel_shape, detail=FAB(80 + i)))
    m_lo, m_hi = B.part(lambda hi: ubox('mattress', (w - 0.06, l - 0.08, 0.20), (0, -0.01, 0.41), (0.05, 0.05, 0.05),
                                        (6, 10, 2), LN, hi, detail=FAB(90)))
    s = 0.011
    for zs in (0.51 - s, 0.31 + s):
        B.add(hi=[pipe_on(m_hi[0], [(x, y - 0.01, zs) for (x, y) in rrect(w - 0.06 - 2 * s, l - 0.08 - 2 * s, 0.05, 6)], 0.004, LN, 'mattress_pipe')])
    # ---- duvet: dropped cloth, then the head end folded back over itself (turn-down)
    thick = 0.042 if double else 0.036
    y0 = -l / 2 - 0.20
    y_fold = l / 2 - (0.78 if double else 0.70)
    y1 = y_fold + 0.30
    res = (0.034 if double else 0.03) if not FAST else 0.06
    W_ = w + 0.36
    ty = (y0 + y1) / 2
    duv = cloth_drop('duvet', W_, y1 - y0, res, Matrix.Translation((0, ty, 0.57)), [m_lo[0], fr_lo[0]], 34, 'mat_duvet',
                     bending=0.9, mass=0.35, friction=8.0, tension=18, shear=8, quality=7)
    nx, ny = max(4, int(W_ / res)), max(4, int((y1 - y0) / res))
    fold_over(duv, nx, ny, y_fold - ty, thick)
    d_lo, _ = B.cloth(duv, 2600 if double else 1500, detail=lambda o: detail_quilt(o, 0.0055, 0.25, 'ky', 0.003),
                      thick=thick, offset=1.0)
    # ---- pillows (three.js layout of the original bed(): rx = −lean, positions from the head board)
    if double:
        for sx in (-1, 1):
            pillow(B, 'euro', 0.62, 0.50, 0.18, 'mat_pillow_euro', lean_rot(0.15, sx * 0.02), dict(x=sx * 0.40, y=l / 2 - 0.165, zmin=0.495), pressure=1.8, seed=100 + sx, lo_tris=560)
            pillow(B, 'sleep', 0.70, 0.44, 0.16, 'mat_pillow_white', lean_rot(0.28, -sx * 0.03), dict(x=sx * 0.40, y=l / 2 - 0.35, zmin=0.497), pressure=1.7, seed=110 + sx, lo_tris=560, piping=False)
            pillow(B, 'velvet', 0.42, 0.42, 0.14, 'mat_pillow_velvet', lean_rot(0.32, sx * 0.05, -sx * 0.12), dict(x=sx * 0.30, y=l / 2 - 0.50, zmin=0.50), pressure=2.2, seed=120 + sx, lo_tris=480, piping=False, crease=0.0008)
        pillow(B, 'lumbar', 0.56, 0.26, 0.14, 'mat_pillow_lumbar', lean_rot(0.25), dict(x=0.0, y=l / 2 - 0.68, zmin=0.505), pressure=2.0, seed=131, lo_tris=480)
        th = cloth_drop('throw', w + 0.55, 0.45, 0.02 if not FAST else 0.05,
                        Matrix.Translation((0.14, -(l / 2 - 0.144), 0.70)) @ Matrix.Rotation(0.03, 4, 'Z'),
                        [d_lo, fr_lo[0]], 36, 'mat_throw_knit', bending=0.25, mass=0.3, friction=9.0, tension=16, quality=7)
        B.cloth(th, 1100, detail=lambda o: detail_knit(o, 0.0024, 0.024, 'ky'), thick=0.014, offset=1.0)
    else:
        pillow(B, 'sleep', w - 0.22, 0.46, 0.16, 'mat_pillow_white', lean_rot(0.28), dict(x=0.0, y=l / 2 - 0.30, zmin=0.497), pressure=1.7, seed=141, lo_tris=560, piping=False)
        pillow(B, 'accent', 0.38, 0.34, 0.13, 'mat_pillow_accent', lean_rot(0.35, 0.0, 0.2), dict(x=0.12, y=l / 2 - 0.50, zmin=0.50), pressure=2.2, seed=142, lo_tris=480)
    finalize(name, B, budget, tex=tex, contact_margin=0.25, notes='channel-tufted headboard, cloth-sim duvet with turn-down fold, layered pillows')


# ------------------------------------------------------------------------------------- curtains
# (along, a0, a1, perp, kind, folds per metre, amplitude, seed) — world coordinates of the tour
CURTAINS = [
    ('z', 3.62, 4.70, 0.095, 'sheer', 9, 0.02, 11), ('z', 3.98, 4.72, 0.16, 'blackout', 7, 0.028, 12),
    ('x', 0.30, 0.92, 7.605, 'sheer', 9, 0.02, 13), ('x', 2.98, 3.62, 7.605, 'sheer', 9, 0.02, 14),
    ('x', 0.28, 0.72, 7.66, 'linen', 7, 0.025, 15), ('x', 3.20, 3.64, 7.66, 'linen', 7, 0.025, 16),
    ('x', 6.16, 6.66, 6.30, 'blackout', 7, 0.028, 17), ('x', 8.34, 8.78, 6.30, 'blackout', 7, 0.028, 18),
    ('x', 6.30, 6.95, 6.365, 'sheer', 9, 0.018, 19), ('x', 8.98, 9.50, 6.30, 'blackout', 7, 0.028, 20),
    ('x', 11.40, 11.90, 6.30, 'blackout', 7, 0.028, 21), ('x', 9.10, 9.85, 6.365, 'sheer', 9, 0.018, 22),
    ('x', 11.05, 11.80, 6.365, 'sheer', 9, 0.018, 23),
]
CURTAIN_MAT = {'sheer': 'mat_curtain_sheer', 'blackout': 'mat_curtain_blackout', 'linen': 'mat_curtain_linen'}


def curtain_panel(k, along, a0, a1, perp, kind, fpm, amp, seed, hi, top=2.665, bottom=0.015):
    w, h = a1 - a0, top - bottom
    n = max(2, round(w * fpm))
    R = random.Random(seed)
    ph = R.random() * 6.28
    nu, nv = n * (20 if hi else 6), (72 if hi else 10)
    verts, faces, au, av = [], [], [], []
    for j in range(nv + 1):
        v = j / nv
        vm = v * h
        head = float(sstep(0.0, 0.11, vm))
        for i in range(nu + 1):
            u = i / nu
            phi = u * n * 2 * math.pi + ph + 0.35 * math.sin(v * 2.1 + seed) * v
            A = amp * (0.62 + 0.55 * v ** 1.2) * (0.45 + 0.55 * head)
            s = math.sin(phi)
            wave = math.copysign(abs(s) ** (0.55 + 0.45 * head), s)
            d = A * (wave + 0.2 * math.sin(2.7 * phi + 1.3 + seed))
            if hi:
                d += 0.0011 * noise.noise(Vector((u * w * 9.0, vm * 3.0, seed)))
                d -= 0.0016 * math.exp(-((vm - 0.095) / 0.004) ** 2)
                d += 0.0012 * math.exp(-((h - vm - 0.045) / 0.006) ** 2)
            edge = math.sin(math.pi * u)
            a = a0 + u * w + 0.004 * math.cos(phi) * v * edge
            wy = top - vm
            if along == 'z':
                wx, wz = perp + d, a
            else:
                wx, wz = a, perp + d
            verts.append((wx, -wz, wy))
            au.append(k * 1.3 + u * w)
            av.append(v * h)
    for j in range(nv):
        for i in range(nu):
            a_ = j * (nu + 1) + i
            faces.append((a_, a_ + nu + 1, a_ + nu + 2, a_ + 1))
    ob = new_obj('curtain_%d' % k, verts, faces, CURTAIN_MAT[kind])
    set_attr(ob, 'au', au)
    set_attr(ob, 'av', av)
    return ob


def build_curtains():
    B = Build()
    for k, c in enumerate(CURTAINS):
        B.part(lambda hi, k=k, c=c: curtain_panel(k, *c, hi))
    finalize('curtains', B, 9000, tex=1024, contact=False, floor_z=None, smooth_angle=80,
             notes='13 panels in world space: pinch-pleat heading, gravity-flared folds, hem; sheer = no shadow')


# ------------------------------------------------------------------------------------ kitchen / bath
def build_faucet():
    B = Build()
    BR = 'mat_metal_detail'

    def parts(hi):
        sg = 16 if hi else 10
        out = [lathe('base', prof_dense([(0, 0), (0.03, 0), (0.03, 0.006), (0.027, 0.016), (0.016, 0.02), (0, 0.02)], 2 if hi else 1), 40 if hi else 18, BR)]
        path = catmull([(0, 0, 0.012), (0, 0, 0.211), (0, 0.03, 0.361), (0, 0.11, 0.401), (0, 0.19, 0.361), (0, 0.22, 0.281)], 12 if hi else 5)
        out.append(sweep('spout', path, lambda t: circle(0.014, sg), closed=False, mat=BR))
        out.append(transform(lathe('aerator', prof_dense([(0, 0), (0.016, 0), (0.0165, 0.022), (0.014, 0.024), (0, 0.024)], 2 if hi else 1), 32 if hi else 14, BR), loc=(0, 0.22, 0.26)))
        out.append(tube('lever', [(0.012, 0, 0.07), (0.05, 0, 0.11), (0.11, 0, 0.126)], 0.006, BR, segs=sg, per_seg=5))
        return out
    B.part(parts)
    finalize('faucet_kitchen', B, 1500, tex=512, contact=False, floor_z=0.0, notes='brass gooseneck with side lever')


def build_vessel():
    B = Build()
    prof = [(0, 0), (0.07, 0), (0.075, 0.004), (0.12, 0.018), (0.165, 0.05), (0.186, 0.095), (0.19, 0.125),
            (0.188, 0.129), (0.183, 0.130), (0.179, 0.127), (0.176, 0.10), (0.16, 0.06), (0.11, 0.028),
            (0.04, 0.017), (0.025, 0.016), (0.02, 0.012), (0, 0.012)]
    B.part(lambda hi: lathe('bowl', prof_dense(prof, 3 if hi else 1), 128 if hi else 48, 'mat_ceramic'))

    def drain(hi):
        ob = lathe('drain', [(0, 0.0125), (0.021, 0.0125), (0.022, 0.0145), (0, 0.0148)], 40 if hi else 16, 'mat_steel')
        if hi:
            P = get_co(ob)
            ang = np.arctan2(P[:, 1], P[:, 0])
            rr = np.hypot(P[:, 0], P[:, 1])
            P[:, 2] -= 0.0015 * (np.cos(ang * 8) > 0.6) * (rr > 0.006) * (rr < 0.016)
            set_co(ob, P)
        return ob
    B.part(drain)
    finalize('vessel_sink', B, 1800, tex=512, contact_margin=0.12, contact_dist=0.18, notes='thin-wall vessel, rolled rim, slotted drain')


def build_toilet():
    B = Build()
    plan = [(x, y - 0.265) for (x, y) in superellipse(0.18, 0.265, 2.7, 44, 0.12)]
    plan = [(x, min(y, -0.004)) for (x, y) in plan]

    def bowl(hi):
        rings = []
        for (z, s) in ((0.25, 0.60), (0.262, 0.78), (0.285, 0.90), (0.32, 0.975), (0.35, 1.0), (0.50, 1.0), (0.522, 0.992), (0.53, 0.975)):
            rings.append([(x * s, (y + 0.265) * s - 0.265, z) for (x, y) in plan])
        ob = loft('bowl', rings, 'mat_ceramic')
        if hi:
            subdivide(ob, 1)
        return ob
    B.part(bowl)
    B.part(lambda hi: plan_slab('seat', offset_poly(plan, 0.004), 0.02, 0.53, 'mat_seat', edge=0.004))
    B.part(lambda hi: plan_slab('lid', offset_poly(plan, 0.008), 0.024, 0.551, 'mat_seat', edge=0.006))

    def hinges(hi):
        out = []
        for sx in (-0.085, 0.085):
            hng = lathe('hinge', [(0, 0), (0.011, 0), (0.011, 0.03), (0, 0.03)], 16 if hi else 8, 'mat_steel')
            transform(hng, rot=(0, math.radians(90), 0))
            out.append(transform(hng, loc=(sx - 0.015, -0.035, 0.556)))
        return out
    B.part(hinges)
    finalize('toilet', B, 2500, tex=512, contact_margin=0.15, notes='wall-hung, rimless egg bowl, soft-close seat (origin = wall plane)')


def build_bar_cart():
    B = Build()
    BR, ST = 'mat_metal_detail', 'mat_stone_top'

    def frame(hi):
        sg = 12 if hi else 8
        out = []
        for sx in (-0.36, 0.36):
            for sy in (-0.19, 0.19):
                post = lathe('post', [(0, 0.05), (0.0105, 0.05), (0.0105, 0.80), (0.012, 0.805), (0.0, 0.815)], sg, BR)
                out.append(transform(post, loc=(sx, sy, 0)))
        for z in (0.235, 0.615):
            plate = plan_slab('tray', rrect(0.78, 0.43, 0.2149, 10 if hi else 5), 0.012, z, BR, edge=0.003)
            stone = plan_slab('marble', rrect(0.745, 0.40, 0.199, 10 if hi else 5), 0.012, z + 0.012, ST, edge=0.003)
            rim = [(x, y, z + 0.03) for (x, y) in rrect(0.78, 0.43, 0.2149, 10)]
            out += [plate, stone, sweep('rim', resample(rim, 0.01 if hi else 0.03, True), lambda t: circle(0.006, 8 if hi else 5), closed=True, mat=BR)]
        # art-deco fan handle (+X end)
        cx, cz, R = 0.41, 0.66, 0.16
        arc = [(cx, math.cos(a) * R, cz + math.sin(a) * R) for a in np.linspace(0, math.pi, 25 if hi else 13)]
        out.append(sweep('handle', arc, lambda t: circle(0.009, sg), closed=False, mat=BR))
        for k in range(5):
            a = math.pi * (k + 1) / 6
            out.append(tube('fan', [(cx, 0, cz), (cx, math.cos(a) * R * 0.97, cz + math.sin(a) * R * 0.97)], 0.0035, BR, segs=6 if hi else 4))
        hub = lathe('hub', [(0, 0), (0.022, 0), (0.022, 0.006), (0, 0.008)], 20 if hi else 10, BR)
        transform(hub, rot=(0, math.radians(90), 0))
        out.append(transform(hub, loc=(cx - 0.004, 0, cz)))
        for sy in (-0.19, 0.19):
            out.append(tube('arm', [(0.36, sy, cz), (cx, sy * 0.86, cz)], 0.008, BR, segs=sg))
        # wheels (−X end) and glides (+X end)
        for sy in (-0.215, 0.215):
            wh = lathe('wheel', prof_dense([(0.0, -0.013), (0.05, -0.013), (0.062, -0.006), (0.062, 0.006), (0.05, 0.013), (0, 0.013)], 2 if hi else 1), 36 if hi else 16, 'mat_wheel')
            transform(wh, rot=(math.radians(90), 0, 0))
            out.append(transform(wh, loc=(-0.36, sy, 0.062)))
            hb = lathe('wheelhub', [(0, -0.016), (0.018, -0.016), (0.018, 0.016), (0, 0.016)], 16 if hi else 8, BR)
            transform(hb, rot=(math.radians(90), 0, 0))
            out.append(transform(hb, loc=(-0.36, sy, 0.062)))
        for sy in (-0.19, 0.19):
            out.append(transform(lathe('glide', [(0, 0), (0.016, 0), (0.014, 0.05), (0, 0.05)], 12 if hi else 8, BR), loc=(0.36, sy, 0)))
        return out
    B.part(frame)

    def bar(hi):
        sg = 32 if hi else 14
        out = []
        dec = [(0, 0), (0.05, 0), (0.058, 0.02), (0.06, 0.12), (0.05, 0.17), (0.02, 0.2), (0.016, 0.24), (0.022, 0.245), (0, 0.25)]
        out.append(transform(lathe('decanter', prof_dense(dec, 3 if hi else 1), sg, 'mat_crystal'), loc=(-0.20, 0.05, 0.639)))
        out.append(transform(lathe('stopper', prof_dense([(0, 0.25), (0.012, 0.25), (0.03, 0.29), (0.02, 0.315), (0, 0.32)], 2), sg, 'mat_crystal'), loc=(-0.20, 0.05, 0.639)))
        bot = [(0, 0), (0.038, 0), (0.04, 0.2), (0.03, 0.24), (0.014, 0.27), (0.014, 0.31), (0, 0.31)]
        for (x, y, z) in ((-0.06, 0.09, 0.639), (0.06, -0.08, 0.259), (-0.12, 0.10, 0.259)):
            out.append(transform(lathe('bottle', prof_dense(bot, 2 if hi else 1), sg, 'mat_glass_smoked'), loc=(x, y, z)))
        coupe = [(0, 0), (0.035, 0), (0.036, 0.004), (0.005, 0.01), (0.004, 0.09), (0.05, 0.12), (0.056, 0.135), (0.052, 0.136), (0.0, 0.105)]
        for (x, y) in ((0.10, -0.07), (0.20, -0.02), (0.13, 0.08)):
            out.append(transform(lathe('coupe', prof_dense(coupe, 2 if hi else 1), sg, 'mat_crystal'), loc=(x, y, 0.639)))
        ice = [(0, 0), (0.07, 0), (0.08, 0.02), (0.085, 0.17), (0.08, 0.175), (0.075, 0.03), (0, 0.025)]
        out.append(transform(lathe('icebucket', prof_dense(ice, 2 if hi else 1), sg, BR), loc=(0.18, 0.02, 0.259)))
        return out
    B.part(bar)
    finalize('bar_cart', B, 6000, tex=512, contact_margin=0.2, notes='Neo-Deco: brass frame, marble trays, fan-arch handle, crystal set')


# =================================================================================================
ASSETS = [
    ('sofa', build_sofa), ('armchair', build_armchair), ('coffee_table', build_coffee_table),
    ('dining_table', build_dining_table), ('dining_chair', build_dining_chair), ('stool', build_stool),
    ('espresso', build_espresso), ('pendant_island', build_pendant), ('nightstand', build_nightstand),
    ('bed_master', lambda: build_bed('bed_master', 1.80, 2.05, 0.86, True, 12000, 1024)),
    ('bed_single', lambda: build_bed('bed_single', 0.96, 2.10, 0.88, False, 7500, 512)),
    ('curtains', build_curtains), ('faucet_kitchen', build_faucet), ('vessel_sink', build_vessel),
    ('toilet', build_toilet), ('bar_cart', build_bar_cart),
]


def main():
    import traceback
    t0 = time.time()
    man_path = os.path.join(OUT_DIR, 'manifest.json')
    manifest = {}
    if os.path.exists(man_path):
        try:
            manifest = json.load(open(man_path, encoding='utf-8')).get('assets', {})
        except Exception:
            manifest = {}
    failed = []
    for name, fn in ASSETS:
        if ONLY and name not in ONLY:
            continue
        log('---- building', name)
        reset_scene()
        try:
            fn()
        except Exception:
            failed.append(name)
            log('FAILED', name, '\n' + traceback.format_exc())
    manifest.update(MANIFEST)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(man_path, 'w', encoding='utf-8') as f:
        json.dump({'generator': 'scripts/build_ultrarealistic_assets.py', 'blender': bpy.app.version_string,
                   'units': 'metres, glTF Y-up, front = +Z',
                   'uv': {'TEXCOORD_0': 'box projection in metres (style textures)', 'TEXCOORD_1': 'AO / normal atlas'},
                   'assets': manifest}, f, indent=1, ensure_ascii=False)
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)
    log('done in %.1fs; failed: %s' % (time.time() - t0, failed or 'none'))
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
