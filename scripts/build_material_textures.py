"""
build_material_textures.py — Apartment 23 · tileable PBR material library, built and rendered in Blender.

Run headless from the project root:
    blender --background --factory-startup --python scripts/build_material_textures.py -- [--only a,b] [--preview DIR] [--fast]

Nothing is downloaded. Every map is made here:
  * fabrics are real yarn geometry: flattened, crimped warp/weft yarns with slubs and twist, two-ply melange
    yarns, bouclé loops, a three-ply chunky knit and fibre fuzz, rendered straight down by Cycles
    (albedo, height and ray-traced ambient occlusion passes);
  * velvet, leather, wood, stone and brushed metal are Cycles shader-node fields evaluated on a flat 4-D torus
    (cos 2πu, sin 2πu, cos 2πv, sin 2πv), so every noise is periodic and the maps tile without a seam.

Per material, in assets/textures/:
    <name>_albedo.webp  sRGB colour, micro-occlusion multiplied in       → three.js map
    <name>_height.webp  linear height, full 0..1 range                    → bumpMap
    <name>_rough.webp   linear roughness                                  → roughnessMap
and manifest.json with the tile size in metres, resolutions, file sizes, mean colour and a seam check.
"""
import bpy
import math
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'assets', 'textures')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    if name not in ARGS:
        return default
    i = ARGS.index(name)
    if i + 1 < len(ARGS) and not ARGS[i + 1].startswith('--'):
        return ARGS[i + 1]
    return True


ONLY = set(arg('--only').split(',')) if arg('--only') else None
PREVIEW = arg('--preview')
FAST = bool(arg('--fast', False))
TMP = os.path.join(bpy.app.tempdir or os.environ.get('TEMP', '.'), 'apt23_mattex')
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
TAU = 2 * math.pi
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print('[mattex]', s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------- colour

def s2l(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def l2s(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hexl(h):
    h = h.lstrip('#')
    return tuple(float(x) for x in s2l([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]))


# ----------------------------------------------------------------------------- stage

class Stage:
    """Empty Cycles scene with an orthographic camera looking straight down at the tile [0,T]²."""

    def __init__(self, T, res, ss=2):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.T, self.res, self.ss = T, res, ss
        sc = self.sc = bpy.context.scene
        sc.render.engine = 'CYCLES'
        self.device = setup_device(sc)
        cy = sc.cycles
        cy.use_adaptive_sampling = False
        cy.use_denoising = False
        cy.max_bounces = 1
        cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = 0
        cy.pixel_filter_type = 'BLACKMAN_HARRIS'
        cy.filter_width = 1.5
        cy.seed = 7
        vs = sc.view_settings
        vs.view_transform = 'Standard'
        vs.look = 'None'
        vs.exposure = 0
        vs.gamma = 1
        im = sc.render.image_settings
        im.file_format = 'OPEN_EXR'
        im.color_depth = '32'
        im.color_mode = 'RGB'
        sc.render.resolution_percentage = 100
        sc.render.use_persistent_data = True
        w = bpy.data.worlds.new('void')
        w.color = (0, 0, 0)
        try:
            w.use_nodes = True
            for n in w.node_tree.nodes:
                if n.type == 'BACKGROUND':
                    n.inputs[0].default_value = (0, 0, 0, 1)
                    n.inputs[1].default_value = 0
        except Exception:
            pass
        sc.world = w
        cam = bpy.data.cameras.new('top')
        cam.type = 'ORTHO'
        cam.ortho_scale = T
        cam.clip_start = 0.0005
        cam.clip_end = 20
        co = bpy.data.objects.new('top', cam)
        co.location = (T / 2, T / 2, 2.0)
        sc.collection.objects.link(co)
        sc.camera = co

    def render(self, mat, spp, tag, hide=()):
        sc, r = self.sc, self.res * self.ss
        for ob in hide:
            if ob:
                ob.hide_render = True
        sc.view_layers[0].material_override = mat
        sc.render.resolution_x = sc.render.resolution_y = r
        sc.cycles.samples = spp
        path = os.path.join(TMP, tag + '.exr')
        sc.render.filepath = path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path, check_existing=False)
        a = np.empty(r * r * 4, np.float32)
        img.pixels.foreach_get(a)
        bpy.data.images.remove(img)
        for ob in hide:
            if ob:
                ob.hide_render = False
        a = a.reshape(r, r, 4)[..., :3].astype(np.float64)
        if self.ss > 1:
            s = self.ss
            a = a.reshape(r // s, s, r // s, s, 3).mean(axis=(1, 3))
        log('  render', tag, f'{r}px {spp}spp {time.time() - t0:.1f}s')
        return a


def setup_device(sc):
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for kind in ('OPTIX', 'CUDA'):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == kind]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    sc.cycles.device = 'GPU'
                    return kind
            except Exception:
                continue
    except Exception:
        pass
    sc.cycles.device = 'CPU'
    return 'CPU'


# ----------------------------------------------------------------------------- meshes

def mesh_obj(name, V, F, col=None, uv=None, smooth=True):
    me = bpy.data.meshes.new(name)
    V = np.ascontiguousarray(V, np.float32)
    F = np.ascontiguousarray(F, np.int32)
    nv, nf, k = len(V), len(F), F.shape[1]
    me.vertices.add(nv)
    me.vertices.foreach_set('co', V.ravel())
    me.loops.add(nf * k)
    me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * k, k, dtype=np.int32))
    me.update(calc_edges=True)
    if smooth:
        me.shade_smooth()
    if col is not None:
        a = me.attributes.new('col', 'FLOAT_COLOR', 'POINT')
        c = np.ones((nv, 4), np.float32)
        c[:, :3] = col
        a.data.foreach_set('color', c.ravel())
    if uv is not None:
        lay = me.uv_layers.new(name='UVMap')
        lay.data.foreach_set('uv', np.ascontiguousarray(uv[F.ravel()], np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def plane(T, z, col, pad=0.12, name='backing'):
    a, b = -pad * T, (1 + pad) * T
    V = np.array([[a, a, z], [b, a, z], [b, b, z], [a, b, z]])
    F = np.array([[0, 1, 2, 3]])
    uv = V[:, :2] / T
    return mesh_obj(name, V, F, col=np.tile(np.asarray(col, np.float32), (4, 1)), uv=uv, smooth=False)


def frames_up(P):
    """Tangent / vertical normal / lateral binormal for yarns that lie roughly in the fabric plane."""
    Tg = np.gradient(P, axis=1)
    Tg /= np.linalg.norm(Tg, axis=-1, keepdims=True) + 1e-12
    up = np.array([0.0, 0.0, 1.0])
    Nr = up - (Tg @ up)[..., None] * Tg
    Nr /= np.linalg.norm(Nr, axis=-1, keepdims=True) + 1e-12
    return Tg, Nr, np.cross(Tg, Nr)


def frames_pt(P):
    """Rotation-minimising frames (double reflection, Wang et al. 2008), vectorised over many curves."""
    Y, N, _ = P.shape
    Tg = np.gradient(P, axis=1)
    Tg /= np.linalg.norm(Tg, axis=-1, keepdims=True) + 1e-12
    Nr = np.empty_like(P)
    ref = np.tile(np.array([0.0, 0.0, 1.0]), (Y, 1))
    alt = np.tile(np.array([1.0, 0.0, 0.0]), (Y, 1))
    t0 = Tg[:, 0]
    n0 = ref - np.sum(ref * t0, -1)[:, None] * t0
    bad = np.linalg.norm(n0, axis=-1) < 1e-3
    n0[bad] = (alt - np.sum(alt * t0, -1)[:, None] * t0)[bad]
    Nr[:, 0] = n0 / np.linalg.norm(n0, axis=-1, keepdims=True)
    for i in range(1, N):
        v1 = P[:, i] - P[:, i - 1]
        c1 = np.sum(v1 * v1, -1)[:, None] + 1e-30
        rL = Nr[:, i - 1] - (2 / c1) * np.sum(v1 * Nr[:, i - 1], -1)[:, None] * v1
        tL = Tg[:, i - 1] - (2 / c1) * np.sum(v1 * Tg[:, i - 1], -1)[:, None] * v1
        v2 = Tg[:, i] - tL
        c2 = np.sum(v2 * v2, -1)[:, None] + 1e-30
        Nr[:, i] = rL - (2 / c2) * np.sum(v2 * rL, -1)[:, None] * v2
    Nr /= np.linalg.norm(Nr, axis=-1, keepdims=True) + 1e-12
    return Tg, Nr, np.cross(Tg, Nr)


def arc_len(P):
    d = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    return np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(d, axis=1)], axis=1)


def tubes(P, RA, RB, K, frames='up', lobes=0, lobe_depth=0.0, twist_len=1.0, col=None, ply_cols=None,
          fibre=0.0, rng=None, s_param=None):
    """Sweep an elliptical cross-section (lateral semi-axis RA, vertical semi-axis RB) along every curve.
    lobes>0 adds twisted-ply relief: the radius swells over `lobes` helical bundles that turn once per
    twist_len of yarn; ply_cols (Y, lobes, 3) colours each bundle (melange). Returns V, F, C, radial dirs."""
    Y, N, _ = P.shape
    Tg, Nr, Bn = frames_up(P) if frames == 'up' else frames_pt(P)
    th = np.linspace(0, TAU, K, endpoint=False)
    s = arc_len(P) if s_param is None else s_param
    tl = np.asarray(twist_len, np.float64).reshape(-1, 1, 1) if np.ndim(twist_len) else twist_len
    psi = th[None, None, :] - TAU * s[..., None] / tl                 # helix phase (Y, N, K)
    m = np.ones_like(psi)
    if lobes:
        m = 1 + lobe_depth * (2 * np.abs(np.cos(lobes * psi / 2)) ** 0.7 - 1)
    ca, sa = np.cos(th)[None, None, :], np.sin(th)[None, None, :]
    off = (RA[..., None] * ca * m)[..., None] * Bn[:, :, None, :] + (RB[..., None] * sa * m)[..., None] * Nr[:, :, None, :]
    V = P[:, :, None, :] + off
    rad = off / (np.linalg.norm(off, axis=-1, keepdims=True) + 1e-12)
    # faces
    yi, ii, ki = np.meshgrid(np.arange(Y), np.arange(N - 1), np.arange(K), indexing='ij')
    base = (yi * N + ii) * K
    k1 = (ki + 1) % K
    F = np.stack([base + ki, base + K + ki, base + K + k1, base + k1], -1).reshape(-1, 4)
    # colour
    C = None
    if col is not None or ply_cols is not None:
        if ply_cols is not None and lobes:
            idx = np.floor(((psi / TAU) % 1.0) * lobes + 0.5).astype(int) % lobes   # nearest bundle
            C = np.take_along_axis(ply_cols[:, None, None, :, :].repeat(N, 1).repeat(K, 2),
                                   idx[..., None, None].repeat(3, -1), axis=3)[..., 0, :]
            if col is not None:
                C = C * col[:, :, None, :]
        else:
            C = np.broadcast_to(col[:, :, None, :], (Y, N, K, 3)).copy()
        if fibre and rng is not None:
            C = C * (1 + fibre * rng.standard_normal((Y, N, K, 1)))
    return V.reshape(-1, 3), F, (None if C is None else C.reshape(-1, 3)), rad.reshape(-1, 3)


def wrap_copies(xy, T, m):
    """(mask, offset) for every neighbour tile that an item anchored at xy reaches within margin m."""
    out = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            sel = np.ones(len(xy), bool)
            if dx == -1: sel &= xy[:, 0] > T - m
            if dx == 1: sel &= xy[:, 0] < m
            if dy == -1: sel &= xy[:, 1] > T - m
            if dy == 1: sel &= xy[:, 1] < m
            if sel.any():
                out.append((sel, np.array([dx * T, dy * T, 0.0])))
    return out


def fuzz(V, R, C, count, length, radius, rng, T=None, lift=0.6, curl=0.25, bright=1.08):
    """Loose fibres: thin 3-sided tubes leaving the yarn surface at random points. With T, roots are
    drawn inside the tile and fibres near an edge are repeated on the opposite side (tiles exactly)."""
    if count <= 0:
        return None
    cand = np.arange(len(V))
    if T is not None:
        cand = cand[(V[:, 0] >= 0) & (V[:, 0] < T) & (V[:, 1] >= 0) & (V[:, 1] < T)]
    pick = cand[rng.integers(0, len(cand), count)]
    p0, n0 = V[pick], R[pick]
    d = n0 * lift + rng.standard_normal((count, 3)) * (1 - lift)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    L = rng.uniform(length[0], length[1], count)[:, None]
    bend = rng.standard_normal((count, 3))
    bend -= np.sum(bend * d, -1)[:, None] * d
    bend /= np.linalg.norm(bend, axis=-1, keepdims=True) + 1e-12
    t = np.linspace(0, 1, 5)
    P = p0[:, None, :] - 0.05 * L[:, None, :] * n0[:, None, :] + d[:, None, :] * L[:, None, :] * t[None, :, None] \
        + bend[:, None, :] * (curl * L[:, None, :]) * (t[None, :, None] ** 2)
    col = np.repeat((C[pick] * bright)[:, None, :], 5, axis=1) if C is not None else np.ones((count, 5, 3))
    if T is not None:
        extra = [(P[sel] + o, col[sel]) for sel, o in wrap_copies(p0, T, float(length[1]) * 1.3)]
        P = np.concatenate([P] + [e[0] for e in extra])
        col = np.concatenate([col] + [e[1] for e in extra])
    rr = np.full(P.shape[:2], radius) * np.linspace(1, 0.45, 5)[None, :]
    Vf, Ff, Cf, _ = tubes(P, rr, rr, 3, frames='pt', col=col)
    return Vf, Ff, Cf


# ----------------------------------------------------------------------------- channel materials

def _mat(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = 1.0
    nt.links.new(em.outputs[0], out.inputs['Surface'])
    return m, nt, em


def mat_attr_albedo():
    m, nt, em = _mat('ch_albedo')
    at = nt.nodes.new('ShaderNodeAttribute')
    at.attribute_type = 'GEOMETRY'
    at.attribute_name = 'col'
    nt.links.new(at.outputs['Color'], em.inputs['Color'])
    return m


def mat_height(z0, z1):
    m, nt, em = _mat('ch_height')
    g = nt.nodes.new('ShaderNodeNewGeometry')
    sp = nt.nodes.new('ShaderNodeSeparateXYZ')
    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.clamp = True
    mr.inputs[1].default_value, mr.inputs[2].default_value = z0, z1
    nt.links.new(g.outputs['Position'], sp.inputs[0])
    nt.links.new(sp.outputs['Z'], mr.inputs[0])
    nt.links.new(mr.outputs[0], em.inputs['Color'])
    return m


def mat_ao(dist, samples=16):
    m, nt, em = _mat('ch_ao')
    ao = nt.nodes.new('ShaderNodeAmbientOcclusion')
    ao.samples = samples
    ao.only_local = False
    ao.inputs['Distance'].default_value = dist
    ao.inputs['Color'].default_value = (1, 1, 1, 1)
    nt.links.new(ao.outputs['AO'], em.inputs['Color'])
    return m


# ----------------------------------------------------------------------------- node DSL (procedural families)

class G:
    """Tiny expression builder over a material node tree: F (float) and C (colour/vector) wrap sockets so
    formulas read like maths; every operator becomes a Math / Vector Math node."""

    def __init__(self, nt):
        self.nt, self.N, self.L = nt, nt.nodes, nt.links
        tc = self.N.new('ShaderNodeTexCoord')
        sp = self.N.new('ShaderNodeSeparateXYZ')
        self.L.new(tc.outputs['UV'], sp.inputs[0])
        self.u, self.v = F(self, sp.outputs['X']), F(self, sp.outputs['Y'])

    def put(self, sock, v):
        if isinstance(v, (F, C)):
            self.L.new(v.s, sock)
        elif isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, sock)
        elif isinstance(v, (tuple, list)):
            sock.default_value = tuple(v) + ((1.0,) if len(v) == 3 and len(sock.default_value) == 4 else ())
        else:
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.N.new('ShaderNodeMath')
        n.operation = op
        n.use_clamp = clamp
        for i, x in enumerate((a, b, c)):
            if x is not None:
                self.put(n.inputs[i], x)
        return F(self, n.outputs[0])

    def vmath(self, op, a, b=None, scale=None):
        n = self.N.new('ShaderNodeVectorMath')
        n.operation = op
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs['Scale'], scale)
        return C(self, n.outputs[0])

    def vec(self, x, y, z):
        n = self.N.new('ShaderNodeCombineXYZ')
        for i, val in enumerate((x, y, z)):
            self.put(n.inputs[i], val)
        return C(self, n.outputs[0])

    def col(self, hexs):
        return C(self, None, const=hexl(hexs))

    def torus(self, Ru, Rv, u=None, v=None):
        """Point of the flat torus; noise sampled there repeats exactly once per tile in u and in v.
        About 2πR features fit across the tile in each direction, so Ru≠Rv gives anisotropic grain."""
        u = self.u if u is None else u
        v = self.v if v is None else v
        a, b = u * TAU, v * TAU
        return self.vec(a.cos() * Ru, a.sin() * Ru, b.cos() * Rv), b.sin() * Rv

    def noise(self, vw, seed=0.0, detail=3.0, rough=0.5, lac=2.0, dist=0.0, kind='FBM', offset=0.0, gain=1.0,
              warp=None):
        vec, w = vw
        if warp is not None:
            vec = vec + warp
        n = self.N.new('ShaderNodeTexNoise')
        n.noise_dimensions = '4D'
        n.noise_type = kind
        self.put(n.inputs['Vector'], vec)
        self.put(n.inputs['W'], w + seed if isinstance(w, F) else w)
        for k, val in (('Scale', 1.0), ('Detail', detail), ('Roughness', rough), ('Lacunarity', lac), ('Distortion', dist)):
            self.put(n.inputs[k], val)
        if kind != 'FBM':
            self.put(n.inputs['Offset'], offset)
            self.put(n.inputs['Gain'], gain)
        return F(self, n.outputs['Fac']), C(self, n.outputs['Color'])

    def voronoi(self, vw, seed=0.0, feature='F1', rand=1.0, warp=None, smooth=0.0):
        vec, w = vw
        if warp is not None:
            vec = vec + warp
        n = self.N.new('ShaderNodeTexVoronoi')
        n.voronoi_dimensions = '4D'
        n.feature = feature
        self.put(n.inputs['Vector'], vec)
        self.put(n.inputs['W'], w + seed if isinstance(w, F) else w)
        self.put(n.inputs['Scale'], 1.0)
        self.put(n.inputs['Randomness'], rand)
        if feature == 'SMOOTH_F1':
            self.put(n.inputs['Smoothness'], smooth)
        o = n.outputs
        return F(self, o['Distance']), (C(self, o['Color']) if 'Color' in o else None)

    def ridge(self, vw, seed=0.0, detail=5.0, rough=0.55):
        """Normalised ridge field in 0..1: 1 on the zero-crossings of an fBm — thin, branching crack lines."""
        n, _ = self.noise(vw, seed, detail=detail, rough=rough)
        return 1 - (n * 2 - 1).abs()

    def white(self, w):
        n = self.N.new('ShaderNodeTexWhiteNoise')
        n.noise_dimensions = '1D'
        self.put(n.inputs['W'], w)
        return F(self, n.outputs['Value'])

    def ss(self, x, a, b):
        """smoothstep(a, b, x), clamped"""
        n = self.N.new('ShaderNodeMapRange')
        n.interpolation_type = 'SMOOTHSTEP'
        n.clamp = True
        self.put(n.inputs[0], x)
        self.put(n.inputs[1], a)
        self.put(n.inputs[2], b)
        self.put(n.inputs[3], 0.0)
        self.put(n.inputs[4], 1.0)
        return F(self, n.outputs[0])

    def clamp(self, x, lo=0.0, hi=1.0):
        n = self.N.new('ShaderNodeClamp')
        self.put(n.inputs['Value'], x)
        self.put(n.inputs['Min'], lo)
        self.put(n.inputs['Max'], hi)
        return F(self, n.outputs[0])

    def ramp(self, fac, stops, interp='B_SPLINE'):
        n = self.N.new('ShaderNodeValToRGB')
        cr = n.color_ramp
        cr.interpolation = interp
        els = cr.elements
        (p0, c0), (p1, c1) = stops[0], stops[-1]
        els[0].position, els[0].color = p0, hexl(c0) + (1.0,)
        els[1].position, els[1].color = p1, hexl(c1) + (1.0,)
        for p, c in stops[1:-1]:
            e = els.new(p)
            e.color = hexl(c) + (1.0,)
        self.put(n.inputs['Fac'], fac)
        return C(self, n.outputs['Color'])

    def mix(self, a, b, t):
        """lerp of two colours (C or hex) by float t"""
        a = a if isinstance(a, C) else self.col(a)
        b = b if isinstance(b, C) else self.col(b)
        return a + (b - a) * t

    def emit(self, m_em, x):
        self.put(m_em.inputs['Color'], x)


class F:
    def __init__(self, g, s):
        self.g, self.s = g, s

    def _b(self, op, o, rev=False):
        return self.g.math(op, o, self) if rev else self.g.math(op, self, o)

    def __add__(self, o): return self._b('ADD', o)
    def __radd__(self, o): return self._b('ADD', o, True)
    def __sub__(self, o): return self._b('SUBTRACT', o)
    def __rsub__(self, o): return self._b('SUBTRACT', o, True)
    def __mul__(self, o): return self.g.vmath('SCALE', o, scale=self) if isinstance(o, C) else self._b('MULTIPLY', o)
    def __rmul__(self, o): return self._b('MULTIPLY', o, True)
    def __truediv__(self, o): return self._b('DIVIDE', o)
    def __rtruediv__(self, o): return self._b('DIVIDE', o, True)
    def __pow__(self, o): return self._b('POWER', o)
    def __neg__(self): return self._b('MULTIPLY', -1.0)
    def sin(self): return self.g.math('SINE', self)
    def cos(self): return self.g.math('COSINE', self)
    def fract(self): return self.g.math('FRACT', self)
    def floor(self): return self.g.math('FLOOR', self)
    def abs(self): return self.g.math('ABSOLUTE', self)
    def mod(self, k): return self.g.math('FLOORED_MODULO', self, k)
    def max(self, o): return self.g.math('MAXIMUM', self, o)
    def min(self, o): return self.g.math('MINIMUM', self, o)
    def sqrt(self): return self.g.math('SQRT', self.g.math('MAXIMUM', self, 0.0))


class C:
    def __init__(self, g, s, const=None):
        self.g, self.s = g, s
        if const is not None:
            n = g.N.new('ShaderNodeCombineXYZ')
            for i in range(3):
                n.inputs[i].default_value = const[i]
            self.s = n.outputs[0]

    def __add__(self, o): return self.g.vmath('ADD', self, o if isinstance(o, C) else self.g.vec(o, o, o))
    def __sub__(self, o): return self.g.vmath('SUBTRACT', self, o if isinstance(o, C) else self.g.vec(o, o, o))
    def __rsub__(self, o): return self.g.vmath('SUBTRACT', self.g.vec(o, o, o), self)

    def __mul__(self, o):
        if isinstance(o, C):
            return self.g.vmath('MULTIPLY', self, o)
        return self.g.vmath('SCALE', self, scale=o)

    __rmul__ = __mul__


def proc_render(name, T, res, build, spp=4, pad=0.12):
    """Render a shader-node family: build(g) returns dict(alb=C, rgh=F, hgt=F)."""
    st = Stage(T, res, ss=2)
    plane(T, 0.0, (1, 1, 1), pad=pad, name='canvas')
    out = {}
    for ch in ('alb', 'rgh', 'hgt'):
        m, nt, em = _mat('ch_' + ch)
        g = G(nt)
        res_d = build(g)
        if ch not in res_d:
            continue
        g.emit(em, res_d[ch])
        a = st.render(m, spp, name + '_' + ch)
        out[ch] = a if ch == 'alb' else a[..., 0]
    return out, st.device


# ----------------------------------------------------------------------------- output

MANIFEST_PATH = os.path.join(OUT, 'manifest.json')
MANIFEST = {}
if os.path.exists(MANIFEST_PATH):
    try:
        MANIFEST = json.load(open(MANIFEST_PATH, encoding='utf-8')).get('materials', {})
    except Exception:
        MANIFEST = {}


def resize(a, n):
    """Box-filter a square map down to n×n (n divides the size)."""
    h = a.shape[0]
    if h == n:
        return a
    f = h // n
    sh = (n, f, n, f) + a.shape[2:]
    return a.reshape(sh).mean(axis=(1, 3))


def seam(a):
    """Wrap-around step divided by the median interior step (≈1 means seamless)."""
    g = a if a.ndim == 2 else a.mean(-1)
    inner_x = np.median(np.abs(np.diff(g, axis=1)).mean(0)) + 1e-9
    inner_y = np.median(np.abs(np.diff(g, axis=0)).mean(1)) + 1e-9
    return round(float(np.abs(g[:, 0] - g[:, -1]).mean() / inner_x), 2), round(float(np.abs(g[0] - g[-1]).mean() / inner_y), 2)


def save_webp(arr, path, quality, srgb):
    a = np.asarray(arr, np.float32)
    H, W = a.shape[:2]
    img = bpy.data.images.new('w_' + os.path.basename(path), W, H, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    px = np.ones((H, W, 4), np.float32)
    px[..., :3] = a if a.ndim == 3 else a[..., None]
    img.pixels.foreach_set(np.clip(px, 0, 1).ravel())
    img.file_format = 'WEBP'
    img.filepath_raw = path
    img.save(filepath=path, quality=quality)
    bpy.data.images.remove(img)
    return os.path.getsize(path)


def norm_height(h, lo=0.15, hi=99.85, gamma=1.0):
    a, b = np.percentile(h, lo), np.percentile(h, hi)
    x = np.clip((h - a) / max(b - a, 1e-9), 0, 1)
    return x ** gamma


def to_target(alb_lin, target_hex):
    """Scale each channel so the mean colour equals the target (keeps the material's own variation)."""
    t = np.array(hexl(target_hex))
    m = alb_lin.reshape(-1, 3).mean(0)
    a = alb_lin * (t / np.maximum(m, 1e-6))
    over = a.max(-1, keepdims=True)
    a = np.where(over > 1, a / over, a)        # keep hue when a highlight would clip
    return a


def write_set(name, T, res, alb=None, hgt=None, rgh=None, rough_res=None, share=None, notes='', q=86, qd=88, kind='',
              height_res=None):
    """alb: linear (H,W,3) · hgt, rgh: (H,W) in 0..1. share=(height_file, rough_file) reuses another set's data maps."""
    t0 = time.time()
    src = alb if alb is not None else hgt
    res = min(res, src.shape[0])
    rough_res = min(rough_res or res, res)
    files, sizes = {}, {}
    if alb is not None:
        a = resize(alb, res)
        fn = name + '_albedo.webp'
        sizes['albedo'] = save_webp(l2s(a), os.path.join(OUT, fn), q, True)
        files['albedo'] = fn
    if share:
        files['height'], files['rough'] = share
    else:
        if hgt is not None:
            fn = name + '_height.webp'
            sizes['height'] = save_webp(resize(hgt, min(height_res or res, res)), os.path.join(OUT, fn), qd, False)
            files['height'] = fn
        if rgh is not None:
            rr = rough_res or res
            fn = name + '_rough.webp'
            sizes['rough'] = save_webp(resize(rgh, rr), os.path.join(OUT, fn), qd, False)
            files['rough'] = fn
    entry = {
        'tile_m': T, 'res': res, 'rough_res': (rough_res or res) if (rgh is not None and not share) else None,
        'height_res': min(height_res or res, res) if (hgt is not None and not share) else None,
        'files': files, 'bytes': sizes, 'kind': kind, 'notes': notes,
    }
    if alb is not None:
        m = l2s(alb.reshape(-1, 3).mean(0))
        entry['mean_srgb'] = '#%02x%02x%02x' % tuple(int(round(c * 255)) for c in m)
        entry['seam_albedo'] = seam(l2s(resize(alb, res)))
    if hgt is not None and not share:
        entry['seam_height'] = seam(resize(hgt, res))
    MANIFEST[name] = entry
    log(f'  wrote {name}: {files} {sizes} ({time.time() - t0:.1f}s)')
    if PREVIEW:
        preview(name, alb, hgt if not share else None, rgh)


def preview(name, alb, hgt, rgh):
    """One tile at full resolution (albedo, relit by its height, height), then 2×2 copies to judge the seams."""
    os.makedirs(PREVIEW, exist_ok=True)
    n = 512
    a = l2s(alb) if alb is not None else None
    panels = []
    lit = None
    if hgt is not None:
        h = hgt
        gx = np.roll(h, -1, 1) - np.roll(h, 1, 1)
        gy = np.roll(h, -1, 0) - np.roll(h, 1, 0)
        k = h.shape[0] / 128.0
        nrm = np.dstack([-gx * k, -gy * k, np.ones_like(h)])
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        L = np.array([-0.55, 0.55, 0.63])
        L /= np.linalg.norm(L)
        lam = np.clip(nrm @ L, 0, 1)
        base = a if a is not None else np.full(h.shape + (3,), 0.75)
        lit = np.clip(base * (0.2 + 1.0 * lam[..., None]), 0, 1)
    crop = lambda x: x[:n, :n] if x.shape[0] >= n else np.kron(x, np.ones((n // x.shape[0], n // x.shape[0], 1)))
    for x in (a, lit):
        if x is not None:
            panels.append(crop(x))
    if hgt is not None:
        panels.append(crop(np.dstack([hgt] * 3)))
    src = lit if lit is not None else a
    half = resize_any(src, n // 2)
    panels.append(np.tile(half, (2, 2, 1)))
    sheet = np.concatenate(panels, axis=1)
    H, W = sheet.shape[:2]
    img = bpy.data.images.new('pv_' + name, W, H, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'Non-Color'
    px = np.ones((H, W, 4), np.float32)
    px[..., :3] = sheet
    img.pixels.foreach_set(px.ravel())
    img.file_format = 'PNG'
    p = os.path.join(PREVIEW, name + '.png')
    img.filepath_raw = p
    img.save()
    bpy.data.images.remove(img)


def resize_any(a, n):
    h = a.shape[0]
    if h == n:
        return a
    if h > n and h % n == 0:
        return resize(a, n)
    idx = (np.arange(n) * h / n).astype(int)
    return a[idx][:, idx]


# ----------------------------------------------------------------------------- woven fabrics (geometry)

def weave_curves(n, p, Wm, h, rng, d_mean, d_var, flat, wander, slubs, ext=3, spp=10):
    """Centrelines and cross-sections of every warp (along y) and weft (along x) yarn of an n×n repeat.
    Wm[i, j] = +1 → warp j passes over weft i. Crimp follows the interlacing with a cosine ease between
    crossings; slubs are periodic gaussian swellings; lateral wander is a sum of tile-periodic sines."""
    T = n * p
    s = np.arange(-ext * p, T + ext * p + 1e-12, p / spp)
    N = len(s)
    t = s / p - 0.5
    i0 = np.floor(t).astype(int)
    f = t - i0
    fs = (1 - np.cos(np.pi * f)) / 2
    curves = []
    for warp in (True, False):
        for j in range(-ext, n + ext):
            jj = j % n
            r = np.random.default_rng(1000 * (1 if warp else 2) + jj + int(rng.integers(0, 1)))
            st = Wm[:, jj] if warp else -Wm[jj, :]
            z = h * (st[i0 % n] * (1 - fs) + st[(i0 + 1) % n] * fs)
            lat = (j + 0.5) * p
            for m in (1, 2, 3, 5):
                lat = lat + wander * p * r.uniform(0.2, 1.0) / m * np.sin(TAU * m * s / T + r.uniform(0, TAU))
            d = d_mean * (1 + d_var * r.uniform(-1, 1)) * np.ones(N)
            for _ in range(r.poisson(slubs[0])):
                c, L, a = r.uniform(0, T), r.uniform(*slubs[1]), r.uniform(*slubs[2])
                dd = (s - c + T / 2) % T - T / 2
                d = d * (1 + a * np.exp(-(dd / (L / 2)) ** 2))
            for _ in range(r.poisson(slubs[0] * 0.6)):                      # thin places
                c, L = r.uniform(0, T), r.uniform(*slubs[1])
                dd = (s - c + T / 2) % T - T / 2
                d = d * (1 - 0.18 * np.exp(-(dd / (L / 2)) ** 2))
            P = np.stack([lat, s, z], -1) if warp else np.stack([s, lat, z], -1)
            curves.append((P, d / 2, d / 2 * flat, warp, jj))
    return curves, T


def build_weave(name, n, p, Wm, palette, *, flat=0.55, d_mean=0.9, d_var=0.08, wander=0.05,
                slubs=(0.8, (2e-3, 8e-3), (0.2, 0.5)), plies=2, lobe_depth=0.07, twist=1.4e-3,
                fuzz_n=12000, fuzz_len=(0.3e-3, 1.0e-3), fuzz_r=6e-6, seed=1, K=10, res=512, backing=0.35,
                warp_tone=1.0, weft_tone=0.96, melange=True, ply_spread=0.04):
    rng = np.random.default_rng(seed)
    h = 0.5 * d_mean * p * flat
    curves, T = weave_curves(n, p, Wm, h, rng, d_mean * p, d_var, flat, wander, slubs)
    st = Stage(T, res // (2 if FAST else 1), ss=2)
    pal = np.array([hexl(c) for c, _ in palette])
    wts = np.array([w for _, w in palette], float)
    wts /= wts.sum()
    Vs, Fs, Cs, Rs = [], [], [], []
    off = 0
    for P, A, B, warp, jj in curves:
        rr = np.random.default_rng(seed * 7919 + jj * 2 + (0 if warp else 1))
        if melange:
            ply = pal[rr.choice(len(pal), size=plies, p=wts)]
        else:
            ply = np.repeat(pal[rr.choice(len(pal), p=wts)][None], plies, 0)
        ply = ply * (warp_tone if warp else weft_tone) * rr.uniform(1 - ply_spread, 1 + ply_spread, (plies, 1))
        tone = (1 + 0.05 * np.sin(TAU * P[:, 1 if warp else 0] / T * rr.integers(1, 4) + rr.uniform(0, TAU)))
        col = np.ones((P.shape[0], 3)) * tone[:, None]
        tw = T / max(1, round(T / (twist * rr.uniform(0.9, 1.1))))      # whole twists per tile → periodic
        sp = P[:, 1] if warp else P[:, 0]
        V, Fq, Cc, R = tubes(P[None], A[None], B[None], K, frames='up', lobes=plies, lobe_depth=lobe_depth,
                             twist_len=tw, col=col[None], ply_cols=ply[None], fibre=0.035, rng=rr, s_param=sp[None])
        Vs.append(V); Fs.append(Fq + off); Cs.append(Cc); Rs.append(R)
        off += len(V)
    V, Fq, Cc, R = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs), np.concatenate(Rs)
    mesh_obj('yarns', V, Fq, col=Cc)
    fz = fuzz(V, R, Cc, fuzz_n, fuzz_len, fuzz_r, rng, T=T)
    fob = mesh_obj('fuzz', fz[0], fz[1], col=fz[2]) if fz else None
    zmin = -h - 0.5 * d_mean * p * flat * 1.6
    plane(T, zmin, pal.mean(0) * backing)
    ztop = np.percentile(V[:, 2], 99.9)
    log(f'  {name}: {len(V) / 1e6:.2f}M verts, tile {T * 1000:.1f} mm, device {st.device}')
    spp = 6 if FAST else 16
    alb = st.render(mat_attr_albedo(), spp, name + '_alb')
    hgt = st.render(mat_height(zmin, ztop), spp, name + '_hgt', hide=(fob,))[..., 0]
    ao = st.render(mat_ao(0.9 * p, 16), 12 if FAST else 48, name + '_ao')[..., 0]
    return T, alb, hgt, ao


def fabric_maps(alb, hgt, ao, ao_k=0.6, rough=(0.82, 0.18), h_gamma=1.0):
    a = alb * (1 - ao_k * (1 - ao))[..., None]
    h = norm_height(0.8 * hgt + 0.2 * ao * hgt.max(), gamma=h_gamma)
    r = np.clip(rough[0] + rough[1] * (1 - ao), 0, 1)
    return a, h, r


def fam_upholstery_warm():
    """2×2 basket weave of two-ply melange yarns: sand, cream, taupe and a little mocha."""
    n, p = 48, 1.25e-3
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    Wm = np.where(((i // 2) + (j // 2)) % 2 == 0, 1.0, -1.0)
    pal = [('#d1bea1', 3), ('#dbcbb1', 3), ('#c7b293', 2), ('#e0d2bb', 1.5)]
    T, alb, hgt, ao = build_weave('upholstery_warm', n, p, Wm, pal, flat=0.46, d_mean=1.04, d_var=0.05, wander=0.035,
                                  slubs=(0.5, (2e-3, 6e-3), (0.12, 0.3)), plies=2, lobe_depth=0.08, twist=1.6e-3,
                                  fuzz_n=16000, fuzz_len=(0.3e-3, 1.1e-3), seed=11, res=512, backing=0.55,
                                  ply_spread=0.03)
    a, h, r = fabric_maps(alb, hgt, ao, ao_k=0.62)
    write_set('upholstery_warm', T, 512, to_target(a, '#d8cab4'), h, r, rough_res=256, kind='fabric',
              notes='2x2 basket weave, 1.25 mm two-ply melange yarns, fibre fuzz; Cycles geometry render')


def fam_linen():
    """Plain-weave linen: irregular single yarns with slubs and thin places, natural flax variation.
    One render feeds the neutral linen (tinted per material in the tour) and the Sculptural-Minimal sofa."""
    n, p = 64, 1.0e-3
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    Wm = np.where((i + j) % 2 == 0, 1.0, -1.0)
    pal = [('#e8e2d5', 3), ('#e1d9ca', 2), ('#ede7dc', 2), ('#d9cfbd', 0.7)]
    T, alb, hgt, ao = build_weave('linen', n, p, Wm, pal, flat=0.42, d_mean=0.96, d_var=0.14, wander=0.07,
                                  slubs=(1.6, (4e-3, 14e-3), (0.2, 0.5)), plies=3, lobe_depth=0.05, twist=1.3e-3,
                                  fuzz_n=9000, fuzz_len=(0.3e-3, 0.9e-3), seed=21, res=512, backing=0.45,
                                  warp_tone=1.0, weft_tone=0.97, melange=False, ply_spread=0.015)
    a, h, r = fabric_maps(alb, hgt, ao, ao_k=0.5, h_gamma=1.15)
    write_set('linen', T, 512, to_target(a, '#efe9df'), h, r, rough_res=256, kind='fabric',
              notes='plain-weave linen, 1.0 mm yarns with slubs; neutral, tinted per material')
    write_set('upholstery_scandi', T, 512, to_target(a, '#e5ded2'), share=('linen_height.webp', 'linen_rough.webp'),
              kind='fabric', notes='cloud linen colourway of the linen render')


def fam_boucle():
    """Bouclé: a tight ground weave carrying thousands of irregular curled loops of effect yarn, plus fuzz."""
    n, p = 40, 1.5e-3
    T = n * p
    rng = np.random.default_rng(31)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    Wm = np.where((i + j) % 2 == 0, 1.0, -1.0)
    h = 0.5 * 0.9 * p * 0.5
    curves, _ = weave_curves(n, p, Wm, h, rng, 0.9 * p, 0.05, 0.5, 0.04, (0.4, (2e-3, 5e-3), (0.1, 0.25)))
    st = Stage(T, 512 // (2 if FAST else 1), ss=2)
    cream = np.array(hexl('#ece5d8'))
    Vs, Fs, Cs, Rs = [], [], [], []
    off = 0
    for P, A, B, warp, jj in curves:
        rr = np.random.default_rng(500 + jj * 2 + warp)
        col = np.tile(cream * 0.82 * rr.uniform(0.95, 1.05), (P.shape[0], 1))
        V, Fq, Cc, R = tubes(P[None], A[None], B[None], 8, col=col[None], fibre=0.03, rng=rr)
        Vs.append(V); Fs.append(Fq + off); Cs.append(Cc); Rs.append(R); off += len(V)
    # loops
    nl = 12500 if not FAST else 6000
    anc = rng.uniform(0, T, (nl, 2))
    z0 = h + 0.45 * p * 0.5 * 0.6
    az = rng.uniform(0, TAU, nl)
    tdir = np.stack([np.cos(az), np.sin(az), np.zeros(nl)], -1)
    side = np.stack([-np.sin(az), np.cos(az), np.zeros(nl)], -1)
    tilt = rng.uniform(-1, 1, nl) * np.radians(80)
    nk = np.cos(tilt)[:, None] * np.array([0, 0, 1.0]) + np.sin(tilt)[:, None] * side
    bk = np.cross(tdir, nk)
    r = rng.uniform(0.4e-3, 0.95e-3, nl) * np.where(rng.random(nl) < 0.12, 1.4, 1.0)
    sx = rng.uniform(0.75, 1.05, nl)
    wob = rng.uniform(-0.35, 0.35, nl)
    phi = np.linspace(0, TAU, 30)
    rr_ = r[:, None] * (1 + 0.12 * np.sin(phi[None, :] * 2 + rng.uniform(0, TAU, (nl, 1))))
    P = (np.concatenate([anc, np.full((nl, 1), z0 - 0.25e-3)], -1)[:, None, :]
         + (rr_ * sx[:, None] * np.sin(phi)[None, :])[..., None] * tdir[:, None, :]
         + (rr_ * (1 - np.cos(phi))[None, :] * 0.95)[..., None] * nk[:, None, :]
         + (rr_ * wob[:, None] * np.sin(2 * phi)[None, :])[..., None] * bk[:, None, :])
    tones = rng.uniform(0.93, 1.05, nl)
    reps, tone_all = [P], [tones]
    for sel, o in wrap_copies(anc, T, 2.4e-3):                    # loops that cross an edge reappear opposite
        reps.append(P[sel] + o)
        tone_all.append(tones[sel])
    PL = np.concatenate(reps)
    TL = np.concatenate(tone_all)
    rad = np.full(PL.shape[:2], 0.16e-3) * np.random.default_rng(3).uniform(0.85, 1.15, (len(PL), 1))
    col = cream[None, None, :] * TL[:, None, None] * np.ones((1, PL.shape[1], 1))
    V, Fq, Cc, R = tubes(PL, rad, rad, 6, frames='pt', lobes=2, lobe_depth=0.12, twist_len=0.9e-3, col=col,
                         fibre=0.03, rng=rng)
    Vs.append(V); Fs.append(Fq + off); Cs.append(Cc); Rs.append(R)
    V, Fq, Cc, R = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs), np.concatenate(Rs)
    mesh_obj('boucle', V, Fq, col=Cc)
    fz = fuzz(V, R, Cc, 26000 if not FAST else 8000, (0.25e-3, 0.9e-3), 7e-6, rng, T=T, lift=0.5, curl=0.4)
    fob = mesh_obj('fuzz', fz[0], fz[1], col=fz[2]) if fz else None
    zmin = -h - 0.6e-3
    plane(T, zmin, cream * 0.3)
    ztop = np.percentile(V[:, 2], 99.8)
    log(f'  boucle: {len(V) / 1e6:.2f}M verts, {len(PL)} loops, device {st.device}')
    spp = 6 if FAST else 16
    alb = st.render(mat_attr_albedo(), spp, 'boucle_alb')
    hgt = st.render(mat_height(zmin, ztop), spp, 'boucle_hgt', hide=(fob,))[..., 0]
    ao = st.render(mat_ao(1.1e-3, 16), 12 if FAST else 48, 'boucle_ao')[..., 0]
    a, hh, rr = fabric_maps(alb, hgt, ao, ao_k=0.7, h_gamma=0.9)
    write_set('boucle', T, 512, to_target(a, '#e9e2d5'), hh, rr, rough_res=256, kind='fabric',
              notes='ground weave + ~12.5k curled two-ply effect loops (wrapped copies at the tile edge) + mohair fuzz; Cycles geometry render')


def fam_knit():
    """Chunky stockinette: every course is one three-ply wool yarn following a parametric knit-loop path;
    neighbouring courses interlock (heads behind, legs in front). Plies are real helical tubes."""
    nw, nh = 8, 10
    T = 0.18
    w, hr = T / nw, T / nh
    d = 8.6e-3
    rng = np.random.default_rng(41)
    st = Stage(T, 512 // (2 if FAST else 1), ss=2)
    # one stitch, in (stitch width, course height, yarn diameter) units: sinker (back) → neck through the
    # loop below → leg (front) → head side → head top (back, behind the next course) → mirror
    key = np.array([[0.00, -0.12, -0.55], [0.36, -0.36, 0.05], [0.30, 0.12, 0.62], [0.13, 0.58, 0.15],
                    [0.50, 0.84, -0.62], [0.87, 0.58, 0.15], [0.70, 0.12, 0.62], [0.64, -0.36, 0.05]])
    sub = 7
    spc = len(key) * sub                              # samples per stitch
    nst = nw + 6
    rows = []
    for k in range(-3, nh + 3):
        kk = k % nh
        rk = np.random.default_rng(900 + kk)
        pts = []
        for i in range(-3, nw + 3):
            pts.append(key + np.array([i, 0, 0]))
        pts = np.concatenate(pts)                    # control polygon of the whole course
        jit = np.stack([0.03 * np.sin(TAU * pts[:, 0] / nw * m + rk.uniform(0, TAU)) for m in (1, 2, 3)]).sum(0)
        pts = pts + np.stack([jit * 0.6, jit, jit * 0.5], -1)
        # uniform Catmull-Rom through the control points
        Pm, P0, P1, P2 = pts[:-3], pts[1:-2], pts[2:-1], pts[3:]
        tt = np.linspace(0, 1, sub, endpoint=False)[None, :, None]
        seg = 0.5 * ((2 * P0[:, None]) + (-Pm[:, None] + P1[:, None]) * tt
                     + (2 * Pm[:, None] - 5 * P0[:, None] + 4 * P1[:, None] - P2[:, None]) * tt ** 2
                     + (-Pm[:, None] + 3 * P0[:, None] - 3 * P1[:, None] + P2[:, None]) * tt ** 3).reshape(-1, 3)
        rows.append(np.stack([seg[:, 0] * w, (k + 0.5 + seg[:, 1]) * hr, seg[:, 2] * d * 0.5], -1))
    t = np.arange(len(rows[0]))
    P = np.stack(rows)                                # (rows, N, 3)
    Tg, Nr, Bn = frames_pt(P)
    s = arc_len(P)
    i0 = 2 * spc
    S_T = s[:, i0 + nw * spc] - s[:, i0]                              # yarn length of one tile, per course
    whole = lambda L: (S_T / np.maximum(1, np.round(S_T / L)))[:, None]
    plies = 3
    pr = 0.5 * d * 0.52
    rho = 0.5 * d * 0.47
    wool = np.array(hexl('#f3efe8'))
    Vs, Fs, Cs, Rs = [], [], [], []
    off = 0
    for q in range(plies):
        psi = TAU * s / whole(0.016) + TAU * q / plies
        C3 = P + rho * (np.cos(psi)[..., None] * Bn + np.sin(psi)[..., None] * Nr)
        rad = pr * (1 + 0.06 * np.sin(TAU * s / whole(0.05) + q))
        tone = wool * (0.97 + 0.03 * q / plies)
        ph = TAU * s / whole(0.004)
        col = np.broadcast_to(tone, P.shape) * (1 + 0.035 * np.sin(ph * 1.0 + q)[..., None] * np.sin(ph * 0.37 + 2 * q)[..., None])
        V, Fq, Cc, R = tubes(C3, rad, rad, 12, frames='pt', lobes=5, lobe_depth=0.05, twist_len=whole(0.006)[:, 0],
                             col=col, fibre=0.0, s_param=s)
        Vs.append(V); Fs.append(Fq + off); Cs.append(Cc); Rs.append(R); off += len(V)
    V, Fq, Cc, R = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs), np.concatenate(Rs)
    mesh_obj('knit', V, Fq, col=Cc)
    fz = fuzz(V, R, Cc, 70000 if not FAST else 20000, (0.8e-3, 3.2e-3), 12e-6, rng, T=T, lift=0.55, curl=0.5, bright=1.05)
    fob = mesh_obj('fuzz', fz[0], fz[1], col=fz[2]) if fz else None
    zmin = -d * 1.2
    plane(T, zmin, wool * 0.5)   # what shows through the stitch gaps: the throw lies on fabric, not a void
    ztop = np.percentile(V[:, 2], 99.8)
    log(f'  knit: {len(V) / 1e6:.2f}M verts, device {st.device}')
    spp = 6 if FAST else 16
    alb = st.render(mat_attr_albedo(), spp, 'knit_alb')
    hgt = st.render(mat_height(zmin, ztop), spp, 'knit_hgt', hide=(fob,))[..., 0]
    ao = st.render(mat_ao(6e-3, 16), 12 if FAST else 48, 'knit_ao')[..., 0]
    a, hh, rr = fabric_maps(alb, hgt, ao, ao_k=0.72, h_gamma=0.85)
    write_set('knit', T, 512, to_target(a, '#f1ece3'), hh, rr, rough_res=256, kind='fabric',
              notes='8x10 chunky stockinette, 8.6 mm three-ply wool, real ply helices + fuzz; Cycles geometry render')


# ----------------------------------------------------------------------------- shader-node families

def fam_velvet():
    def build(g):
        crush, _ = g.noise(g.torus(1.6, 1.6), 0.0, detail=4, rough=0.55)
        brush, _ = g.noise(g.torus(1.2, 3.2), 4.0, detail=3, rough=0.5)
        fine, _ = g.noise(g.torus(26, 26), 9.0, detail=2, rough=0.6)
        pile, _ = g.noise(g.torus(130, 130), 13.0, detail=1)
        cr = g.ss(crush * 0.7 + brush * 0.3, 0.34, 0.68)
        alb = g.col('#ffffff') * (0.74 + 0.24 * cr + 0.04 * (fine - 0.5) + 0.05 * (pile - 0.5))
        rgh = 0.55 + 0.32 * (1 - cr) + 0.05 * (fine - 0.5)
        hgt = 0.5 + 0.15 * cr + 0.3 * (fine - 0.5) + 0.2 * (pile - 0.5)
        return {'alb': alb, 'rgh': rgh, 'hgt': hgt}
    T = 0.25
    out, dev = proc_render('velvet', T, 512 // (2 if FAST else 1), build)
    log('  velvet device', dev)
    h = norm_height(out['hgt'])
    write_set('velvet', T, 512, to_target(out['alb'], '#e6e0d8'), h, np.clip(out['rgh'], 0, 1), rough_res=256, height_res=256,
              kind='fabric', notes='cotton velvet: crushed-pile field + pile speckle (shader nodes, 4-D torus)')
    write_set('upholstery_luxury', T, 512, to_target(out['alb'], '#5f1f25'),
              share=('velvet_height.webp', 'velvet_rough.webp'), kind='fabric', notes='oxblood colourway')


def fam_leather():
    def build(g):
        warp, wc = g.noise(g.torus(2.2, 2.2), 2.0, detail=3)
        wv = (wc - 0.5) * 0.9
        e1, _ = g.voronoi(g.torus(13, 13), 0.0, 'DISTANCE_TO_EDGE', rand=0.95, warp=wv)
        f1, _ = g.voronoi(g.torus(13, 13), 0.0, 'F1', rand=0.95, warp=wv)
        e2, _ = g.voronoi(g.torus(31, 31), 5.0, 'DISTANCE_TO_EDGE', rand=1.0, warp=wv * 1.5)
        mott, _ = g.noise(g.torus(3, 3), 7.0, detail=4)
        fine, _ = g.noise(g.torus(90, 90), 11.0, detail=2)
        crease = 1 - g.ss(e1, 0.0, 0.11)
        crease2 = (1 - g.ss(e2, 0.0, 0.07)) * 0.45
        dome = 1 - g.ss(f1, 0.0, 0.75) * 0.5
        alb = g.col('#ffffff') * (0.95 - 0.2 * crease - 0.08 * crease2 + 0.06 * (mott - 0.5) + 0.03 * (fine - 0.5))
        rgh = 0.42 + 0.22 * crease + 0.08 * crease2 + 0.06 * (fine - 0.5)
        hgt = 0.6 * dome - 0.55 * crease - 0.2 * crease2 + 0.05 * (fine - 0.5)
        return {'alb': alb, 'rgh': rgh, 'hgt': hgt}
    T = 0.15
    out, dev = proc_render('leather', T, 512 // (2 if FAST else 1), build)
    write_set('leather', T, 512, to_target(out['alb'], '#f2efea'), norm_height(out['hgt']), np.clip(out['rgh'], 0, 1),
              rough_res=256, height_res=256, kind='leather', notes='pebble grain: warped Voronoi cells and creases at two scales')


WOODS = {
    # rings per tile (integer → periodic) · warp amplitudes in rings · palette light→dark · ring/pore styling
    'oak_warm': dict(rings=170, A1=7.0, A2=1.4, A3=5.0,
                     ramp=[(0.0, '#d9bd94'), (0.35, '#cba87a'), (0.7, '#bb9465'), (1.0, '#a27a4d')],
                     late_dark=0.2, line_dark=0.2, pore_col='#6e4c2e', pore_a=0.62, pore_t=0.58, rays=True,
                     ray_col='#e6cfa8', ray_a=0.45, rough=0.5, seed=3.0),
    'oak_natural': dict(rings=170, A1=6.0, A2=1.2, A3=4.0,
                        ramp=[(0.0, '#e9d8bd'), (0.4, '#dfc8a5'), (0.7, '#d2b893'), (1.0, '#c0a27a')],
                        late_dark=0.15, line_dark=0.13, pore_col='#f3eadb', pore_a=0.4, pore_t=0.6, rays=True,
                        ray_col='#f3e8d6', ray_a=0.4, rough=0.56, seed=13.0, pore_light=True),
    'walnut': dict(rings=120, A1=13.0, A2=3.0, A3=6.0,
                   ramp=[(0.0, '#8d6446'), (0.3, '#734d33'), (0.6, '#5c3c28'), (0.85, '#4b2f20'), (1.0, '#3b2519')],
                   late_dark=0.24, line_dark=0.16, pore_col='#24150d', pore_a=0.55, pore_t=0.62, rays=False,
                   ray_col='#8a6143', ray_a=0.0, rough=0.44, seed=23.0, streaks=True),
}


def wood_build(P):
    """Rift/flat-cut board. Growth rings are iso-lines of a warped phase (integer rings per tile so the board
    repeats); each ring = porous earlywood line → light earlywood → darkening latewood → sharp boundary.
    Pores are dashes elongated along the grain, rays (oak) are short flecks across it."""
    def build(g):
        S = P['seed']
        warp_lo, _ = g.noise(g.torus(1.0, 0.35), S, detail=2, rough=0.5)
        warp_mid, _ = g.noise(g.torus(5.0, 1.2), S + 3.1, detail=3, rough=0.55)
        bunch, _ = g.noise(g.torus(3.0, 0.3), S + 4.4, detail=2)
        wig, _ = g.noise(g.torus(40, 4.0), S + 5.3, detail=2)
        phase = (g.u * P['rings'] + P['A1'] * (warp_lo - 0.5) + P['A2'] * (warp_mid - 0.5)
                 + P['A3'] * (bunch - 0.5) + 0.3 * (wig - 0.5))
        r = phase.fract()
        early = 1 - g.ss(r, 0.0, 0.17)
        late = g.ss(r, 0.42, 0.97)
        edge = g.ss(r, 0.86, 0.995)
        vary, _ = g.noise(g.torus(30, 5.0), S + 6.6, detail=2)
        k = 0.55 + 0.9 * (vary - 0.5) + 0.45
        streak, _ = g.noise(g.torus(70, 1.4), S + 9.7, detail=3, rough=0.6)
        hue, _ = g.noise(g.torus(2.5, 0.8), S + 1.7, detail=3)
        tone = 0.45 + 1.2 * (hue - 0.5) + 0.6 * (streak - 0.5) + 0.3 * (warp_lo - 0.5)
        if P.get('streaks'):
            dk, _ = g.noise(g.torus(9, 0.9), S + 2.9, detail=4, rough=0.6)
            tone = tone + 0.8 * g.ss(dk, 0.55, 0.75)
        base = g.ramp(g.clamp(tone), P['ramp'])
        alb = base * (1 - P['late_dark'] * late * k - P['line_dark'] * edge * k)
        pore_n, _ = g.noise(g.torus(300, 22), S + 7.0, detail=1, rough=0.5)
        pores = g.ss(pore_n, P['pore_t'], P['pore_t'] + 0.06) * (0.18 + 0.82 * early)
        fine_p, _ = g.noise(g.torus(520, 60), S + 8.0, detail=1)
        pores = (pores + 0.3 * g.ss(fine_p, 0.67, 0.73)).min(1.0)
        alb = g.mix(alb, P['pore_col'], pores * P['pore_a'])
        rgh = P['rough'] + 0.24 * pores + 0.05 * late + 0.04 * (streak - 0.5)
        if P['rays']:
            ray_n, _ = g.noise(g.torus(16, 210), S + 21.0, detail=1)
            mask, _ = g.noise(g.torus(3, 2), S + 33.0, detail=1)
            rays = g.ss(ray_n, 0.7, 0.76) * g.ss(mask, 0.4, 0.6)
            alb = g.mix(alb, P['ray_col'], rays * P['ray_a'])
            rgh = rgh - 0.12 * rays
        hgt = 0.62 - (0.25 if P.get('pore_light') else 0.5) * pores + 0.12 * late + 0.05 * (streak - 0.5)
        return {'alb': alb, 'rgh': rgh, 'hgt': hgt}
    return build


def fam_wood(name):
    P = WOODS[name]
    T = 0.6
    out, dev = proc_render(name, T, 1024 // (2 if FAST else 1), wood_build(P))
    log(f'  {name} device {dev}')
    write_set(name, T, 1024, out['alb'], norm_height(out['hgt']), np.clip(out['rgh'], 0, 1), rough_res=512,
              height_res=512, kind='wood', notes='rift-cut grain: periodic growth rings, earlywood pores, medullary flecks (oak)')


STONES = {
    'travertine': dict(kind='trav'), 'limestone': dict(kind='lime'), 'rosso_levanto': dict(kind='rosso'),
}


def stone_build(kind):
    def trav(g):
        b1, _ = g.noise(g.torus(0.5, 1.6), 1.0, detail=3, rough=0.55)
        b2, _ = g.noise(g.torus(1.4, 5.0), 2.0, detail=3)
        ph = g.v * 7 + 2.2 * (b1 - 0.5) + 0.6 * (b2 - 0.5)
        ph2 = g.v * 23 + 3.4 * (b1 - 0.5) + 1.2 * (b2 - 0.5)
        band = g.ramp(ph.fract(), [(0.0, '#e2d3b9'), (0.18, '#d9c7a8'), (0.36, '#cfb994'), (0.48, '#c1a77f'),
                                   (0.56, '#dccbae'), (0.78, '#d5c2a2'), (1.0, '#e2d3b9')])
        f2 = ph2.fract()
        line = g.ss((f2 - 0.5).abs(), 0.44, 0.5)
        lmask, _ = g.noise(g.torus(2.0, 6.0), 3.0, detail=2)
        cloud, _ = g.noise(g.torus(3, 3), 4.0, detail=5, rough=0.6)
        alb = band * (0.96 + 0.1 * (cloud - 0.5) - 0.12 * line * g.ss(lmask, 0.35, 0.65))
        pit_n, _ = g.noise(g.torus(7, 44), 6.0, detail=2, rough=0.6)
        pit_m, _ = g.noise(g.torus(1.2, 4.5), 8.0, detail=2)
        pits = g.ss(pit_n, 0.63, 0.68) * g.ss(pit_m, 0.3, 0.55)
        micro_n, _ = g.noise(g.torus(28, 120), 12.0, detail=1)
        micro = g.ss(micro_n, 0.68, 0.73) * 0.8
        alb = g.mix(alb, '#9d8865', pits * 0.85)
        alb = g.mix(alb, '#b29a76', micro * 0.55)
        speck, _ = g.noise(g.torus(90, 90), 14.0, detail=1)
        alb = alb * (1 + 0.035 * (speck - 0.5))
        rgh = 0.48 + 0.08 * (cloud - 0.5) - 0.14 * pits + 0.08 * micro
        hgt = 0.7 - 0.55 * pits - 0.25 * micro + 0.02 * (speck - 0.5)
        return {'alb': alb, 'rgh': rgh, 'hgt': hgt}

    def lime(g):
        cloud, _ = g.noise(g.torus(2.2, 2.2), 1.0, detail=6, rough=0.6)
        cloud2, _ = g.noise(g.torus(9, 9), 2.0, detail=4)
        base = g.ramp(g.clamp(0.5 + 1.4 * (cloud - 0.5)), [(0.0, '#d8cebd'), (0.5, '#e3dbcd'), (1.0, '#ebe5da')])
        grain, _ = g.noise(g.torus(45, 45), 3.0, detail=2)
        sp, _ = g.voronoi(g.torus(60, 60), 4.0, 'F1', rand=1.0)
        specks = 1 - g.ss(sp, 0.05, 0.12)
        fr, _ = g.voronoi(g.torus(14, 22), 5.0, 'F1', rand=1.0)
        frm, _ = g.noise(g.torus(5, 5), 7.0, detail=2)
        frag = (1 - g.ss(fr, 0.05, 0.11)) * g.ss(frm, 0.5, 0.65)
        vein = g.ss(g.ridge(g.torus(1.5, 2.5), 6.0, detail=5), 0.975, 0.995) * 0.5
        alb = base * (0.985 + 0.05 * (cloud2 - 0.5) + 0.025 * (grain - 0.5))
        alb = g.mix(alb, '#a69a86', specks * 0.5)
        alb = g.mix(alb, '#c5b9a3', frag * 0.7)
        alb = g.mix(alb, '#c9bca5', vein)
        rgh = 0.55 + 0.04 * (grain - 0.5) + 0.06 * specks
        hgt = 0.65 + 0.03 * (grain - 0.5) - 0.35 * specks - 0.2 * frag
        return {'alb': alb, 'rgh': rgh, 'hgt': hgt}

    def rosso(g):
        _, wc = g.noise(g.torus(1.6, 1.6), 1.0, detail=4, rough=0.6)
        warp = (wc - 0.5) * 1.6
        e1, c1 = g.voronoi(g.torus(1.9, 1.9), 0.0, 'DISTANCE_TO_EDGE', rand=1.0, warp=warp)
        f1, cc1 = g.voronoi(g.torus(1.9, 1.9), 0.0, 'F1', rand=1.0, warp=warp)
        _, wc2 = g.noise(g.torus(5, 5), 2.0, detail=3)
        warp2 = warp + (wc2 - 0.5) * 0.9
        e2, _ = g.voronoi(g.torus(5.5, 5.5), 3.0, 'DISTANCE_TO_EDGE', rand=1.0, warp=warp2)
        f2, cc2 = g.voronoi(g.torus(5.5, 5.5), 3.0, 'F1', rand=1.0, warp=warp2)
        sel1 = g.vmath('DOT_PRODUCT', cc1, g.vec(0.33, 0.33, 0.34))
        sel2 = g.vmath('DOT_PRODUCT', cc2, g.vec(0.33, 0.33, 0.34))
        s1 = F(g, sel1.s.node.outputs['Value'])
        s2 = F(g, sel2.s.node.outputs['Value'])
        clast = g.ramp(s1, [(0.0, '#4a1c1e'), (0.3, '#6a2a2b'), (0.55, '#7b3230'), (0.75, '#5d2426'), (0.9, '#6b3a33'), (1.0, '#57504a')], 'LINEAR')
        clast2 = g.ramp(s2, [(0.0, '#5a2225'), (0.45, '#6e2c2c'), (0.8, '#82403a'), (1.0, '#3e1a1b')], 'LINEAR')
        mnoise, _ = g.noise(g.torus(4, 4), 9.0, detail=3)
        alb = g.mix(clast, clast2, g.ss(mnoise, 0.45, 0.6) * 0.6)
        cloud, _ = g.noise(g.torus(12, 12), 4.0, detail=5, rough=0.62)
        alb = alb * (0.88 + 0.24 * (cloud - 0.5))
        wn, _ = g.noise(g.torus(3, 3), 5.0, detail=2)
        width = 0.012 + 0.04 * g.ss(wn, 0.3, 0.8)
        vein1 = 1 - g.ss(e1, width * 0.4, width)
        halo1 = (1 - g.ss(e1, width, width * 3.0)) * 0.25
        vein2 = (1 - g.ss(e2, 0.004, 0.02)) * g.ss(mnoise, 0.35, 0.55)
        crack = g.ss(g.ridge(g.torus(6, 6), 6.0, detail=4), 0.99, 0.999) * 0.7
        crack2 = g.ss(g.ridge(g.torus(2.2, 2.2), 7.0, detail=4), 0.992, 0.999) * 0.9
        veins = (vein1 + vein2 * 0.85 + crack + crack2).min(1.0)
        vcol = g.mix(g.col('#e9ddd0'), g.col('#d9c7b7'), cloud)
        alb = g.mix(alb, '#8c4a42', halo1)
        alb = g.mix(alb, vcol, veins)
        dots, _ = g.noise(g.torus(80, 80), 8.0, detail=1)
        alb = alb * (1 + 0.05 * (dots - 0.5))
        rgh = 0.1 + 0.04 * veins + 0.03 * (cloud - 0.5)
        hgt = 0.6 - 0.25 * vein1 - 0.15 * crack + 0.02 * (dots - 0.5)
        return {'alb': alb, 'rgh': rgh, 'hgt': hgt}

    return {'trav': trav, 'lime': lime, 'rosso': rosso}[kind]


def fam_stone(name):
    T = 1.2
    out, dev = proc_render(name, T, 1024 // (2 if FAST else 1), stone_build(STONES[name]['kind']))
    log(f'  {name} device {dev}')
    write_set(name, T, 1024, out['alb'], norm_height(out['hgt']), np.clip(out['rgh'], 0, 1), rough_res=512,
              height_res=512, kind='stone', q=80 if name == 'rosso_levanto' else 86, notes={'travertine': 'vein-cut travertine, honed and filled', 'limestone': 'honed limestone',
                                   'rosso_levanto': 'polished Rosso Levanto breccia'}[name])


def fam_brushed():
    def build(g):
        a, _ = g.noise(g.torus(0.6, 160), 1.0, detail=4, rough=0.6)
        b, _ = g.noise(g.torus(2.5, 420), 2.0, detail=2)
        sc, _ = g.noise(g.torus(1.2, 900), 3.0, detail=1)
        scr = g.ss(sc, 0.78, 0.82) * 0.5
        v = 0.62 * (a - 0.5) + 0.38 * (b - 0.5)
        rgh = 0.5 + 0.55 * v + 0.12 * scr
        hgt = 0.5 + 0.7 * v - 0.2 * scr
        return {'rgh': rgh, 'hgt': hgt}
    T = 0.3
    out, dev = proc_render('brushed', T, 512 // (2 if FAST else 1), build)
    write_set('brushed', T, 512, None, norm_height(out['hgt']), np.clip(out['rgh'], 0, 1), rough_res=256, height_res=256,
              kind='metal', notes='brushed metal: anisotropic streaks + sparse scratches (roughness and height only)')


FAMILIES = {
    'upholstery_warm': fam_upholstery_warm,
    'linen': fam_linen,
    'boucle': fam_boucle,
    'knit': fam_knit,
    'velvet': fam_velvet,
    'leather': fam_leather,
    'oak_warm': lambda: fam_wood('oak_warm'),
    'oak_natural': lambda: fam_wood('oak_natural'),
    'walnut': lambda: fam_wood('walnut'),
    'travertine': lambda: fam_stone('travertine'),
    'limestone': lambda: fam_stone('limestone'),
    'rosso_levanto': lambda: fam_stone('rosso_levanto'),
    'brushed': fam_brushed,
}


def main():
    t0 = time.time()
    done, failed = [], []
    for name, fn in FAMILIES.items():
        if ONLY and name not in ONLY:
            continue
        log(f'== {name}')
        try:
            fn()
            done.append(name)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed.append(name)
            log(f'  FAILED {name}: {e}')
    total = sum(sum(m.get('bytes', {}).values()) for m in MANIFEST.values())
    man = {
        'generator': 'scripts/build_material_textures.py (Blender %s, Cycles)' % bpy.app.version_string,
        'convention': 'UV in metres / tile_m; height in R (bumpMap), roughness in G (roughnessMap); albedo sRGB',
        'total_bytes': total,
        'materials': dict(sorted(MANIFEST.items())),
    }
    if not FAST:
        with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
            json.dump(man, f, indent=1, ensure_ascii=False)
    log(f'done {done} failed {failed} in {time.time() - t0:.1f}s · library {total / 1024:.0f} KB')


main()
