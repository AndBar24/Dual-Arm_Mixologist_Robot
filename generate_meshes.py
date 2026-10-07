#!/usr/bin/env python3
"""
Genera le mesh STL (in metri) del Dual-Arm Mixologist.
Ogni link e' costruito lungo il proprio asse z, come nell'xacro:
  link 1 (0.10 m)  colonna di spalla
  link 2,4,6       moduli sferici (r = 0.04 m) con flange sull'asse del giunto
  link 3 (0.35 m)  braccio
  link 5 (0.35 m)  avambraccio
  link 7 (0.15 m)  polso + pinza, con la punta (TCP) a z = 0.15 m
Uso:  python3 generate_meshes.py [cartella_di_output]
"""
import struct
import sys
import numpy as np

N_SEG = 72  # facce lungo la circonferenza


# ----------------------------------------------------------------------------
# Primitive
# ----------------------------------------------------------------------------
def lathe(profile, n=N_SEG):
    """Solido di rotazione attorno a z. profile = [(r, z), ...] dal basso verso l'alto."""
    prof = np.asarray(profile, dtype=float)
    th = np.linspace(0.0, 2*np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    tris = []
    for i in range(len(prof) - 1):
        (r0, z0), (r1, z1) = prof[i], prof[i + 1]
        for j in range(n):
            k = (j + 1) % n
            a = (r0*c[j], r0*s[j], z0)
            b = (r0*c[k], r0*s[k], z0)
            d = (r1*c[j], r1*s[j], z1)
            e = (r1*c[k], r1*s[k], z1)
            tris.append((a, b, d))
            tris.append((b, e, d))
    return _clean(np.array(tris, dtype=float))


def _clean(tris):
    """Elimina i triangoli degeneri (area nulla ai poli)."""
    v1 = tris[:, 1] - tris[:, 0]
    v2 = tris[:, 2] - tris[:, 0]
    area = np.linalg.norm(np.cross(v1, v2), axis=1)
    return tris[area > 1e-12]


def arc(cr, cz, rad, a0, a1, n=8):
    a = np.radians(np.linspace(a0, a1, n))
    return [(cr + rad*np.cos(t), cz + rad*np.sin(t)) for t in a]


def rounded_cylinder(r, z0, z1, rf=0.002):
    """Cilindro con spigoli raccordati."""
    p = [(0.0, z0)]
    p += arc(r - rf, z0 + rf, rf, -90, 0)
    p += arc(r - rf, z1 - rf, rf, 0, 90)
    p += [(0.0, z1)]
    return lathe(p)


def sphere(r, n_arc=24):
    p = [(r*np.cos(t), r*np.sin(t)) for t in np.radians(np.linspace(-90, 90, n_arc))]
    p[0] = (0.0, p[0][1])
    p[-1] = (0.0, p[-1][1])
    return lathe(p)


def box(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    centre = v.mean(axis=0)
    tris = []
    for q in quads:
        for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            t = v[list(tri)]
            n = np.cross(t[1] - t[0], t[2] - t[0])
            if np.dot(n, t.mean(axis=0) - centre) < 0:   # normale verso l'esterno
                t = t[[0, 2, 1]]
            tris.append(t)
    return np.array(tris)


def tube_profile(ctrl, length, step=0.0025, smooth=5):
    """Raggio r(z) interpolato e lisciato; restituisce la funzione e il profilo di rotazione."""
    z = np.arange(0.0, length + 1e-9, step)
    zc, rc = zip(*ctrl)
    r = np.interp(z, zc, rc)
    k = np.ones(2*smooth + 1) / (2*smooth + 1)
    rp = np.pad(r, smooth, mode='edge')
    r = np.convolve(rp, k, mode='valid')
    prof = [(0.0, 0.0)] + list(zip(r, z)) + [(0.0, length)]
    f = lambda zz: float(np.interp(zz, z, r))
    return f, prof


def merge(*parts):
    return np.concatenate(parts, axis=0)


# ----------------------------------------------------------------------------
# STL binario
# ----------------------------------------------------------------------------
def write_stl(path, tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    with open(path, 'wb') as fh:
        fh.write(b'Dual-Arm Mixologist'.ljust(80, b' '))
        fh.write(struct.pack('<I', len(tris)))
        for nn, t in zip(n, tris):
            fh.write(struct.pack('<12fH', *nn, *t.reshape(-1), 0))
    print(f"{path}  ({len(tris)} triangoli)")


# ----------------------------------------------------------------------------
# Link
# ----------------------------------------------------------------------------
def link1():
    """Colonna di spalla, z in [0, 0.10]."""
    body = lathe([(0.0, 0.012), (0.0455, 0.012), (0.0425, 0.030), (0.040, 0.045),
                  (0.040, 0.100), (0.0, 0.100)])
    accent = merge(rounded_cylinder(0.050, 0.0, 0.012, 0.002),
                   rounded_cylinder(0.0425, 0.050, 0.057, 0.0012))
    return body, accent


def module():
    """Modulo sferico di giunto: sfera r = 0.04 con flange sull'asse z del giunto."""
    body = sphere(0.040)
    accent = merge(rounded_cylinder(0.027, 0.034, 0.043, 0.002),
                   rounded_cylinder(0.027, -0.043, -0.034, 0.002))
    return body, accent


def upper_arm():
    f, prof = tube_profile([(0.0, 0.040), (0.06, 0.038), (0.16, 0.034),
                            (0.28, 0.036), (0.35, 0.040)], 0.35)
    body = lathe(prof)
    accent = merge(rounded_cylinder(f(0.050) + 0.0015, 0.046, 0.053, 0.0012),
                   rounded_cylinder(f(0.300) + 0.0015, 0.297, 0.304, 0.0012))
    return body, accent


def forearm():
    f, prof = tube_profile([(0.0, 0.038), (0.05, 0.036), (0.25, 0.029),
                            (0.35, 0.032)], 0.35)
    body = lathe(prof)
    accent = merge(rounded_cylinder(f(0.050) + 0.0015, 0.046, 0.053, 0.0012),
                   rounded_cylinder(f(0.290) + 0.0015, 0.287, 0.294, 0.0012))
    return body, accent


def hand():
    """Polso e pinza aperta. Le dita si affacciano lungo y, la punta (TCP) e' a z = 0.15."""
    body = rounded_cylinder(0.030, 0.0, 0.050, 0.002)
    gripper = merge(
        rounded_cylinder(0.034, 0.048, 0.056, 0.0015),          # flangia
        box(-0.020, 0.020, -0.058, 0.058, 0.056, 0.082),        # palmo
        box(-0.016, 0.016, 0.044, 0.058, 0.082, 0.150),         # dito +y
        box(-0.016, 0.016, -0.058, -0.044, 0.082, 0.150),       # dito -y
        box(-0.012, 0.012, 0.040, 0.044, 0.110, 0.150),         # pad +y
        box(-0.012, 0.012, -0.044, -0.040, 0.110, 0.150),       # pad -y
    )
    return body, gripper


PARTS = {
    'link1': link1, 'module': module, 'upper_arm': upper_arm,
    'forearm': forearm, 'hand': hand,
}

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    for name, fn in PARTS.items():
        body, accent = fn()
        write_stl(f"{out}/{name}_body.stl", body)
        write_stl(f"{out}/{name}_accent.stl", accent)
