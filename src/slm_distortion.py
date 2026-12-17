#!/usr/bin/env python3
"""
slm_distortion: predict and compensate the distortion of metal parts printed by
laser powder bed fusion (SLM, LPBF), using the inherent strain method.

1. The STL is turned into voxels and the part is built up in groups of layers.
   Each new group brings its inherent strain while the plate holds the bottom.
2. The part is released from the plate and springs back.
3. Optionally the shape is corrected in the opposite direction and solved again.

Units: mm, N, MPa. The part must stand on the plate with its lowest Z.

Copyright (c) 2026 Rare Kolesar. MIT License.
"""

import argparse
import json
import struct
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

# Defaults for as printed Ti6Al4V. These are ASSUMPTIONS: calibrate them.
E_DEFAULT, NU_DEFAULT = 110e3, 0.34
EPS_XY_DEFAULT, EPS_Z_DEFAULT = -0.003, -0.005


# ------------------------------------------------------------------ STL

_STL = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + n * 50 == len(data):
            return np.frombuffer(data, _STL, count=n, offset=84)["v"].astype(float)
    tok = data.decode("latin-1").split()
    vals = [[float(x) for x in tok[i + 1:i + 4]] for i, t in enumerate(tok) if t == "vertex"]
    if not vals or len(vals) % 3:
        raise ValueError("Not a valid STL file")
    return np.array(vals).reshape(-1, 3, 3)


def write_stl(path, tri):
    tri = np.asarray(tri, np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    rec = np.zeros(len(tri), _STL)
    rec["n"] = n / np.maximum(ln, 1e-30)
    rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(b"slm_distortion".ljust(80) + struct.pack("<I", len(tri)) + rec.tobytes())


def stl_volume(tri):
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)


def open_edges(tri):
    """Number of directed edges without a partner. 0 means a closed mesh."""
    _, inv = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = int(f.max()) + 1
    key, rev = e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]
    return int((~np.isin(key, rev)).sum())


# ------------------------------------------------------------------ voxels

def occupancy(tri, xs, ys, zs):
    """Which grid points are inside, by counting crossings of vertical rays."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    occ = np.zeros((nx, ny, nz), bool)
    h = xs[1] - xs[0]
    ymin, ymax = tri[:, :, 1].min(1), tri[:, :, 1].max(1)
    for j, y in enumerate(ys):
        T = tri[(ymin < y) & (ymax > y)]
        if not len(T):
            continue
        s = T[:, :, 1] > y
        lone = np.where(s[:, 0] == s[:, 1], 2, np.where(s[:, 0] == s[:, 2], 1, 0))
        i = np.arange(len(T))
        P, Q, R = T[i, lone], T[i, (lone + 1) % 3], T[i, (lone + 2) % 3]
        A = P + (Q - P) * ((y - P[:, 1]) / (Q[:, 1] - P[:, 1]))[:, None]
        B = P + (R - P) * ((y - P[:, 1]) / (R[:, 1] - P[:, 1]))[:, None]
        lo, hi = np.minimum(A[:, 0], B[:, 0]), np.maximum(A[:, 0], B[:, 0])
        i0 = np.clip(np.ceil((lo - xs[0]) / h).astype(int), 0, nx)
        i1 = np.clip(np.ceil((hi - xs[0]) / h).astype(int), 0, nx)
        cnt = i1 - i0
        if not cnt.any():
            continue
        seg = np.repeat(np.arange(len(T)), cnt)
        ii = np.repeat(i0, cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        z = A[seg, 2] + (xs[ii] - A[seg, 0]) * (B[seg, 2] - A[seg, 2]) / (B[seg, 0] - A[seg, 0])
        k = np.clip(np.ceil((z - zs[0]) / h).astype(int), 0, nz)
        hist = np.bincount(ii * (nz + 1) + k, minlength=nx * (nz + 1)).reshape(nx, nz + 1)
        occ[:, j] = np.cumsum(hist, 1)[:, :nz] % 2 == 1
    return occ


def voxelize(tri, h):
    """tri must start at (0, 0, 0). A tiny shift keeps rays off the model edges."""
    n = np.ceil(tri.reshape(-1, 3).max(0) / h - 1e-9).astype(int) + 1
    shift = np.array([0.3183, 0.2718, 0.0]) * h * 1e-3
    return occupancy(tri, *(h * (np.arange(n[a]) + 0.5) + shift[a] for a in range(3)))


CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


def voxel_mesh(occ, h):
    """Return (node coordinates, hexahedra, layer index of each element)."""
    ijk = np.argwhere(occ)
    shape = np.array(occ.shape) + 1
    ids = np.ravel_multi_index(np.moveaxis(ijk[:, None] + CORNERS, -1, 0), shape)
    used, inv = np.unique(ids, return_inverse=True)
    P = np.stack(np.unravel_index(used, shape), 1) * float(h)
    return P, inv.reshape(ids.shape), ijk[:, 2]


def surface_nodes(C):
    faces = C[:, [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]]].reshape(-1, 4)
    _, inv, cnt = np.unique(np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True)
    quads = faces[cnt[inv.ravel()] == 1]
    return np.unique(quads), quads


# ------------------------------------------------------------------ finite elements
# 8 node hexahedron with incompatible modes, so thin walls are not too stiff in bending

XI = 2.0 * CORNERS - 1
GP = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) / np.sqrt(3)


def stiffness_tensor(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.diag([2 * mu] * 3 + [mu] * 3)
    D[:3, :3] += lam
    return D


def _dN(p):
    a = 1 + XI * p
    return 0.125 * np.stack([XI[:, 0] * a[:, 1] * a[:, 2], XI[:, 1] * a[:, 0] * a[:, 2],
                             XI[:, 2] * a[:, 0] * a[:, 1]], 1)


def _B(G):
    B = np.zeros((len(G), 6, 3 * G.shape[1]))
    for row, pairs in enumerate([[(0, 0)], [(1, 1)], [(2, 2)], [(0, 1), (1, 0)], [(1, 2), (2, 1)], [(0, 2), (2, 0)]]):
        for dof, der in pairs:
            B[:, row, dof::3] = G[:, :, der]
    return B


def element_matrices(X, D):
    """X: (elements, 8, 3). Incompatible modes are condensed out of Ke."""
    n = len(X)
    J0 = np.einsum("ij,eik->ejk", _dN(np.zeros(3)), X)
    detJ0, J0inv = np.linalg.det(J0), np.linalg.inv(J0)
    Kuu, Kua, Kaa = np.zeros((n, 24, 24)), np.zeros((n, 24, 9)), np.zeros((n, 9, 9))
    Bus, Bas, ws = [], [], []
    for p in GP:
        J = np.einsum("ij,eik->ejk", _dN(p), X)
        w = np.linalg.det(J)
        Bu = _B(np.einsum("ij,ekj->eik", _dN(p), np.linalg.inv(J)))
        Ba = _B(np.einsum("ij,ekj->eik", np.diag(-2 * p), J0inv) * (detJ0 / w)[:, None, None])
        for K, L, R in ((Kuu, Bu, Bu), (Kua, Bu, Ba), (Kaa, Ba, Ba)):
            K += np.einsum("eji,ejk->eik", L, D @ R) * w[:, None, None]
        Bus.append(Bu)
        Bas.append(Ba)
        ws.append(w)
    Kaa_inv = np.linalg.inv(Kaa)
    return dict(Ke=Kuu - Kua @ Kaa_inv @ Kua.transpose(0, 2, 1), Kua=Kua, Kaa_inv=Kaa_inv,
                Bu=np.stack(Bus, 1), Ba=np.stack(Bas, 1), w=np.stack(ws, 1))


def element_load(em, D, eps):
    """Nodal forces equivalent to the inherent strain eps (elements, 6)."""
    s = eps @ D
    fu = np.einsum("egji,ej,eg->ei", em["Bu"], s, em["w"])
    fa = np.einsum("egji,ej,eg->ei", em["Ba"], s, em["w"])
    return fu - np.einsum("eij,ejk,ek->ei", em["Kua"], em["Kaa_inv"], fa), fa


def element_stress(em, D, ue, fa, eps):
    alpha = np.einsum("eij,ej->ei", em["Kaa_inv"], fa - np.einsum("eji,ej->ei", em["Kua"], ue))
    strain = np.einsum("egij,ej->egi", em["Bu"], ue) + np.einsum("egij,ej->egi", em["Ba"], alpha)
    return (strain - eps[:, None]) @ D


def von_mises(s):
    d = s[..., :3] - np.roll(s[..., :3], -1, -1)
    return np.sqrt(0.5 * (d ** 2).sum(-1) + 3 * (s[..., 3:] ** 2).sum(-1))


def element_dofs(C):
    return (3 * C[:, :, None] + np.arange(3)).reshape(len(C), 24)


def assemble(Ke, C, ndof):
    d = element_dofs(C)
    return sp.csr_matrix((Ke.ravel(), (np.repeat(d, 24, 1).ravel(), np.tile(d, (1, 24)).ravel())), shape=(ndof, ndof))


def assemble_vector(fe, C, ndof):
    return np.bincount(element_dofs(C).ravel(), fe.ravel(), minlength=ndof)


def solve(K, f, fixed, tol=1e-9):
    """Solve K u = f with u[fixed] = 0. Direct for small systems, otherwise CG."""
    diag = K.diagonal()
    free = diag > 0                       # nodes that are not printed yet have no stiffness
    free[fixed] = False
    idx = np.nonzero(free)[0]
    A = K[idx][:, idx]
    u = np.zeros(len(f))
    if len(idx) < 20000:
        u[idx] = sla.spsolve(A.tocsc(), f[idx])
        return u
    M = sla.LinearOperator(A.shape, matvec=lambda v: v.ravel() / diag[idx])
    u[idx], info = sla.cg(A, f[idx], rtol=tol, maxiter=50000, M=M)
    if info:
        raise RuntimeError("Solver did not converge. Check that every part of the model is connected to the plate.")
    return u


# ------------------------------------------------------------------ build simulation

class Build:
    """Layer by layer build of a hexahedral mesh standing on the plate at z = 0."""

    def __init__(self, P, C, group, E=E_DEFAULT, nu=NU_DEFAULT, eps_xy=EPS_XY_DEFAULT, eps_z=EPS_Z_DEFAULT,
                 log=lambda m: None):
        self.P, self.C, self.nd = P, C, 3 * len(P)
        self.D = stiffness_tensor(E, nu)
        self.em = element_matrices(P[C], self.D)
        self.eps = np.tile([eps_xy, eps_xy, eps_z, 0, 0, 0], (len(C), 1)).astype(float)
        self.fe, self.fa = element_load(self.em, self.D, self.eps)
        self.dofs = element_dofs(C)
        self.plate = np.nonzero(np.abs(P[:, 2]) < 1e-6)[0]
        fixed = element_free(self.plate)
        self.u = np.zeros(self.nd)
        self.ue = np.zeros((len(C), 24))  # displacement since each element was deposited
        self.reaction = np.zeros(self.nd)
        self.K = sp.csr_matrix((self.nd, self.nd))
        levels = np.unique(group)
        for g in levels:
            new, active = group == g, group <= g
            self.K = self.K + assemble(self.em["Ke"][new], C[new], self.nd)
            f = assemble_vector(self.fe[new], C[new], self.nd)
            du = solve(self.K, f, fixed)
            self.u += du
            self.ue[active] += du[self.dofs[active]]
            self.reaction[fixed] += (self.K @ du - f)[fixed]
            log(f"  layers {g + 1}/{levels[-1] + 1}: {active.sum()} elements")

    def stress(self, extra=None):
        ue = self.ue if extra is None else self.ue + extra[self.dofs]
        return von_mises(element_stress(self.em, self.D, ue, self.fa, self.eps)).max(1)

    def release(self):
        """Cut the part off the plate. Return the additional displacement (springback)."""
        x, y = self.P[self.plate, 0], self.P[self.plate, 1]
        a, b, c = (self.plate[i] for i in (np.argmin(x + y), np.argmax(x - y), np.argmax(y - x)))
        return solve(self.K, -self.reaction, [3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2])


def element_free(nodes):
    return (3 * np.asarray(nodes)[:, None] + np.arange(3)).ravel()


def align(X, Y, sel):
    """Move Y rigidly so that its points sel fit X best (Kabsch)."""
    cx, cy = X[sel].mean(0), Y[sel].mean(0)
    U, _, Vt = np.linalg.svd((Y[sel] - cy).T @ (X[sel] - cx))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return (Y - cy) @ R.T + cx


def move_surface(tri, P0, shift):
    """Carry node displacements over to the original smooth STL."""
    V, inv = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    d, nn = cKDTree(P0).query(V, k=min(8, len(P0)))
    w = 1 / np.maximum(d, 1e-3) ** 2
    V = V + np.einsum("vk,vkd->vd", w / w.sum(1, keepdims=True), shift[nn])
    return V[inv.ravel()].reshape(-1, 3, 3)


def simulate(tri, h=2.0, layer=3.0, compensate=0, log=lambda m: None, **material):
    """Full analysis of an STL (n, 3, 3). Return (report, predicted STL, compensated STL or None)."""
    low = tri.reshape(-1, 3).min(0)
    tri = tri - low
    P0, C, k = voxel_mesh(voxelize(tri, h), h)
    if not len(C) or not (k == 0).any():
        raise ValueError("Voxels are too coarse for this model, use a smaller --voxel")
    if sp.csgraph.connected_components(assemble(np.ones((len(C), 24, 24)), C, 3 * len(P0)))[0] > 1:
        raise ValueError("The voxel model falls apart into separate pieces, use a smaller --voxel")
    surf, _ = surface_nodes(C)
    above = P0[surf, 2] > h * 1.01
    if not above.any():
        raise ValueError("Voxels are too coarse for this model, use a smaller --voxel")
    log(f"{len(C)} elements, voxel volume {len(C) * h ** 3 / 1000:.2f} cm3, STL {abs(stl_volume(tri)) / 1000:.2f} cm3")
    group = (k * h // layer).astype(int)
    P, steps, predicted = P0.copy(), [], None
    for it in range(compensate + 1):
        log("nominal shape" if it == 0 else f"compensation {it}")
        b = Build(P, C, group, log=log, **material)
        spring = b.release()
        final = align(P0, P + (b.u + spring).reshape(-1, 3), surf)
        dev = np.linalg.norm(final - P0, axis=1)
        base = final[b.plate]
        A = np.c_[base[:, :2], np.ones(len(base))]
        flat = np.ptp(base[:, 2] - A @ np.linalg.lstsq(A, base[:, 2], rcond=None)[0])
        steps.append(dict(
            max_deviation=float(dev[surf][above].max()), mean_deviation=float(dev[surf][above].mean()),
            p95_deviation=float(np.percentile(dev[surf][above], 95)), bottom_flatness=float(flat),
            stress_on_plate=float(np.percentile(b.stress(), 99.5)),
            stress_after_release=float(np.percentile(b.stress(spring), 99.5))))
        if it == 0:
            predicted = move_surface(tri, P0, final - P0) + low
        if it < compensate:
            P = P - (final - P0)
            P[b.plate, 2] = 0.0
    fixed = None
    if compensate:
        fixed = move_surface(tri, P0, P - P0)
        fixed[tri[:, :, 2] < 1e-6, 2] = 0.0     # the bottom stays on the plate
        fixed += low
    return dict(elements=len(C), voxel=h, layer_group=layer, steps=steps), predicted, fixed


# ------------------------------------------------------------------ calibration

LENGTH, WIDTH, BEAM, TOOTH_H, TOOTH_W, PITCH, FOOT = 80.0, 10.0, 3.0, 5.0, 1.5, 6.0, 10.0


def calibration_part(h=0.5):
    """Cantilever on teeth. Cut the teeth after printing and the free end rises."""
    n = [int(round(v / h)) for v in (LENGTH, WIDTH, TOOTH_H + BEAM)]
    x, z = h * (np.arange(n[0]) + 0.5), h * (np.arange(n[2]) + 0.5)
    tooth = (x > FOOT) & ((x - FOOT) % PITCH < TOOTH_W)
    solid = (z > TOOTH_H)[None, :] | (x < FOOT)[:, None] | tooth[:, None]
    return np.repeat(solid[:, None, :], n[1], 1)


def calibration(h=0.5, **material):
    """Return (STL triangles, predicted rise of the free end in mm)."""
    P, C, k = voxel_mesh(calibration_part(h), h)
    b = Build(P, C, (k * h // 1.0).astype(int), **material)
    centre = P[C].mean(1)
    teeth = (centre[:, 2] < TOOTH_H) & (centre[:, 0] > FOOT)
    inner = np.einsum("eij,ej->ei", b.em["Ke"][teeth], b.ue[teeth]) - b.fe[teeth]
    rest = assemble(b.em["Ke"][~teeth], C[~teeth], b.nd)
    foot = b.plate[P[b.plate, 0] < FOOT + 1e-6]
    du = solve(rest, assemble_vector(inner, C[teeth], b.nd), element_free(foot))
    tip = np.nonzero((P[:, 0] > LENGTH - 1e-6) & (P[:, 2] > TOOTH_H + BEAM - 1e-6))[0]
    quads = surface_nodes(C)[1]
    return P[np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])], float(du[3 * tip + 2].mean())


# ------------------------------------------------------------------ command line

def main(argv=None):
    ap = argparse.ArgumentParser(prog="slm-distortion", description="Predict and compensate SLM / LPBF distortion.")
    ap.add_argument("input", nargs="?", help="input STL, standing on the plate with its lowest Z")
    ap.add_argument("-o", "--output", help="prefix of output files (default: input name)")
    ap.add_argument("--voxel", type=float, default=2.0, help="element size in mm (2.0)")
    ap.add_argument("--layer", type=float, default=3.0, help="height added per step in mm (3.0)")
    ap.add_argument("--compensate", type=int, default=0, metavar="N", help="compensation iterations (0)")
    ap.add_argument("--E", type=float, default=E_DEFAULT, help="Young's modulus in MPa (110000)")
    ap.add_argument("--nu", type=float, default=NU_DEFAULT, help="Poisson's ratio (0.34)")
    ap.add_argument("--eps-xy", type=float, default=EPS_XY_DEFAULT, help="inherent strain in the layer plane (-0.003)")
    ap.add_argument("--eps-z", type=float, default=EPS_Z_DEFAULT, help="inherent strain along the build (-0.005)")
    ap.add_argument("--calibration", action="store_true", help="write the calibration part and its predicted rise")
    ap.add_argument("--measured", type=float, help="with --calibration: measured rise in mm, gives corrected strains")
    a = ap.parse_args(argv)
    mat = dict(E=a.E, nu=a.nu, eps_xy=a.eps_xy, eps_z=a.eps_z)
    if a.calibration:
        tri, rise = calibration(**mat)
        out = (a.output or "calibration") + ".stl"
        write_stl(out, tri)
        print(f"saved: {out}\npredicted rise of the free end after cutting the teeth: {rise:.3f} mm")
        if a.measured is not None:
            s = a.measured / rise
            print(f"corrected strains: --eps-xy {a.eps_xy * s:.6f} --eps-z {a.eps_z * s:.6f}")
        return 0
    if not a.input:
        ap.error("give an STL file or use --calibration")
    if a.voxel <= 0 or a.layer < a.voxel or a.compensate < 0:
        ap.error("--voxel must be positive, --layer at least as large as --voxel, --compensate not negative")
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

    try:
        tri = read_stl(a.input)
        if open_edges(tri):
            raise ValueError("The mesh is not closed, repair it first")
        report, predicted, fixed = simulate(tri, a.voxel, a.layer, a.compensate, log, **mat)
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"ERROR: {e}")
    base = a.output or (a.input[:-4] if a.input.lower().endswith(".stl") else a.input)
    report["material"] = mat
    write_stl(base + "_predicted.stl", predicted)
    if fixed is not None:
        write_stl(base + "_compensated.stl", fixed)
    with open(base + "_distortion.json", "w") as fh:
        json.dump(report, fh, indent=1)
    for i, s in enumerate(report["steps"]):
        print(f"  {'nominal' if i == 0 else 'compensated ' + str(i):14s} deviation max {s['max_deviation']:.3f}, "
              f"mean {s['mean_deviation']:.3f} mm, bottom flatness {s['bottom_flatness']:.3f} mm, "
              f"stress {s['stress_on_plate']:.0f} MPa on plate, {s['stress_after_release']:.0f} MPa released")
    print(f"  saved: {base}_predicted.stl" + (f", {base}_compensated.stl" if fixed is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
