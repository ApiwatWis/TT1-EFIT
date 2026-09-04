import numpy as np
from scipy.optimize import brentq


def trace_surface(psi_spline, psi0, R0, Z0, grid, n_theta=128, n_scan=200):
    """
    Trace the psi=psi0 contour by ray-casting from (R0,Z0).
    grid: object with R, Z 1D coordinate arrays (grid.R.min()/.max(), grid.Z.min()/.max())
    Returns (n_theta, 2) array; nan rows where no crossing found.
    """
    Rmin, Rmax = grid.R.min(), grid.R.max()
    Zmin, Zmax = grid.Z.min(), grid.Z.max()

    thetas = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    pts = np.full((n_theta, 2), np.nan)

    for i, th in enumerate(thetas):
        cos_th, sin_th = np.cos(th), np.sin(th)

        s_bounds = []
        if cos_th > 0: s_bounds.append((Rmax - R0) / cos_th)
        elif cos_th < 0: s_bounds.append((Rmin - R0) / cos_th)
        if sin_th > 0: s_bounds.append((Zmax - Z0) / sin_th)
        elif sin_th < 0: s_bounds.append((Zmin - Z0) / sin_th)
        s_max_ray = min(s_bounds) * 0.999

        s_samples = np.linspace(1e-6, s_max_ray, n_scan)
        g_vals = psi_spline.ev(R0 + s_samples*cos_th, Z0 + s_samples*sin_th) - psi0

        crossings = np.where(np.diff(np.sign(g_vals)) != 0)[0]
        if len(crossings) == 0:
            continue

        idx = crossings[0]
        s_lo, s_hi = s_samples[idx], s_samples[idx + 1]
        g = lambda s: psi_spline.ev(R0 + s*cos_th, Z0 + s*sin_th) - psi0
        try:
            s = brentq(g, s_lo, s_hi, xtol=1e-12, rtol=1e-12)
            pts[i] = (R0 + s*cos_th, Z0 + s*sin_th)
        except ValueError:
            continue

    return pts


def arc_length_segments(pts):
    """
    Eq. 5.37/5.38: arc length of segment i -> i+1 using a local cubic Hermite
    fit, with endpoint tangents estimated from neighbors i-1 and i+2.
    pts: (n,2) closed contour, periodic (pts[-1] connects back to pts[0]).
    Returns dl, length n, dl[i] = arc length of segment (pts[i], pts[i+1]).
    """
    n = len(pts)
    dl = np.zeros(n)

    for i in range(n):
        p_im1 = pts[(i - 1) % n]
        p_i   = pts[i]
        p_ip1 = pts[(i + 1) % n]
        p_ip2 = pts[(i + 2) % n]

        dvec = p_ip1 - p_i
        ds = np.hypot(dvec[0], dvec[1])
        if ds == 0:
            dl[i] = 0.0
            continue
        ux, uz = dvec[0] / ds, dvec[1] / ds   # local x' axis along the chord

        def to_local(p):
            rel = p - p_i
            xp = rel[0] * ux + rel[1] * uz
            zp = -rel[0] * uz + rel[1] * ux
            return xp, zp

        x_im1, z_im1 = to_local(p_im1)
        x_ip2, z_ip2 = to_local(p_ip2)
        # p_i -> local (0,0); p_ip1 -> local (ds,0)

        m1 = (0.0 - z_im1) / (ds - x_im1)   # tangent at i, via i-1 & i+1
        m2 = z_ip2 / x_ip2                   # tangent at i+1, via i & i+2

        dl[i] = ds * (1 + (2*m1**2 + 2*m2**2 - m1*m2) / 30)

    return dl

def q_axis(psi_spline, R0, Z0, F0):
    psi_RR = psi_spline.ev(R0, Z0, dx=2, dy=0)
    psi_ZZ = psi_spline.ev(R0, Z0, dx=0, dy=2)
    psi_RZ = psi_spline.ev(R0, Z0, dx=1, dy=1)

    discriminant = psi_RR * psi_ZZ - psi_RZ**2
    if discriminant <= 0:
        return np.nan  # not a true extremum (numerical noise or saddle)

    return F0 / (R0 * np.sqrt(discriminant))


def compute_q_profile(psi_spline, psi_arr, fpol_arr, R0, Z0, grid, n_theta=128):
    """
    Eq. 5.35: q(psi) = F(psi) * V'(psi) * <R^-2> / (4*pi^2)
    V'(psi) via Eq. 5.39: V'(psi) = 2*pi * oint R dl/|grad psi|
    """
    q_arr = np.full(len(psi_arr), np.nan)

    for i, (psi0, F0) in enumerate(zip(psi_arr, fpol_arr)):
        if i == 0:
            q_arr[i] = q_axis(psi_spline, R0, Z0, F0)
            continue

        pts = trace_surface(psi_spline, psi0, R0, Z0, grid, n_theta)
        valid = ~np.isnan(pts[:, 0])
        if valid.sum() < 0.9 * n_theta:
            continue
        pts = pts[valid]

        dl = arc_length_segments(pts)

        R, Z = pts[:, 0], pts[:, 1]
        R_next, Z_next = np.roll(R, -1), np.roll(Z, -1)
        R_mid = 0.5 * (R + R_next)
        Z_mid = 0.5 * (Z + Z_next)
        dpsidR = psi_spline.ev(R_mid, Z_mid, dx=1, dy=0)
        dpsidZ = psi_spline.ev(R_mid, Z_mid, dx=0, dy=1)
        grad_psi = np.hypot(dpsidR, dpsidZ)

        w = dl / grad_psi
        Vprime = 2 * np.pi * np.sum(R_mid * w)          # Eq. 5.39
        R2inv_avg = np.sum(w / R_mid**2) / np.sum(w)    # <R^-2>

        q_arr[i] = F0 * Vprime * R2inv_avg / (4 * np.pi**2)  # Eq. 5.35

    return q_arr