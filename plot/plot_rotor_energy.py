#!/usr/bin/env python3
"""Energy-conservation diagnostic for the MHD rotor divergence-cleaning test.

From each h5 dump it computes:
  E_B   = sum_a V_a B_a^2 / (2 mu0)                 magnetic energy
  E_psi = sum_a V_a psi_ch_a^2 / (2 mu0)            cleaning scalar energy
          (psi_ch = psi/c_h, so the c_h drops out of E_psi = sum V psi^2/(2 mu0 c_h^2))
  eps_divB = h |divB| / |B|                         divergence error (mean / max)
with particle volume V_a = m_a/rho_a (the constant particle mass m cancels below).

The constrained cleaning (Tricco & Price 2012) guarantees the *total physical*
energy E_tot + E_psi is non-increasing -- flat to machine precision when the
parabolic damping is off (sigma_c = 0), monotonically decreasing otherwise.
A broken div(B)/grad(psi) conjugate pair shows up here as a spurious INCREASE.

E_tot (= ecin+eint+egrav+eMag) is read per step from constants.txt; E_psi is
calibrated to the same absolute units via eMag (factor = particle mass m).

Usage:  python plot_rotor_energy.py out/<jobid>/dump.h5 [--constants <constants.txt>]
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py


def g(s, name):
    """Fetch a per-particle field; magneto fields carry a 'magneto::' prefix, hydro fields are bare."""
    for k in (name, "magneto::" + name):
        if k in s:
            return np.asarray(s[k], dtype=np.float64)
    raise KeyError(f"field '{name}' not found; available: {sorted(s.keys())}")


def step_keys(f):
    ks = [k for k in f.keys() if k.startswith("Step#")]
    return sorted(ks, key=lambda k: int(k.split("#")[1]))


def load_dumps(fname):
    t, EB, Epsi, mean_err, max_err = [], [], [], [], []
    with h5py.File(fname, "r") as f:
        for k in step_keys(f):
            s = f[k]
            mu0 = float(np.atleast_1d(s.attrs.get("mu_0", 1.0))[0])
            tt = float(np.atleast_1d(s.attrs.get("time", np.nan))[0])

            rho = g(s, "rho")
            vol = 1.0 / rho  # = m/rho up to the constant particle mass m (calibrated out below)
            B2 = g(s, "Bx") ** 2 + g(s, "By") ** 2 + g(s, "Bz") ** 2
            psi = g(s, "psi_ch")

            EB.append(0.5 * np.sum(vol * B2) / mu0)
            Epsi.append(0.5 * np.sum(vol * psi * psi) / mu0)

            Bmag = np.sqrt(B2)
            with np.errstate(divide="ignore", invalid="ignore"):
                err = np.where(Bmag > 0, g(s, "h") * np.abs(g(s, "divB")) / Bmag, 0.0)
            mean_err.append(float(np.mean(err)))
            max_err.append(float(np.max(err)))
            t.append(tt)

    o = np.argsort(t)
    return tuple(np.asarray(a)[o] for a in (t, EB, Epsi, mean_err, max_err))


def load_constants(path):
    """columns per scripts/plot_constants.py: 1=ttot, 3=etot, 9=eMag."""
    if not os.path.exists(path):
        return None
    d = np.loadtxt(path)
    if d.ndim == 1:
        d = d[np.newaxis, :]
    if d.shape[1] <= 9:  # not an MHD constants.txt (no eMag column)
        return None
    return d[:, 1], d[:, 3], d[:, 9]


def main():
    ap = argparse.ArgumentParser(description="MHD rotor cleaning energy-conservation diagnostic")
    ap.add_argument("dump", help="path to dump.h5")
    ap.add_argument("--constants", default=None, help="constants.txt (default: same dir as dump)")
    args = ap.parse_args()

    t, EB, Epsi, mean_err, max_err = load_dumps(args.dump)

    outdir = os.path.dirname(os.path.abspath(args.dump))
    const = load_constants(args.constants or os.path.join(outdir, "constants.txt"))

    E_total = etot_at = None
    if const is not None:
        tc, etotc, eMagc = const
        eMag_at = np.interp(t, tc, eMagc)
        etot_at = np.interp(t, tc, etotc)
        good = EB > 0
        # eMag = m * EB(dump-units); the factor is the (constant) particle mass.
        factor = np.median(eMag_at[good] / EB[good]) if good.any() else 1.0
        EB = EB * factor
        Epsi = Epsi * factor
        E_total = etot_at + Epsi

    npanels = 3 if E_total is not None else 2
    fig, axes = plt.subplots(npanels, 1, figsize=(9, 3.0 * npanels + 0.5), sharex=True)
    fig.suptitle(f"MHD rotor — divergence-cleaning energy ({os.path.basename(outdir)})")

    ax = axes[0]
    ax.plot(t, EB, color="tab:purple", label=r"$E_B$")
    ax.plot(t, Epsi, color="tab:blue", label=r"$E_\psi$")
    ax.plot(t, EB + Epsi, color="black", ls="--", label=r"$E_B+E_\psi$")
    ax.set_ylabel("energy")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    if E_total is not None:
        ax = axes[1]
        e0 = E_total[0]
        ax.plot(t, (E_total - e0) / abs(e0), color="tab:red",
                label=r"$(E_\mathrm{tot}+E_\psi)$  (conserved $\Rightarrow$ flat / non-increasing)")
        ax.plot(t, (etot_at - etot_at[0]) / abs(etot_at[0]), color="gray", ls=":",
                label=r"$E_\mathrm{tot}$ only (drains into $\psi$ + damping)")
        ax.axhline(0, color="black", lw=0.6, ls="--")
        ax.set_ylabel(r"$(E-E_0)/|E_0|$")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    ax = axes[-1]
    ax.set_yscale("log")
    ax.plot(t, mean_err, label=r"mean $h|\nabla\!\cdot\!B|/|B|$")
    ax.plot(t, max_err, ls="--", label="max")
    ax.set_ylabel("div(B) error")
    ax.set_xlabel("time")
    ax.legend(fontsize=8)
    ax.grid(which="both", alpha=0.3)

    out = os.path.join(outdir, "rotor_energy.pdf")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
