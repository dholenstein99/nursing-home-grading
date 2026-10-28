"""WS3 package 4 (exploratory): how much of the grading variance sits at the state and at the home level?

Extends the WS2 multilevel model (ws2_differences/02_model.py, imported read-only) by a random
intercept for the home (ccn), nested in the state:
    harm ~ F-tag + inspection type + log(report length) + year + (1 | state) + (1 | state:home)
Logistic regression fitted by maximum likelihood, integrating over both random effects
(option A, agreed in the chat with the team, Oct 2026):
  * state effect: the same fine grid as WS2 (561 points on a standard normal), so the model
    without a home effect is exactly the WS2 model;
  * home effect, given the state effect: Gauss-Hermite quadrature with 20 nodes (homes have at
    most a few reports, so their effect is smooth and wide);
  * analytic gradient, L-BFGS-B; standard errors from a numerical Hessian of the gradient.
    Very rare F-tags that are perfectly predicted (|estimate| > 10) are left out of the Hessian
    inversion, as in WS2.
  * No inspection level: in G1 only 9 inspections have 2+ reports (step 1).

Reported (latent scale, residual variance pi^2/3):
    variance shares state / home / residual, the SDs with 95% intervals (from the SE of log SD),
    and a likelihood ratio test of the home level (half chi-square(1), boundary test).
    If the home SD runs to zero (lower bound 0.001), that is printed and written as home_sd_at_zero.
Both models are fitted: state only (WS2's own fit, gives the WS2 state SD) and state + home
(started from the state-only estimates). Tested: with the home SD near zero the likelihood equals
WS2's, and the analytic gradient matches numerical differences.

Run from the repository root (full data only):
    python ws3_drivers/07_variance_levels.py --data full                    # G1 (main)
    python ws3_drivers/07_variance_levels.py --data full --check rule_only  # or no_unclear
    python ws3_drivers/07_variance_levels.py --data full --group G2

Output (Teams 06 Workstreams/WS3_Drivers/WS3 results):
    variance_levels_full[_G2][_rule_only|_no_unclear].csv  one row per model
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.polynomial.hermite_e import hermegauss
from scipy import optimize, stats
from scipy.special import expit, logsumexp

from ws3_common import results_dir

_spec = importlib.util.spec_from_file_location(
    "ws2_model", Path(__file__).resolve().parents[1] / "ws2_differences" / "02_model.py")
ws2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ws2)

Z_STATE = ws2.NODES                                     # 561-point grid, as in WS2
LOGW_STATE = np.log(ws2.WEIGHTS)
Z_HOME, _w = hermegauss(20)                             # standard normal Gauss-Hermite
LOGW_HOME = np.log(_w / np.sqrt(2 * np.pi))
CHUNK = 40                                              # state nodes per block (memory)
LOG_SD_MIN, LOG_SD_MAX = np.log(1e-3), np.log(10.0)
RESID_VAR = np.pi ** 2 / 3


class NestedLogit:
    """Log-likelihood and gradient of the logit with state and home (nested) random intercepts."""

    def __init__(self, X, y, home_codes, state_codes_of_home):
        self.X, self.y = X, y
        # rows are sorted by state and home: homes and states are contiguous blocks
        self.home_of_row = home_codes
        self.home_start = np.flatnonzero(np.r_[True, np.diff(home_codes) != 0])
        self.state_of_home = state_codes_of_home
        self.state_start = np.flatnonzero(np.r_[True, np.diff(state_codes_of_home) != 0])
        self.state_of_row = state_codes_of_home[home_codes]

    def _block(self, eta, s_state, s_home, k):
        z = (eta[:, None, None] + s_state * Z_STATE[None, k, None] + s_home * Z_HOME[None, None, :])
        ll = self.y[:, None, None] * z - np.logaddexp(0, z)                     # (n, C, M)
        home_ll = np.add.reduceat(ll, self.home_start, axis=0)                   # (homes, C, M)
        home_marg = logsumexp(home_ll + LOGW_HOME, axis=2)                       # (homes, C)
        return z, home_ll, home_marg

    def value_and_grad(self, theta):
        beta, ls, lh = theta[:-2], theta[-2], theta[-1]
        s_state, s_home = np.exp(ls), np.exp(lh)
        eta = self.X @ beta
        blocks = [np.arange(i, min(i + CHUNK, len(Z_STATE))) for i in range(0, len(Z_STATE), CHUNK)]
        state_ll = np.empty((len(self.state_start), len(Z_STATE)))
        for k in blocks:
            _, _, home_marg = self._block(eta, s_state, s_home, k)
            state_ll[:, k] = np.add.reduceat(home_marg, self.state_start, axis=0)
        state_marg = logsumexp(state_ll + LOGW_STATE, axis=1)
        post_state = np.exp(state_ll + LOGW_STATE - state_marg[:, None])        # (states, K)

        post_state_row = post_state[self.state_of_row]                          # (n, K)
        e_resid = np.zeros(len(self.y))
        g_ls = g_lh = 0.0
        for k in blocks:
            z, home_ll, home_marg = self._block(eta, s_state, s_home, k)
            post_home = np.exp(home_ll + LOGW_HOME - home_marg[:, :, None])      # given the state node
            joint = post_state_row[:, k, None] * post_home[self.home_of_row]
            r = joint * (self.y[:, None, None] - expit(z))
            e_resid += r.sum(axis=(1, 2))
            g_ls += (r.sum(axis=2) * (s_state * Z_STATE[k])[None, :]).sum()
            g_lh += (r.sum(axis=1) * (s_home * Z_HOME)[None, :]).sum()
        grad = np.r_[self.X.T @ e_resid, g_ls, g_lh]
        return -state_marg.sum(), -grad                                          # to minimise


def fit(model, X, y, with_home, start=None):
    p = X.shape[1]
    if start is None:
        glm = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        start = np.r_[glm.params, np.log(0.8), np.log(0.5) if with_home else LOG_SD_MIN]
    bounds = [(None, None)] * p + [(LOG_SD_MIN, LOG_SD_MAX)]
    bounds += [(LOG_SD_MIN, LOG_SD_MAX)] if with_home else [(LOG_SD_MIN, LOG_SD_MIN)]   # fixed at ~0
    res = optimize.minimize(model.value_and_grad, start, jac=True, method="L-BFGS-B", bounds=bounds,
                            options={"maxiter": 2000, "maxfun": 4000, "ftol": 1e-12, "gtol": 1e-5})
    theta = res.x
    # standard errors: numerical Hessian of the analytic gradient (central differences)
    free = np.abs(theta[:p]) < 10                       # rare F-tags that run off: left out (as WS2)
    free = np.r_[free, True, with_home and theta[-1] > LOG_SD_MIN + 1e-3]
    idx = np.flatnonzero(free)
    H = np.zeros((len(idx), len(idx)))
    h = 1e-4
    for j, i in enumerate(idx):
        e = np.zeros_like(theta)
        e[i] = h
        H[:, j] = (model.value_and_grad(theta + e)[1][idx] - model.value_and_grad(theta - e)[1][idx]) / (2 * h)
    H = (H + H.T) / 2
    se = np.full(len(theta), np.nan)
    se[idx] = np.sqrt(np.diag(np.linalg.inv(H)))
    grad_ok = np.abs(res.jac[free]).max() < 0.05
    return theta, se, -res.fun, bool(res.success or grad_ok)


def summarise(name, theta, se, loglik, ok, n, n_homes, n_states, with_home):
    sd_s, sd_h = np.exp(theta[-2]), (np.exp(theta[-1]) if with_home else 0.0)
    at_zero = with_home and theta[-1] <= LOG_SD_MIN + 1e-3
    if at_zero:
        sd_h = 0.0
    total = sd_s ** 2 + sd_h ** 2 + RESID_VAR
    ci = lambda i: (np.exp(theta[i] - 1.96 * se[i]), np.exp(theta[i] + 1.96 * se[i]))
    s_lo, s_hi = ci(-2)
    h_lo, h_hi = ci(-1) if with_home and not at_zero else (np.nan, np.nan)
    return {"model": name, "n_reports": n, "n_homes": n_homes, "n_states": n_states,
            "state_sd": sd_s, "state_sd_ci_low": s_lo, "state_sd_ci_high": s_hi,
            "home_sd": sd_h, "home_sd_ci_low": h_lo, "home_sd_ci_high": h_hi,
            "home_sd_at_zero": bool(at_zero),
            "share_state": sd_s ** 2 / total, "share_home": sd_h ** 2 / total,
            "share_residual": RESID_VAR / total, "loglik": loglik, "converged": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full"], default="full", help="full data only")
    ap.add_argument("--group", choices=["G1", "G2"], default="G1")
    ap.add_argument("--check", choices=["none", "no_unclear", "rule_only"], default="none")
    args = ap.parse_args()
    tag = "full" + ("" if args.group == "G1" else f"_{args.group}") + \
          ("" if args.check == "none" else f"_{args.check}")

    df = ws2.load_data("full", args.group, drop_unclear=args.check == "no_unclear",
                       rule_selected=args.check == "rule_only")
    df = df.sort_values(["state", "ccn"], kind="stable").reset_index(drop=True)
    X, names = ws2.design(df)
    y = df["harm"].to_numpy(float)
    home_codes = pd.factorize(df["ccn"])[0]             # in order of appearance: contiguous
    state_of_home = pd.factorize(df.drop_duplicates("ccn")["state"])[0]
    model = NestedLogit(X, y, home_codes, state_of_home)
    n, n_homes, n_states = len(df), df.ccn.nunique(), df.state.nunique()
    per_home = df.groupby("ccn").size()
    print(f"Data: {tag}. Reports {n:,}, homes {n_homes:,} ({int((per_home >= 2).sum())} with 2+ reports), "
          f"states {n_states}, harm share {y.mean():.1%}")

    rows = []
    t0 = time.time()
    states, idx = ws2._state_index(df)                  # state only = the WS2 model, WS2's own fit
    p1, s1, ll1, _, ok1 = ws2.fit(X, y, idx, len(states))
    th1, se1 = np.r_[p1, LOG_SD_MIN], np.r_[s1, np.nan]
    rows.append(summarise("state", th1, se1, ll1, ok1, n, n_homes, n_states, False))
    print(f"State only: state SD {rows[-1]['state_sd']:.3f} ({rows[-1]['state_sd_ci_low']:.3f} to "
          f"{rows[-1]['state_sd_ci_high']:.3f}), converged = {ok1}  [{time.time() - t0:.0f} s]")

    t0 = time.time()
    start = np.r_[th1[:-1], np.log(0.5)]
    th2, se2, ll2, ok2 = fit(model, X, y, with_home=True, start=start)
    r = summarise("state_home", th2, se2, ll2, ok2, n, n_homes, n_states, True)
    lr = max(0.0, 2 * (ll2 - ll1))
    r.update(lr_home=lr, lr_home_p_value=0.5 * stats.chi2.sf(lr, 1))
    rows.append(r)
    print(f"State + home: state SD {r['state_sd']:.3f} ({r['state_sd_ci_low']:.3f} to {r['state_sd_ci_high']:.3f}), "
          f"home SD {r['home_sd']:.3f} ({r['home_sd_ci_low']:.3f} to {r['home_sd_ci_high']:.3f}), "
          f"converged = {ok2}  [{time.time() - t0:.0f} s]")
    if r["home_sd_at_zero"]:
        print("NOTE: the home SD ran to zero (lower bound): no home-level variance can be found in these data.")
    print(f"LR test of the home level: chi2 = {lr:.2f}, p = {r['lr_home_p_value']:.3g} (half chi-square(1))")

    out = pd.DataFrame(rows)
    out.insert(0, "data", tag)
    print("\nVariance shares (latent scale, residual pi^2/3):")
    print(out[["model", "share_state", "share_home", "share_residual"]].round(3).to_string(index=False))
    path = results_dir() / f"variance_levels_{tag}.csv"
    out.to_csv(path, index=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
