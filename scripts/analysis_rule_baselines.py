"""Stronger rule baselines for the individual task (journal version;
2026-11-27).

Table 1's rule row is the *matchup-free* rule: with defender d hidden, the four visible
defenders are assigned to attackers and d is predicted at the left-over attacker's rule point,
with one isotropic sigma fitted on validation (5.85 ft). Two stronger baselines, on the same test
defender-steps (all five defenders, every valid 5 Hz step of the 126 test games):

  matchup_based   the matchup model's own emission at the decoded state of the defender
                  (hmm_strat_help: strong / weak-side weights and sigma, or the help state's
                  centre between ball and rim with its sigma). It uses the defender's own track
                  through the decoded matchup, so it is not a forecast; reported with the fitted
                  sigmas and with one common scale refitted on the validation games.
  heteroscedastic the matchup-free rule with sigma by situation: bins of the left-over attacker's
                  distance to the ball (validation terciles) x strong / weak side x on-ball
                  (the attacker nearest the ball), fitted on validation (MLE); also a conformal
                  version: per-bin radius quantiles from validation at 50 / 80 / 90 / 95 %.

Per row: NLL (nats, positions in feet) and coverage of the Gaussian disc at 50 / 80 / 90 / 95 %,
and for the conformal version coverage and mean disc area. Game-bootstrap intervals (2,000) of
the NLLs and of learned - rule (learned individual ghost sums from the test-per-game file of
phase3_test_uncertainty.py, as in Table 1).

Output: reports/phase3/v1.6_all_rule_baselines_extended.json

Usage:
    uv run python scripts/analysis_rule_baselines.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from itertools import permutations  # noqa: E402

from ghost import data as D  # noqa: E402
from ghost.court import HOOP_LEFT  # noqa: E402
from ghost.ghost.dataset import load_arrays  # noqa: E402
from ghost.matchup.hmm import HMMParams, MatchupInputs  # noqa: E402
from phase3_train import _rule_positions  # noqa: E402

PERMS = np.array(list(permutations(range(5))))
LEVELS = (0.5, 0.8, 0.9, 0.95)
R2 = {L: 2 * math.log(1 / (1 - L)) for L in LEVELS}  # chi-square(2) quantiles
CHUNK = 256
RUN = "v1.6_all_gpu_d128_lr1e-3_final"


def hmm_params() -> HMMParams:
    m = json.loads(Path("reports/phase2/v1.6_all/matchup_fit.json").read_text())
    d = m["models"]["hmm_strat_help"]["params"]
    return HMMParams(gamma={g: np.asarray(v, float) for g, v in d["gamma"].items()},
                     sigma2={g: s**2 for g, s in d["sigma_ft"].items()}, rho=d["rho"],
                     help_lam=d["help_lam"], help_sigma2=d["help_sigma_ft"] ** 2,
                     stratify=d["stratify"], help_state=d["help_state"])  # fmt: skip


def states(base: Path, K: pl.DataFrame, T: int) -> np.ndarray:
    """(N, 5, T) decoded state per array row, defender in the arrays' order; -1 if missing."""
    out = np.full((K.height, 5, T), -1, dtype=np.int8)
    idx = {(g, p): i for i, (g, p) in enumerate(zip(K["game_id"], K["possession_id"], strict=True))}
    order = {i: {d: j for j, d in enumerate(ds)} for i, ds in enumerate(K["def_ids"].to_list())}
    for gid in K["game_id"].unique().to_list():
        M = pl.read_parquet(base / "matchups" / "hmm_strat_help" / f"{gid}.parquet",
                            columns=["possession_id", "def_id", "step", "state"])  # fmt: skip
        for (pid,), g in M.group_by(["possession_id"]):
            i = idx.get((gid, int(pid)))
            if i is None:
                continue
            dj = np.array([order[i].get(int(d), -1) for d in g["def_id"].to_list()])
            st = g["step"].to_numpy()
            ok = (dj >= 0) & (st < T)
            out[i, dj[ok], st[ok]] = g["state"].to_numpy()[ok]
    return out


def chunk_quantities(sub: dict, S: np.ndarray, prm: HMMParams, gamma) -> dict:
    """Per valid defender-step: matchup-based d2 / sigma2 and log-normaliser; left-over d2 and
    its bin features."""
    f = sub["feats"]
    off = np.stack([(f[:, 1:6, :, 0] + 0.5) * 47.0, (f[:, 1:6, :, 1] + 0.5) * 50.0], -1)  # n,5k,T,2
    ball = np.stack([(f[:, 0, :, 0] + 0.5) * 47.0, (f[:, 0, :, 1] + 0.5) * 50.0], -1)  # n,T,2
    z = sub["target"]  # n,5d,T,2
    v = sub["valid"]
    inp = MatchupInputs(off_xy=off.transpose(0, 2, 1, 3).astype(np.float64),
                        def_xy=z.transpose(0, 2, 1, 3).astype(np.float64),
                        ball=ball.astype(np.float64), valid=v.astype(bool))  # fmt: skip
    # matchup-based: d2 and sigma2 at the decoded state
    strong = inp.side_group()  # n,T,5k
    gk = np.where(strong[..., None], prm.gamma["strong"], prm.gamma["weak"])  # n,T,5k,3
    s2k = np.where(strong, prm.sigma2["strong"], prm.sigma2["weak"])  # n,T,5k
    mu = gk[..., 0:1] * inp.off_xy + gk[..., 1:2] * inp.ball[:, :, None] + gk[..., 2:3] * HOOP_LEFT
    mh = prm.help_lam * inp.ball + (1 - prm.help_lam) * HOOP_LEFT  # n,T,2
    st = S.transpose(0, 2, 1)  # n,T,5d
    man = (st >= 0) & (st < 5)
    kk = np.clip(st, 0, 4).astype(int)
    mu_d = np.take_along_axis(mu, kk[..., None], 2)  # n,T,5d,2
    mu_d = np.where(man[..., None], mu_d, mh[:, :, None])
    s2_d = np.where(man, np.take_along_axis(s2k, kk, 2), prm.help_sigma2)
    zz = inp.def_xy
    d2m = ((zz - mu_d) ** 2).sum(-1)  # n,T,5d
    okm = v[:, :, None] & (st >= 0)
    # left-over attacker rule
    mur = _rule_positions(sub, gamma).transpose(0, 2, 1, 3)  # n,T,5k,2
    d2a = ((zz[:, :, :, None] - mur[:, :, None]) ** 2).sum(-1)  # n,T,5d,5k
    dist = np.sqrt(d2a)
    per = dist[:, :, np.arange(5)[None, :], PERMS]  # n,T,120,5
    tot = per.sum(-1)
    near_ball = np.linalg.norm(inp.off_xy - inp.ball[:, :, None], axis=-1)  # n,T,5k
    onball_k = near_ball.argmin(-1)  # n,T
    out = {"m_d2": [], "m_s2": [], "l_d2": [], "l_dball": [], "l_strong": [], "l_onball": []}
    for d in range(5):
        best = (tot - per[..., d]).argmin(-1)
        k = PERMS[best, d]  # n,T
        e = np.take_along_axis(d2a[:, :, d, :], k[..., None], -1)[..., 0]
        out["l_d2"].append(e[v])
        out["l_dball"].append(np.take_along_axis(near_ball, k[..., None], -1)[..., 0][v])
        out["l_strong"].append(np.take_along_axis(strong, k[..., None], -1)[..., 0][v])
        out["l_onball"].append((k == onball_k)[v])
        out["m_d2"].append(np.where(okm[:, :, d], d2m[:, :, d], np.nan)[v])
        out["m_s2"].append(s2_d[:, :, d][v])
    n_steps = v.sum(-1) * 5  # per possession
    rows = {k: np.concatenate(x) for k, x in out.items()}
    # possession index of each valid step (for per-game sums)
    pos = np.concatenate([np.repeat(np.arange(len(v)), v.sum(-1)) for _ in range(5)])
    rows["pos"] = pos
    rows["n_steps"] = n_steps
    return rows


def collect(base: Path, split: str, prm: HMMParams, gamma) -> tuple[dict, pl.DataFrame]:
    A, K = load_arrays(base / "ghost_arrays", split, mmap=True)
    T = A["valid"].shape[1]
    S = states(base, K, T)
    parts = []
    for a in range(0, K.height, CHUNK):
        sl = slice(a, a + CHUNK)
        sub = {k: np.asarray(A[k][sl]) for k in ("feats", "target", "valid")}
        r = chunk_quantities(sub, S[sl], prm, gamma)
        r["pos"] = r["pos"] + a
        r.pop("n_steps")
        parts.append(r)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    gid = K["game_id"].to_numpy()
    out["game"] = gid[out["pos"]]
    return out, K


def bins_of(q: dict, edges: np.ndarray) -> np.ndarray:
    t = np.clip(np.searchsorted(edges, q["l_dball"], side="right"), 0, 2)
    return t * 4 + q["l_strong"].astype(int) * 2 + q["l_onball"].astype(int)


def per_game(game: np.ndarray, nll: np.ndarray) -> pl.DataFrame:
    return (pl.DataFrame({"game_id": game, "nll": nll}).group_by("game_id")
            .agg(pl.col("nll").sum(), pl.len().alias("n")).sort("game_id"))  # fmt: skip


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    ev = json.loads(Path(f"reports/phase3/{RUN}_eval.json").read_text())
    gamma = ev["baseline_attacker_mixture"]["gamma"]
    sig_left = ev["baseline_individual_leftover"]["sigma_ft"]
    prm = hmm_params()
    val, _ = collect(base, "val", prm, gamma)
    test, _ = collect(base, "test", prm, gamma)
    rep: dict = {"levels": list(LEVELS), "n_test_defender_steps": int(test["l_d2"].size)}
    log2pi = math.log(2 * math.pi)

    def gauss(d2, s2):
        return 0.5 * d2 / s2 + np.log(s2) + log2pi

    rows = {}
    # matchup-free rule, global sigma (Table 1's row; reproduces 6.348)
    rows["matchup_free"] = (gauss(test["l_d2"], sig_left**2), test["l_d2"] / sig_left**2)
    # matchup-based, fitted sigmas and a validation-refitted common scale
    ok_v, ok_t = np.isfinite(val["m_d2"]), np.isfinite(test["m_d2"])
    c = float(np.mean(val["m_d2"][ok_v] / val["m_s2"][ok_v]) / 2)
    rep["matchup_based_val_scale"] = c
    rep["matchup_based_share_steps_without_state"] = float(1 - ok_t.mean())
    md2, ms2 = test["m_d2"][ok_t], test["m_s2"][ok_t]
    rows["matchup_based"] = (gauss(md2, ms2), md2 / ms2)
    rows["matchup_based_val_scale"] = (gauss(md2, c * ms2), md2 / (c * ms2))
    # heteroscedastic matchup-free rule: per-bin sigma from validation
    edges = np.quantile(val["l_dball"], [1 / 3, 2 / 3])
    bv, bt = bins_of(val, edges), bins_of(test, edges)
    s2b = np.array([val["l_d2"][bv == b].mean() / 2 if (bv == b).any() else np.nan
                    for b in range(12)])  # fmt: skip
    rows["heteroscedastic"] = (gauss(test["l_d2"], s2b[bt]), test["l_d2"] / s2b[bt])
    rep["heteroscedastic_bins"] = {
        "dist_to_ball_edges_ft": edges.tolist(),
        "sigma_ft": {str(b): (float(np.sqrt(s)) if np.isfinite(s) else None) for b, s in enumerate(s2b)},
        "n_val": {str(b): int((bv == b).sum()) for b in range(12)},
    }  # fmt: skip
    games = {"matchup_free": test["game"], "matchup_based": test["game"][ok_t],
             "matchup_based_val_scale": test["game"][ok_t], "heteroscedastic": test["game"]}  # fmt: skip
    # learned individual ghost per game (Table 1)
    L = pl.read_parquet(f"reports/phase3/{RUN}_test_per_game.parquet").select(
        ["game_id", "ind_nll", "ind_n"]).sort("game_id")  # fmt: skip
    gids = L["game_id"].to_list()
    rng = np.random.default_rng(9)
    W = np.stack([np.bincount(rng.integers(0, len(gids), len(gids)), minlength=len(gids))
                  for _ in range(2000)])  # fmt: skip
    ln, lnn = L["ind_nll"].to_numpy(), L["ind_n"].to_numpy()
    learned = (W @ ln) / (W @ lnn)
    rep["learned_individual_nll"] = float(ln.sum() / lnn.sum())
    rep["rows"] = {}
    for name, (nll, u) in rows.items():
        G = (
            per_game(games[name], nll)
            .join(L.select("game_id"), on="game_id", how="right")
            .fill_null(0)
        )
        a, b = G["nll"].to_numpy(), G["n"].to_numpy()
        bs = (W @ a) / (W @ b)
        rep["rows"][name] = {
            "nll": float(nll.mean()),
            "nll_ci95": [float(np.quantile(bs, q)) for q in (0.025, 0.975)],
            "learned_minus_rule": float(rep["learned_individual_nll"] - nll.mean()),
            "learned_minus_rule_ci95": [float(np.quantile(learned - bs, q)) for q in (0.025, 0.975)],
            "coverage": {str(L_): float((u <= R2[L_]).mean()) for L_ in LEVELS},
            "n": int(nll.size),
        }  # fmt: skip
    # conformal per-bin radii (validation quantiles), coverage and mean area on test
    conf = {}
    for L_ in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):  # the sharpness-curve levels
        rb = np.array([np.quantile(np.sqrt(val["l_d2"][bv == b]), L_) if (bv == b).any() else np.nan
                       for b in range(12)])  # fmt: skip
        r = rb[bt]
        conf[str(L_)] = {"coverage": float((np.sqrt(test["l_d2"]) <= r).mean()),
                         "mean_area_sqft": float(np.mean(math.pi * r**2)),
                         "median_area_sqft": float(np.median(math.pi * r**2)),
                         "radius_by_bin_ft": [float(x) if np.isfinite(x) else None for x in rb]}  # fmt: skip
    rep["heteroscedastic_conformal"] = conf
    out = Path("reports/phase3/v1.6_all_rule_baselines_extended.json")
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
