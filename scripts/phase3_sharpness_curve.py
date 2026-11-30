"""Sharpness at equal coverage over all levels (journal version; 2026-11-27).

Same subset, seed, model and grid as the sharpness part of phase3_lookahead_sharpness.py (2,000
test possessions, individual schedule, every 5th valid step), at levels 0.5 ... 0.95:
  learned   mean area of the highest-density region of the individual ghost and its actual
            coverage of the real defender
  rule      the individual rule baseline (isotropic Gaussian around the left-over attacker's rule
            position): nominal area and actual coverage, and the area it needs to reach the
            learned ghost's actual coverage (radius = that quantile of the real distances)
At 0.8 it reproduces phase3_lookahead_sharpness.json (73 / 346 / 196 sq ft).

Outputs: reports/phase3/<version>_all_<run>_sharpness_curve.json and
paper/figures/sharpness_coverage_area.png

Usage:
    uv run python scripts/phase3_sharpness_curve.py [--model-run gpu_d128_lr1e-3_final] [--plot-only]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from ghost import data as D  # noqa: E402
from ghost.ghost.dataset import apply_mask, load_arrays  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ls", HERE / "phase3_lookahead_sharpness.py")
ls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ls)
tu = ls.tu
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


@torch.no_grad()
def curve(
    model, A: dict, games: np.ndarray, gamma, sigma_left: float, n_poss: int, seed: int = 0
) -> tuple[dict, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(A["valid"]), size=n_poss, replace=False))
    gx = torch.tensor(ls.GX, dtype=torch.float32)
    gy = torch.tensor(ls.GY, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    C2 = ls.CELL**2
    lv = torch.tensor(LEVELS)
    areas, inside, e2s, recs = [], [], [], []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for a in range(0, n_poss, 16):
        sl = idx[a : a + 16]
        sub = {k: A[k][sl] for k in ("feats", "ctx", "target", "valid")}
        f = torch.from_numpy(np.ascontiguousarray(sub["feats"]))
        fm, masked = apply_mask(f, "individual", g)
        o = model(fm, torch.from_numpy(np.ascontiguousarray(sub["ctx"])), None)
        mu_rule = tu._rule_positions(sub, gamma)
        for b in range(len(sl)):
            d = int(torch.nonzero(masked[b])[0, 0])
            steps = np.flatnonzero(sub["valid"][b])[::5]
            if steps.size == 0:
                continue
            w = torch.softmax(o["logits"][b, d, steps], -1)
            mu, sg = o["mu"][b, d, steps], o["sigma"][b, d, steps]
            d2 = ((grid[None, :, None] - mu[:, None]) ** 2).sum(-1)
            dens = (w[:, None] * torch.exp(-0.5 * d2 / sg[:, None] ** 2)
                    / (2 * math.pi * sg[:, None] ** 2)).sum(-1)  # fmt: skip
            mass = dens * C2
            srt, _ = torch.sort(mass, -1, descending=True)
            cum = torch.cumsum(srt, -1) / mass.sum(-1, keepdim=True)
            k = (cum[:, :, None] < lv[None, None]).sum(1)  # (S, L) cells needed per level
            thr = torch.gather(srt, 1, k) / C2  # (S, L)
            areas.append((k + 1).float().numpy() * C2)
            z = torch.from_numpy(sub["target"][b, d, steps])
            dz = ((z[:, None] - mu) ** 2).sum(-1)
            pz = (w * torch.exp(-0.5 * dz / sg**2) / (2 * math.pi * sg**2)).sum(-1)
            inside.append((pz[:, None] >= thr).numpy())
            zr = sub["target"][b][:, steps]
            mr = mu_rule[b][:, steps]
            dist = np.sqrt(((zr[:, None] - mr[None]) ** 2).sum(-1))
            per = dist[np.arange(5)[None, :], tu.PERMS]
            best = (per.sum(1) - per[:, d]).argmin(0)
            kk = tu.PERMS[best, d]
            e2s.append(dist[d, kk, np.arange(steps.size)] ** 2)
            # situation of the left-over attacker (heteroscedastic rule bins)
            fb = sub["feats"][b]
            off = np.stack([(fb[1:6, steps, 0] + 0.5) * 47.0, (fb[1:6, steps, 1] + 0.5) * 50.0], -1)
            ball = np.stack([(fb[0, steps, 0] + 0.5) * 47.0, (fb[0, steps, 1] + 0.5) * 50.0], -1)
            dball = np.linalg.norm(off - ball[None], axis=-1)  # (5k, S)
            ii = np.arange(steps.size)
            recs.append(pl.DataFrame({
                "game_id": np.repeat(games[sl[b]], steps.size),
                "l_dball": dball[kk, ii],
                "l_strong": np.sign(off[kk, ii, 1] - 25) == np.sign(ball[:, 1] - 25),
                "l_onball": kk == dball.argmin(0),
            }))  # fmt: skip
    areas, inside, e2 = np.concatenate(areas), np.concatenate(inside), np.concatenate(e2s)
    R = pl.concat(recs).with_columns(
        pl.Series("e2", e2),
        *[pl.Series(f"area_{L:.2f}", areas[:, j]) for j, L in enumerate(LEVELS)],
        *[pl.Series(f"in_{L:.2f}", inside[:, j]) for j, L in enumerate(LEVELS)],
    )
    out = {"n_possessions": n_poss, "n_defender_steps": int(e2.size), "levels": {}}
    for j, L in enumerate(LEVELS):
        r2 = 2 * math.log(1 / (1 - L))
        cov_l = float(inside[:, j].mean())
        out["levels"][f"{L:.2f}"] = {
            "learned_area_mean_sqft": float(areas[:, j].mean()),
            "learned_area_median_sqft": float(np.median(areas[:, j])),
            "learned_coverage": cov_l,
            "rule_nominal_area_sqft": float(math.pi * sigma_left**2 * r2),
            "rule_nominal_coverage": float((e2 <= r2 * sigma_left**2).mean()),
            "rule_area_at_learned_coverage_sqft": float(math.pi * np.quantile(e2, cov_l)),
            "rule_area_at_nominal_level_actual_sqft": float(math.pi * np.quantile(e2, L)),
        }
    out["rule_sigma_ft"] = sigma_left
    return out, R


def extended(R: pl.DataFrame, sigma_left: float, B: int = 2000) -> dict:
    """Median and geometric-mean areas, the heteroscedastic conformal rule (per-bin radii from
    validation, analysis_rule_baselines.py) on the same steps, and game-bootstrap intervals of
    the area ratios (rule / learned at the learned ghost's actual coverage; heteroscedastic /
    learned at the same nominal level)."""
    rb = json.loads(Path("reports/phase3/v1.6_all_rule_baselines_extended.json").read_text())
    edges = np.array(rb["heteroscedastic_bins"]["dist_to_ball_edges_ft"])
    t = np.clip(np.searchsorted(edges, R["l_dball"].to_numpy(), side="right"), 0, 2)
    bins = t * 4 + R["l_strong"].to_numpy().astype(int) * 2 + R["l_onball"].to_numpy().astype(int)
    e = np.sqrt(R["e2"].to_numpy())
    gid = R["game_id"].to_numpy()
    ug, gi = np.unique(gid, return_inverse=True)
    o = np.argsort(e)  # for the weighted quantiles
    rng = np.random.default_rng(11)
    W = np.stack([np.bincount(rng.integers(0, ug.size, ug.size), minlength=ug.size)[gi]
                  for _ in range(B)])  # (B, n) step weights  # fmt: skip
    out = {"n_games": int(ug.size), "bootstrap": {"draws": B, "unit": "test game"}, "levels": {}}
    for L in LEVELS:
        k = f"{L:.2f}"
        a = R[f"area_{k}"].to_numpy()
        ins = R[f"in_{k}"].to_numpy()
        rad = np.array([x if x is not None else np.nan
                        for x in rb["heteroscedastic_conformal"][str(L)]["radius_by_bin_ft"]])[bins]  # fmt: skip
        ha = math.pi * rad**2
        cov = ins.mean()

        def ratio_rule(w, ins=ins, a=a):
            c = (w * ins).sum() / w.sum()
            # weighted quantile of the rule's squared residual at the learned coverage
            cw = np.cumsum(w[o]) / w.sum()
            q = e[o][min(np.searchsorted(cw, c), e.size - 1)]
            return math.pi * q**2 / ((w * a).sum() / w.sum())

        rr = np.array([ratio_rule(w) for w in W])
        hr = (W @ ha) / (W @ a)
        out["levels"][k] = {
            "learned_area_mean_sqft": float(a.mean()),
            "learned_area_median_sqft": float(np.median(a)),
            "learned_area_geomean_sqft": float(np.exp(np.log(a).mean())),
            "learned_coverage": float(cov),
            "rule_area_at_learned_coverage_sqft": float(math.pi * np.quantile(e, cov) ** 2),
            "ratio_rule_to_learned": float(math.pi * np.quantile(e, cov) ** 2 / a.mean()),
            "ratio_rule_to_learned_ci95": [float(np.quantile(rr, q)) for q in (0.025, 0.975)],
            "hetero_coverage": float((e <= rad).mean()),
            "hetero_area_mean_sqft": float(ha.mean()),
            "hetero_area_median_sqft": float(np.median(ha)),
            "hetero_area_geomean_sqft": float(np.exp(np.log(ha).mean())),
            "ratio_hetero_to_learned": float(ha.mean() / a.mean()),
            "ratio_hetero_to_learned_ci95": [float(np.quantile(hr, q)) for q in (0.025, 0.975)],
        }  # fmt: skip
    return out


def plot(res: dict, path: Path) -> None:
    """Actual coverage against mean area: the learned regions at each nominal level, and the rule
    Gaussian's disc both at its nominal levels and at the learned ghost's actual coverages (the
    rule's area-coverage relation is one curve, the quantiles of the real distances)."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    lv = res["levels"]
    cl = [v["learned_coverage"] for v in lv.values()]
    al = [v["learned_area_mean_sqft"] for v in lv.values()]
    pts = sorted([(v["rule_nominal_area_sqft"], v["rule_nominal_coverage"]) for v in lv.values()]
                 + [(v["rule_area_at_learned_coverage_sqft"], v["learned_coverage"])
                    for v in lv.values()])  # fmt: skip
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.plot(al, cl, "o-", color="#1f4e79", ms=4, label="learned ghost (individual)")
    ax.plot([a for a, _ in pts], [c for _, c in pts], "s-", color="0.5", ms=3.5,
            label="rule ghost (Gaussian disc)")  # fmt: skip
    for L, a_, c_ in zip(lv, al, cl, strict=True):
        ax.annotate(f"{float(L):.0%}", (a_, c_), textcoords="offset points", xytext=(4, -9),
                    fontsize=6.5, color="#1f4e79")  # fmt: skip
    ax.set_xscale("log")
    ticks = [25, 50, 100, 200, 400, 800]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(20, 1300)
    ax.set_xlabel("mean area of the region (sq ft, log scale)")
    ax.set_ylabel("actual coverage of the real defender")
    ax.set_ylim(0.45, 1.0)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.text(0.02, 0.97, "labels: nominal level of the learned region\n"
            f"{res['n_possessions']:,} test possessions, {res['n_defender_steps']:,} defender-steps",
            transform=ax.transAxes, fontsize=6.5, color="0.35", va="top")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-run", default="gpu_d128_lr1e-3_final")
    ap.add_argument("--sharp-poss", type=int, default=2000)
    ap.add_argument("--plot-only", action="store_true", help="redraw from the saved JSON")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    stem = f"{cfg.version}_all_{args.model_run}"
    if args.plot_only:
        res = json.loads(Path(f"reports/phase3/{stem}_sharpness_curve.json").read_text())
        sp = base / "analysis" / f"sharpness_steps_{args.model_run}.parquet"
        if sp.exists():  # refresh the extended summary (e.g. after new rule radii)
            res["extended"] = extended(pl.read_parquet(sp), res["rule_sigma_ft"])
            Path(f"reports/phase3/{stem}_sharpness_curve.json").write_text(
                json.dumps(res, indent=1)
            )
        plot(res, Path("paper/figures/sharpness_coverage_area.png"))
        return
    ev = json.loads(Path(f"reports/phase3/{stem}_eval.json").read_text())
    A, K = load_arrays(base / "ghost_arrays", "test")
    model = tu.lgd.load_model(Path("runs/phase3") / stem, A["valid"].shape[1], "cpu")
    model.eval()
    t0 = time.time()
    sig = ev["baseline_individual_leftover"]["sigma_ft"]
    cur, R = curve(model, A, K["game_id"].to_numpy(), ev["baseline_attacker_mixture"]["gamma"],
                   sig, args.sharp_poss)  # fmt: skip
    R.write_parquet(base / "analysis" / f"sharpness_steps_{args.model_run}.parquet")  # private
    res = {"model_run": args.model_run} | cur | {"extended": extended(R, sig)}
    Path(f"reports/phase3/{stem}_sharpness_curve.json").write_text(json.dumps(res, indent=1))
    plot(res, Path("paper/figures/sharpness_coverage_area.png"))
    print(json.dumps(res, indent=1), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
