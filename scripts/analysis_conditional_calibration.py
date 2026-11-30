"""Conditional calibration of the learned individual ghost (journal version;
2026-11-27). No retraining.

The final model is scored on every valid defender-step of the 126 test games, each defender
hidden in turn with the other four visible (the sample of the reported coverage, 4.46 M steps).
Per step: NLL, entropy H(f) and HPD PIT u by Monte Carlo (128 draws), excess = NLL - H(f),
directional PITs (the univariate CDF of the mixture projected on the man-to-rim and man-to-ball
axes, evaluated at the real position; analytic), and a multimodality flag as in
phase3_multimodality.py (components of two different attackers, each with weight >= 0.15, means
>= 5 ft apart). Conditioning variables: entropy decile; the defender's listed position; on-ball
(his decoded man is the handler) or off-ball; strong / weak side of his man; distance of his man
from the ball (terciles); multimodal or not; defending team; help state.

Coverage at 50 / 80 / 90 / 95 % and mean excess by group; the PIT histogram (20 bins) and the
coverage curve on all steps; directional PIT histograms. Per-step results are kept in the
processed directory (private, no coordinates); the report has aggregates only.

Output: reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_conditional_calibration.json

Usage:
    uv run python scripts/analysis_conditional_calibration.py [--games N]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_rule_baselines import states  # noqa: E402
from ghost import data as D  # noqa: E402
from ghost.court import HOOP_LEFT  # noqa: E402
from ghost.ghost.calibration import mixture_log_density, sample_mixture  # noqa: E402
from ghost.ghost.dataset import load_arrays, mask_defenders  # noqa: E402
from phase4_reliability import listed_positions  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("lgd", HERE / "phase4_learned_ghost_dev.py")
lgd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lgd)

RUN = "gpu_d128_lr1e-3_final"
LEVELS = (0.5, 0.8, 0.9, 0.95)
W_MIN, SEP_FT = 0.15, 5.0
BS, NS = 32, 128


def norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


@torch.no_grad()
def score(
    model, A: dict, S: np.ndarray, gamma, rows: np.ndarray, g: torch.Generator
) -> pl.DataFrame:
    parts = []
    hoop = torch.tensor(HOOP_LEFT, dtype=torch.float32)
    for a in range(0, rows.size, BS):
        r = rows[a : a + BS]
        f = torch.from_numpy(np.array(A["feats"][r]))
        x = torch.from_numpy(np.array(A["ctx"][r]))
        z = torch.from_numpy(np.array(A["target"][r]))  # (B,5,T,2)
        v = torch.from_numpy(np.array(A["valid"][r]))  # (B,T)
        off = torch.stack([(f[:, 1:6, :, 0] + 0.5) * 47.0, (f[:, 1:6, :, 1] + 0.5) * 50.0], -1)
        ball = torch.stack([(f[:, 0, :, 0] + 0.5) * 47.0, (f[:, 0, :, 1] + 0.5) * 50.0], -1)
        handler = f[:, 1:6, :, 4] > 0.5  # (B,5k,T)
        g_o, g_b, g_h = gamma
        rule = g_o * off + g_b * ball[:, None] + g_h * hoop  # (B,5k,T,2)
        st = torch.from_numpy(S[r].astype(np.int64))  # (B,5d,T)
        for d in range(5):
            m = torch.zeros(len(r), 5, dtype=torch.bool)
            m[:, d] = True
            o = model(mask_defenders(f, m), x, None)
            lg, mu, sg = o["logits"][:, d], o["mu"][:, d], o["sigma"][:, d]  # (B,T,M[,2])
            zd = z[:, d]  # (B,T,2)
            ld_z = mixture_log_density(lg, mu, sg, zd[..., None, :])[..., 0]
            smp = sample_mixture(lg, mu, sg, NS, g)
            ld_s = mixture_log_density(lg, mu, sg, smp)  # (B,T,NS)
            u = (ld_s >= ld_z[..., None]).float().mean(-1)
            ent = -ld_s.mean(-1)
            # the defender's man (decoded state; help -> none) and the axes
            sd = st[:, d]  # (B,T)
            man = (sd >= 0) & (sd < 5)
            k = sd.clamp(0, 4)
            om = torch.gather(off, 1, k[:, None, :, None].expand(-1, 1, -1, 2))[:, 0]  # (B,T,2)
            w = torch.softmax(lg, -1)
            proj = {}
            for name, tgt in (("rim", hoop.expand_as(om)), ("ball", ball)):
                e = tgt - om
                e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                mz = (zd * e).sum(-1)  # (B,T)
                mm = (mu * e[..., None, :]).sum(-1)  # (B,T,M)
                proj[name] = (w * norm_cdf((mz[..., None] - mm) / sg)).sum(-1)
            # multimodality: components attached to the nearest attacker rule position
            dmu = ((mu[:, :, :, None] - rule.permute(0, 2, 1, 3)[:, :, None]) ** 2).sum(
                -1
            )  # B,T,M,5k
            att = dmu.argmin(-1)  # (B,T,M)
            big = w >= W_MIN
            sep = ((mu[:, :, :, None] - mu[:, :, None]) ** 2).sum(-1).sqrt() >= SEP_FT  # B,T,M,M
            diff = att[..., :, None] != att[..., None, :]
            multi = (big[..., :, None] & big[..., None, :] & sep & diff).flatten(-2).any(-1)
            on_ball = man & torch.gather(handler, 1, k[:, None, :])[:, 0]
            dball = (om - ball).norm(dim=-1)
            strong = torch.sign(om[..., 1] - 25) == torch.sign(ball[..., 1] - 25)
            vv = v.bool()
            bi, ti = torch.nonzero(vv, as_tuple=True)
            parts.append(pl.DataFrame({
                "row": r[bi.numpy()], "def": np.full(bi.numel(), d, np.int8), "step": ti.numpy().astype(np.int16),
                "nll": (-ld_z)[vv].numpy(), "entropy": ent[vv].numpy(), "pit": u[vv].numpy(),
                "pit_rim": proj["rim"][vv].numpy(), "pit_ball": proj["ball"][vv].numpy(),
                "multimodal": multi[vv].numpy(), "has_man": man[vv].numpy(),
                "on_ball": on_ball[vv].numpy(), "strong": (strong & man)[vv].numpy(),
                "man_ball_ft": torch.where(man, dball, torch.nan)[vv].numpy(),
            }))  # fmt: skip
    return pl.concat(parts)


def summarise(D_: pl.DataFrame, by: str) -> dict:
    agg = (
        D_.group_by(by)
        .agg(
            pl.len().alias("n"),
            *[(pl.col("pit") <= L).mean().alias(f"cov_{L}") for L in LEVELS],
            (pl.col("nll") - pl.col("entropy")).mean().alias("mean_excess"),
            pl.col("entropy").mean().alias("mean_entropy"),
        )
        .sort(by)
    )
    return {str(r[by]): {k: (float(v) if isinstance(v, float) else v) for k, v in r.items() if k != by}
            for r in agg.iter_rows(named=True)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--summarise-only", action="store_true",
                    help="recompute the report from the saved per-step file (no scoring)")  # fmt: skip
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    stem = f"{cfg.version}_all_{RUN}"
    steps_file = base / "analysis" / f"conditional_calibration_steps_{RUN}.parquet"
    if args.summarise_only:
        old = Path(f"reports/phase3/{stem}_conditional_calibration.json")
        secs = json.loads(old.read_text()).get("seconds") if old.exists() else None
        report(pl.read_parquet(steps_file), stem, secs)
        return
    ev = json.loads(Path(f"reports/phase3/{stem}_eval.json").read_text())
    A, K = load_arrays(base / "ghost_arrays", "test", mmap=True)
    T = A["valid"].shape[1]
    S = states(base, K, T)
    rows = np.arange(K.height)
    if args.games:
        keep = set(sorted(K["game_id"].unique().to_list())[: args.games])
        rows = np.flatnonzero(K["game_id"].is_in(list(keep)).to_numpy())
    model = lgd.load_model(Path("runs/phase3") / stem, T, "cpu")
    model.eval()
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    R = score(model, A, S, ev["baseline_attacker_mixture"]["gamma"], rows, g)
    pos = listed_positions(cfg)
    Kx = K.select(["row", "game_id", "def_ids", "defense_team_id"])  # row = array index
    R = (
        R.join(Kx.with_columns(pl.col("row").cast(pl.Int64)), on="row", how="left")
        .with_columns(pl.col("def_ids").list.get(pl.col("def").cast(pl.Int64)).alias("def_id"))
        .drop("def_ids")
    )
    R = R.with_columns(pl.col("def_id").replace_strict(pos, default="?").alias("position"))
    R.write_parquet(steps_file)
    report(R, stem, round(time.time() - t0))


def report(R: pl.DataFrame, stem: str, seconds) -> None:
    # groups
    R = R.with_columns(
        (pl.col("entropy").rank("ordinal") * 10 // (pl.len() + 1)).cast(pl.Int8).alias("entropy_decile"),
        pl.when(~pl.col("has_man")).then(pl.lit("help state"))
        .when(pl.col("on_ball")).then(pl.lit("on-ball")).otherwise(pl.lit("off-ball")).alias("ball_role"),
        pl.when(~pl.col("has_man")).then(pl.lit("help state"))
        .when(pl.col("strong")).then(pl.lit("strong")).otherwise(pl.lit("weak")).alias("side"),
    )  # fmt: skip
    q = R.filter(pl.col("has_man"))["man_ball_ft"].quantile(1 / 3), R.filter(pl.col("has_man"))[
        "man_ball_ft"].quantile(2 / 3)  # fmt: skip
    R = R.with_columns(
        pl.when(~pl.col("has_man")).then(pl.lit("help state"))
        .when(pl.col("man_ball_ft") <= q[0]).then(pl.lit("near"))
        .when(pl.col("man_ball_ft") <= q[1]).then(pl.lit("middle")).otherwise(pl.lit("far"))
        .alias("man_ball_tercile"))  # fmt: skip
    rep: dict = {"model_run": RUN, "n_defender_steps": R.height, "n_mc": NS,
                 "seconds": seconds,
                 "overall": summarise(R.with_columns(pl.lit("all").alias("g")), "g")["all"],
                 "man_ball_tercile_edges_ft": [float(q[0]), float(q[1])]}  # fmt: skip
    for by in ("entropy_decile", "position", "ball_role", "side", "man_ball_tercile", "multimodal",
               "defense_team_id"):  # fmt: skip
        rep[f"by_{by}"] = summarise(R, by)
    h = np.histogram(R["pit"].to_numpy(), bins=20, range=(0, 1))[0]
    rep["pit_hist_20"] = (h / h.sum()).tolist()
    # with NS = 128 draws the HPD PIT takes the values k / 128: 16 bins hold 8 values each (20 bins
    # alternate 6 and 7 values and show a saw-tooth that is an artefact)
    h16 = np.histogram(R["pit"].to_numpy(), bins=16, range=(0, 1))[0]
    rep["pit_hist_16"] = (h16 / h16.sum()).tolist()
    rep["overall_excluding_help_state"] = summarise(
        R.filter(pl.col("has_man")).with_columns(pl.lit("all").alias("g")), "g")["all"]  # fmt: skip
    rep["share_steps_help_state"] = float((~R["has_man"]).mean())
    lv = np.round(np.arange(0.05, 1.0, 0.05), 2)
    pit = R["pit"].to_numpy()
    rep["coverage_curve"] = {f"{x:.2f}": float((pit <= x).mean()) for x in lv}
    for ax in ("rim", "ball"):
        hh = np.histogram(
            R.filter(pl.col("has_man"))[f"pit_{ax}"].to_numpy(), bins=16, range=(0, 1)
        )[0]
        p = R.filter(pl.col("has_man"))[f"pit_{ax}"].to_numpy()
        rep[f"directional_pit_{ax}"] = {"hist_16": (hh / hh.sum()).tolist(), "mean": float(p.mean()),
                                        "share_below_0.1": float((p < 0.1).mean()),
                                        "share_above_0.9": float((p > 0.9).mean())}  # fmt: skip
    out = Path(f"reports/phase3/{stem}_conditional_calibration.json")
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_defender_steps", "overall", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
