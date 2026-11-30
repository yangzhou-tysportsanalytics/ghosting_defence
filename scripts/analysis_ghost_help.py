"""Ghost-expected help (journal version; D-038; 2026-11-27).

The help study used no ghost. Two help measures that use the learned individual ghost
(cross-fitted: each game scored by the fold model that was trained without it). The decision rule
was fixed before the results (D-038): the help study stays in the main text if, for at least one
definition, the consensus precision on the 48 reviewed clips is >= 0.40 (raw: 0.25), or the
within-team |t| of early - late is at least as large as with raw help.

(b) Ghost-filtered events. A detected help event (definition B) is kept only if, at its onset step
    or within 0.4 s (two 5 Hz steps), the real defender is outside his individual ghost's 80 %
    highest-density region (HPD PIT u > 0.8) AND nearer the handler than the ghost expects
    (distance to the handler below its mean over ghost draws). The first kept help after each
    on-ball screen gives early (<= 1 s) and late (1-3 s) rates per team-game.
(a') Expected help spot. 1 s after screen contact, for each third defender (neither screen
    defender), the probability under his individual ghost of standing in a help spot: >= 6 ft from
    his man (decoded matchup at contact) and nearer the handler than his man. Per screen:
    expected = 1 - prod(1 - p_d); observed = any third defender really in a help spot. Per
    team-game: the observed and expected help-spot rates, and help above expectation =
    observed early-help rate - mean expected and observed help-spot
    rate - expected. The panel regresses points on these (single rate), and on the early-help
    rate with the expected rate as a control.

Precision on the reviewed clips: consensus, and per analyst (in-sample for (b): the clips were
also used to motivate it; reported as such). Panel: as analysis_help_threshold.py (team FE and
team + opponent FE, two-way intervals; early - late from the joint model).

Outputs: <processed>/all/analysis/ghost_help_{screens,events}.parquet (private);
reports/analysis/ghost_help.json

Usage:
    uv run python scripts/analysis_ghost_help.py [--games N]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_help_strict_sensitivity as HS  # noqa: E402
import analysis_help_threshold as HT  # noqa: E402
from analysis_rule_baselines import states  # noqa: E402
from ghost import data as D  # noqa: E402
from ghost.ghost.calibration import mixture_log_density, sample_mixture  # noqa: E402
from ghost.ghost.dataset import load_arrays, mask_defenders  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("lgd", HERE / "phase4_learned_ghost_dev.py")
lgd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lgd)

CF = "gpu_d128_lr1e-3"
NS = 256
SPOT_MAN_FT = 6.0
LOOK = 5  # 1 s after contact
ONSET_WIN = 2  # onset step and the next two (0.4 s)
OUT = Path("reports/analysis/ghost_help.json")


def contact_steps(cfg: D.DataConfig) -> pl.DataFrame:
    base = cfg.processed_dir / "all"
    S = pl.read_parquet(base / "analysis" / "onball_screens.parquet").select(
        ["screen_group", "game_id", "possession_id", "defense_team_id", "t_contact_ms",
         "screened_def_id", "screener_def_id"])  # fmt: skip
    P = pl.read_parquet(base / "possessions.parquet").select(
        ["game_id", "possession_id", "t_start"]
    )
    return S.join(P, on=["game_id", "possession_id"], how="left").with_columns(
        ((pl.col("t_contact_ms") - pl.col("t_start")) / 200).round().cast(pl.Int32).alias("c_step")
    )


def candidate_events(cfg: D.DataConfig, S: pl.DataFrame) -> pl.DataFrame:
    """Help-B events that are a third-defender help within 3 s of some on-ball screen."""
    base = cfg.processed_dir / "all"
    H = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    j = (S.select(["screen_group", "game_id", "possession_id", "t_contact_ms", "screened_def_id",
                   "screener_def_id"])
         .join(H.select(["game_id", "possession_id", "def_id", "handler_id", "t_start_ms",
                         "step_start"]), on=["game_id", "possession_id"], how="inner")
         .with_columns(((pl.col("t_start_ms") - pl.col("t_contact_ms")) / 1000).alias("delay_s"))
         .filter(pl.col("delay_s").is_between(0, 3.0) & (pl.col("def_id") != pl.col("screened_def_id"))
                 & (pl.col("def_id") != pl.col("screener_def_id"))))  # fmt: skip
    return j.select(["game_id", "possession_id", "def_id", "handler_id", "t_start_ms",
                     "step_start"]).unique()  # fmt: skip


@torch.no_grad()
def score_split(split: str, cfg, S: pl.DataFrame, E: pl.DataFrame, models: dict, games, g) -> tuple:
    base = cfg.processed_dir / "all"
    A, K = load_arrays(base / "ghost_arrays", split, games, mmap=False)
    if K.height == 0:
        return [], []
    T = A["valid"].shape[1]
    ST = states(base, K, T)
    key = {(r["game_id"], r["possession_id"]): i for i, r in enumerate(K.iter_rows(named=True))}
    scr = S.filter(pl.col("game_id").is_in(K["game_id"].unique().to_list()))
    ev = E.filter(pl.col("game_id").is_in(K["game_id"].unique().to_list()))
    # needed (row, defender) pairs and their steps
    need: dict = {}
    srows, erows = [], []
    for r in scr.iter_rows(named=True):
        i = key.get((r["game_id"], r["possession_id"]))
        if i is None:
            continue
        ids = K["def_ids"][i].to_list()
        n = int(A["valid"][i].sum())
        t = r["c_step"] + LOOK
        if t < 0 or t >= n or r["c_step"] < 0:
            continue
        for d, pid in enumerate(ids):
            if pid in (r["screened_def_id"], r["screener_def_id"]):
                continue
            need.setdefault((i, d), set()).add(t)
            srows.append((r["screen_group"], i, d, int(r["c_step"]), t))
    for r in ev.iter_rows(named=True):
        i = key.get((r["game_id"], r["possession_id"]))
        if i is None:
            continue
        ids = K["def_ids"][i].to_list()
        if r["def_id"] not in ids:
            continue
        d = ids.index(r["def_id"])
        n = int(A["valid"][i].sum())
        steps = [s for s in range(r["step_start"], r["step_start"] + ONSET_WIN + 1) if 0 <= s < n]
        if not steps:
            continue
        hk = (
            K["off_ids"][i].to_list().index(r["handler_id"])
            if r["handler_id"] in K["off_ids"][i].to_list()
            else -1
        )
        need.setdefault((i, d), set()).update(steps)
        erows.append(
            (r["game_id"], r["possession_id"], r["def_id"], r["t_start_ms"], i, d, steps, hk)
        )
    # score: per (row, defender) one masked forward pass, read the needed steps
    res: dict = {}
    pairs = sorted(need)
    by_row: dict = {}
    for i, d in pairs:
        by_row.setdefault(i, []).append(d)
    rows = sorted(by_row)
    BS = 32
    fold_of = K["fold"].to_numpy()
    for a in range(0, len(rows), BS):
        rr = rows[a : a + BS]
        f = torch.from_numpy(np.array(A["feats"][rr]))
        x = torch.from_numpy(np.array(A["ctx"][rr]))
        for d in range(5):
            sel = [j for j, i in enumerate(rr) if d in by_row[i]]
            if not sel:
                continue
            m = torch.zeros(len(rr), 5, dtype=torch.bool)
            m[:, d] = True
            # one model per fold: run the batch through each fold model needed
            for fk in sorted({int(fold_of[rr[j]]) for j in sel}):
                js = [j for j in sel if int(fold_of[rr[j]]) == fk]
                o = models[fk](mask_defenders(f[js], m[js]), x[js], None)
                for jj, j in enumerate(js):
                    i = rr[j]
                    for t in sorted(need[(i, d)]):
                        res[(i, d, t)] = (
                            o["logits"][jj, d, t],
                            o["mu"][jj, d, t],
                            o["sigma"][jj, d, t],
                        )
    off = lambda i, t: np.stack([(A["feats"][i, 1:6, t, 0] + 0.5) * 47.0,  # noqa: E731
                                 (A["feats"][i, 1:6, t, 1] + 0.5) * 50.0], -1)  # fmt: skip
    hand = lambda i, t: int(np.argmax(A["feats"][i, 1:6, t, 4]))  # noqa: E731
    # (a') per screen and third defender
    out_s = []
    for sg, i, d, c, t in srows:
        lg, mu, sgm = res[(i, d, t)]
        k = int(ST[i, d, c])
        if not (0 <= k < 5):
            continue  # his man at contact unknown (help state)
        o = torch.from_numpy(off(i, t)).float()
        h = hand(i, t)
        if h == k:
            continue
        smp = sample_mixture(lg[None], mu[None], sgm[None], NS, g)[0]  # (NS,2)
        dm = (smp - o[k]).norm(dim=-1)
        dh = (smp - o[h]).norm(dim=-1)
        p = float(((dm >= SPOT_MAN_FT) & (dh < dm)).float().mean())
        z = torch.from_numpy(A["target"][i, d, t]).float()
        zm, zh = float((z - o[k]).norm()), float((z - o[h]).norm())
        out_s.append(
            {"screen_group": sg, "p_spot": p, "real_spot": bool(zm >= SPOT_MAN_FT and zh < zm)}
        )
    # (b) per event
    out_e = []
    for gid, pid, did, ts, i, d, steps, hk in erows:
        keep = False
        u_max, closer = 0.0, False
        for t in steps:
            lg, mu, sgm = res[(i, d, t)]
            z = torch.from_numpy(A["target"][i, d, t]).float()
            smp = sample_mixture(lg[None], mu[None], sgm[None], NS, g)[0]
            ld_s = mixture_log_density(lg[None], mu[None], sgm[None], smp[None])[0]
            ld_z = mixture_log_density(lg[None], mu[None], sgm[None], z[None, None])[0, 0]
            u = float((ld_s >= ld_z).float().mean())
            o = torch.from_numpy(off(i, t)).float()
            h = hk if hk >= 0 else hand(i, t)
            nearer = float((z - o[h]).norm()) < float((smp - o[h]).norm(dim=-1).mean())
            u_max = max(u_max, u)
            closer = closer or nearer
            keep = keep or (u > 0.8 and nearer)
        out_e.append({"game_id": gid, "possession_id": pid, "def_id": did, "t_start_ms": ts,
                      "keep": keep, "u_max": u_max, "nearer": closer})  # fmt: skip
    return out_s, out_e


def clip_precision(Ek: pl.DataFrame, H0: pl.DataFrame) -> dict:
    """Confirmed share among reviewed help clips kept by (b): consensus and per analyst."""
    root = Path("data/annotations")
    al = json.loads((root / "quick" / "gdq_v1" / "allocation.json").read_text())["items"]
    ans = {c: json.loads((root / "raw" / f"{c}_gdq_v1_answers.json").read_text(encoding="utf-8"))["answers"]
           for c in ("A1", "A2", "ADJ")}  # fmt: skip
    res = {w: {"kept": 0, "kept_yes": 0, "all": 0, "all_yes": 0} for w in ("consensus", "A1", "A2")}
    missing = 0
    for i, a in al.items():
        if a["task"] != "E" or a["category"] not in ("help_early", "help_late", "help_corner"):
            continue
        h = (H0.filter((pl.col("game_id") == a["game_id"]) & (pl.col("possession_id") == a["possession_id"])
                       & (pl.col("def_id") == a["defs"][0]))
             .with_columns((pl.col("t_start_ms") - a["t_ms"]).abs().alias("dd")).sort("dd").row(0, named=True))  # fmt: skip
        e = Ek.filter((pl.col("game_id") == h["game_id"]) & (pl.col("possession_id") == h["possession_id"])
                      & (pl.col("def_id") == h["def_id"]) & (pl.col("t_start_ms") == h["t_start_ms"]))  # fmt: skip
        if e.height == 0:
            missing += 1
            continue
        kept = bool(e["keep"][0])
        x, y = ans["A1"][i]["a"], ans["A2"][i]["a"]
        votes = {"consensus": x if x == y else ans["ADJ"][i]["a"], "A1": x, "A2": y}
        for w, c in votes.items():
            if c == "cant":
                continue
            yes = c in ("full", "stunt")
            res[w]["all"] += 1
            res[w]["all_yes"] += yes
            if kept:
                res[w]["kept"] += 1
                res[w]["kept_yes"] += yes
    for w in res:
        r = res[w]
        r["precision_kept"] = r["kept_yes"] / r["kept"] if r["kept"] else None
        r["precision_all"] = r["all_yes"] / r["all"] if r["all"] else None
    res["clips_without_scored_event"] = missing
    return res


def panel_fits(S0: pl.DataFrame, H: pl.DataFrame, pts: pl.DataFrame) -> dict:
    S = HS.first_help(S0, H)
    return HT.curve(S, pts, [1.0])["1.0"]


def tstat(e: dict) -> float:
    lo, hi = e["ci95_twoway"]
    w = (hi - lo) / 3.92
    return e["coef"] / w if w > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=None, help="first N games per split (test)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    S = contact_steps(cfg)
    E = candidate_events(cfg, S)
    T = 121
    models = {k: lgd.load_model(Path("runs/phase3") / f"{cfg.version}_all_{CF}_fold{k}", T, "cpu")
              for k in range(5)}  # fmt: skip
    t0 = time.time()
    all_s, all_e = [], []
    cache = base / "analysis" / "ghost_help_parts"  # private, per chunk (resumable)
    cache.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        games = sorted(pl.read_parquet(base / "ghost_arrays" / split / "keys.parquet")["game_id"]
                       .unique().to_list())  # fmt: skip
        if args.games:
            games = games[: args.games]
        for a in range(0, len(games), 20):  # 20 games at a time (memory); one cached part each
            part = cache / f"{split}_{a:04d}.parquet"
            if part.exists() and not args.games:  # resume: this chunk is done
                print(f"[{split} {a + 20}/{len(games)}] cached", flush=True)
                continue
            # the chunk's own generator: a resumed run draws the same samples
            gc = torch.Generator().manual_seed(
                {"train": 0, "val": 1, "test": 2}[split] * 10_000 + a
            )
            s_, e_ = score_split(split, cfg, S, E, models, games[a : a + 20], gc)
            if not args.games:
                pl.DataFrame({"kind": ["s"] * len(s_) + ["e"] * len(e_),
                              "json": [json.dumps(x) for x in s_ + e_]}).write_parquet(part)  # fmt: skip
            else:
                all_s += s_
                all_e += e_
            print(f"[{split} {a + 20}/{len(games)}] {time.time() - t0:.0f}s", flush=True)
    if not args.games:
        for part in sorted(cache.glob("*.parquet")):
            for k, j in pl.read_parquet(part).iter_rows():
                (all_s if k == "s" else all_e).append(json.loads(j))
    Sd = pl.DataFrame(all_s)
    Ed = pl.DataFrame(all_e)
    Sd.write_parquet(base / "analysis" / "ghost_help_screens.parquet")
    Ed.write_parquet(base / "analysis" / "ghost_help_events.parquet")
    # (b): filtered events -> panel
    H0 = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    Hk = H0.join(Ed.filter(pl.col("keep")).select(["game_id", "possession_id", "def_id", "t_start_ms"]),
                 on=["game_id", "possession_id", "def_id", "t_start_ms"], how="semi")  # fmt: skip
    S0 = HT.screens(cfg)
    pts = HT.points(cfg, drop_garbage=False)
    if args.games:
        keep_g = set(
            Sd.join(S.select(["screen_group", "game_id"]), on="screen_group")["game_id"].to_list()
        )
        S0 = S0.filter(pl.col("game_id").is_in(list(keep_g)))
    raw = panel_fits(S0, H0, pts)
    filt = panel_fits(S0, Hk, pts)
    rep: dict = {"n_screens_scored": Sd.height, "n_events_scored": Ed.height,
                 "share_events_kept": float(Ed["keep"].mean()), "seconds": round(time.time() - t0),
                 "b_ghost_filtered": {"panel": filt, "panel_raw_same_screens": raw,
                                      "precision": clip_precision(Ed, H0)}}  # fmt: skip
    # (a'): expected help spot per screen
    sc = (Sd.group_by("screen_group").agg((1 - (1 - pl.col("p_spot")).product()).alias("exp_spot"),
                                          pl.col("real_spot").any().cast(pl.Float64).alias("obs_spot"))
          .join(S.select(["screen_group", "game_id", "defense_team_id"]), on="screen_group"))  # fmt: skip
    rates = HT.rates(HS.first_help(S0, H0), 1.0)
    tg = (sc.group_by(["game_id", "defense_team_id"]).agg(pl.col("exp_spot").mean(), pl.col("obs_spot").mean())
          .join(rates, on=["game_id", "defense_team_id"], how="inner")
          .join(pts, on=["game_id", "defense_team_id"], how="inner")
          .with_columns((pl.col("early") - pl.col("exp_spot")).alias("early_above_exp"),
                        (pl.col("obs_spot") - pl.col("exp_spot")).alias("spot_above_exp")))  # fmt: skip
    a_res = {"mean_expected_spot": float(sc["exp_spot"].mean()), "mean_observed_spot": float(sc["obs_spot"].mean()),
             "n_team_games": tg.height}  # fmt: skip
    for name, fe in HT.FE.items():
        a_res[name] = {
            "early_above_expectation": HT.fit(tg.rename({"early_above_exp": "x1"}), ["x1"], fe)[
                "x1"
            ],
            "spot_above_expectation": HT.fit(tg.rename({"spot_above_exp": "x2"}), ["x2"], fe)["x2"],
            "observed_spot": HT.fit(tg.rename({"obs_spot": "x3"}), ["x3"], fe)["x3"],
            # HT.fit's "difference" assumes regressors early and late; it has no meaning here
            "early_given_expected": {
                k: v for k, v in HT.fit(tg, ["early", "exp_spot"], fe).items() if k != "difference"
            },
        }
    rep["a_expected_spot"] = a_res
    # decision rule
    dec = {}
    for name in HT.FE:
        dec[name] = {"t_raw_early_minus_late": tstat(raw[name]["joint"]["difference"]),
                     "t_b_early_minus_late": tstat(filt[name]["joint"]["difference"])}  # fmt: skip
    pb = rep["b_ghost_filtered"]["precision"]["consensus"]["precision_kept"]
    rep["decision_rule"] = {
        "t": dec, "consensus_precision_b": pb,
        "keep_main_text": bool((pb is not None and pb >= 0.40) or any(
            abs(v["t_b_early_minus_late"]) >= abs(v["t_raw_early_minus_late"]) for v in dec.values())),
        "note": "(a') has no early - late contrast and no event precision; it is judged descriptively",
    }  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_screens_scored", "n_events_scored", "share_events_kept",
                                          "decision_rule")}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
