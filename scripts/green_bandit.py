"""Green-route feedback as a contextual bandit (Thompson sampling).

ask       the real human-feedback loop. For each trip the system picks the two routes whose
          answer is most informative (double Thompson sampling), shows them on a map, records
          your choice, and updates the weights immediately.
              python scripts/green_bandit.py ask --pair majestic_to_hebbal --rounds 3
              python scripts/green_bandit.py ask --random-trips --rounds 10 --when 2026-03

simulate  checks the learning loop with a SYNTHETIC user whose true weights are known. It
          compares Thompson exploration with always asking "shortest vs greenest". Nothing is
          written to the real feedback file.
              python scripts/green_bandit.py simulate --rounds 60 --true 3.0,0.2,2.0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import bandit as bd  # noqa: E402
from src import feedback as fb  # noqa: E402
from src.green import prepare_graph, route_features  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config, load_graph, snap_to_node  # noqa: E402
from src.routes import haversine  # noqa: E402
from src.visualization import compare_map  # noqa: E402


def random_trips(G, n, rng, min_m=3000, max_m=9000):
    nodes = list(G.nodes)
    out = []
    while len(out) < n:
        s, t = rng.choice(len(nodes), 2, replace=False)
        s, t = nodes[s], nodes[t]
        if min_m <= haversine(G, s, t) <= max_m:
            out.append((s, t))
    return out


def _line(f):
    return (f"{f['dist_km']:5.2f} km, {f['time_min']:4.1f} min, mean AQI {f['mean_aqi']:5.1f}, "
            f"green-driveway {100 * f['green_share']:4.1f}%")


# --------------------------------------------------------------------------- ask (real users)
def cmd_ask(a, cfg):
    G = load_graph(cfg)
    info = prepare_graph(G, cfg, when=a.when, model=a.model, edge_flags=fb.edge_flag_scores(cfg))
    print(f"air-quality model: {info['aq_model']}; period: {info['when']}")
    costs = bd.EdgeCosts(G)
    prior = dict(cfg["green"]["weights"])
    rng = np.random.default_rng(a.seed)
    if a.pair:
        p = cfg["od_pairs"][a.pair]
        s, _ = snap_to_node(G, p["origin"]["lat"], p["origin"]["lon"])
        t, _ = snap_to_node(G, p["destination"]["lat"], p["destination"]["lon"])
        trips = [(s, t, a.pair)] * a.rounds
    else:
        trips = [(s, t, f"random_{s}_{t}") for s, t in random_trips(G, a.rounds, rng)]

    for i, (s, t, label) in enumerate(trips, 1):
        post = bd.fit_posterior(fb.load_preferences(cfg), prior, l2=a.l2)
        print(f"\n--- question {i}/{len(trips)}  ({label})  posterior mean "
              f"{post.weights()}  sd {np.round(post.sd(), 2).tolist()}  from {post.n} answers")
        prop = bd.propose_pair(costs, post, s, t, rng)
        if prop is None:
            r = costs.best_route(s, t, post.mean)
            print(f"  confident for this trip: recommended route {_line(route_features(G, r))}")
            continue
        out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "bandit_question.html"
        compare_map(G, [(prop.a, "#2563eb", "Route A"), (prop.b, "#ea580c", "Route B")], out,
                    "Origin", "Destination",
                    notes=f"A: {_line(prop.feats_a)}<br>B: {_line(prop.feats_b)}")
        print(f"  A: {_line(prop.feats_a)}\n  B: {_line(prop.feats_b)}\n  map: {out.relative_to(PROJECT_ROOT)}")
        ans = input("  Which would you take? [a] / [b] / [Enter] skip / [q] quit: ").strip().lower()[:1]
        if ans == "q":
            break
        if ans not in ("a", "b"):
            continue
        fb.record_preference(cfg, prop.feats_a, prop.feats_b, ans, user=a.user,
                             context={"strategy": "thompson", "how": prop.how, "trip": label,
                                      "when": info["when"], "aq_model": info["aq_model"],
                                      "thetas": [np.round(th, 4).tolist() for th in prop.thetas]})
        prefs = fb.load_preferences(cfg)
        fit = fb.fit_weights(prefs, prior, l2=a.l2)
        post = bd.fit_posterior(prefs, prior, l2=a.l2)
        fb.save_weights(cfg, {**fit, "posterior_sd": dict(zip(bd.KEYS, post.sd().round(4).tolist())),
                              "method": "Bradley-Terry MAP, Thompson-sampled queries"})
        print(f"  updated weights {post.weights()}  (sd {np.round(post.sd(), 2).tolist()})")


# --------------------------------------------------------------------------- simulate
def cmd_simulate(a, cfg):
    theta_true = np.array([float(x) for x in a.true.split(",")])
    prior = dict(cfg["green"]["weights"])
    G = load_graph(cfg)
    info = prepare_graph(G, cfg, when=a.when, model=a.model)
    print(f"air-quality model: {info['aq_model']}; period: {info['when']}")
    print(f"SYNTHETIC user: true weights {dict(zip(bd.KEYS, theta_true))}, sharpness {a.sharpness}; "
          f"prior {prior}")
    costs = bd.EdgeCosts(G)
    rng_trips = np.random.default_rng(a.seed)
    train_trips = random_trips(G, a.rounds, rng_trips)
    eval_trips = random_trips(G, a.eval_trips, rng_trips)
    best_true = [bd.true_cost(route_features(G, costs.best_route(s, t, theta_true)), theta_true)
                 for s, t in eval_trips]

    def regret(theta):
        r = []
        for (s, t), c_opt in zip(eval_trips, best_true):
            f = route_features(G, costs.best_route(s, t, theta))
            r.append(bd.true_cost(f, theta_true) - c_opt)
        return float(np.mean(r))

    rows = []
    for strategy in ("thompson", "fixed_shortest_vs_greenest"):
        rng = np.random.default_rng(a.seed + 1)
        prefs, asked = [], 0
        post = bd.fit_posterior([], prior, l2=a.l2)
        t0 = time.perf_counter()
        for rnd in range(a.rounds + 1):
            if rnd % a.eval_every == 0:
                err = float(np.linalg.norm(post.mean - theta_true))
                reg = regret(post.mean)
                rows.append({"strategy": strategy, "round": rnd, "questions_answered": asked,
                             "weight_error": err, "regret_km": reg,
                             **{f"{k}_hat": v for k, v in post.weights().items()}})
                print(f"  {strategy:28s} round {rnd:3d}  answered {asked:3d}  "
                      f"|theta - true| {err:5.2f}  regret {reg:6.3f} km-eq  "
                      f"theta {np.round(post.mean, 2).tolist()}")
            if rnd == a.rounds:
                break
            s, t = train_trips[rnd]
            prop = (bd.propose_pair(costs, post, s, t, rng) if strategy == "thompson"
                    else bd.fixed_pair(costs, post, s, t))
            if prop is None:
                continue
            prefs.append(bd.as_record(prop, bd.simulated_choice(prop, theta_true, a.sharpness, rng)))
            asked += 1
            post = bd.fit_posterior(prefs, prior, l2=a.l2)
        print(f"  ({strategy}: {time.perf_counter() - t0:.0f} s)")

    df = pd.DataFrame(rows)
    res = PROJECT_ROOT / cfg["paths"]["results_dir"]
    tag = f"_{a.tag}" if a.tag else ""
    df.to_csv(res / f"bandit_simulation{tag}.csv", index=False)
    (res / f"bandit_simulation{tag}.json").write_text(json.dumps({
        "synthetic_true_weights": dict(zip(bd.KEYS, theta_true.tolist())),
        "sharpness": a.sharpness, "prior": prior, "l2": a.l2, "seed": a.seed, "rounds": a.rounds,
        "eval_trips": a.eval_trips, "when": info["when"], "aq_model": info["aq_model"],
        "final": df.groupby("strategy").last().round(4).to_dict("index")}, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for strat, g in df.groupby("strategy"):
        axes[0].plot(g["round"], g.weight_error, marker="o", label=strat)
        axes[1].plot(g["round"], g.regret_km, marker="o", label=strat)
    axes[0].set(xlabel="trips", ylabel="|learned - true weights|", title="Weight error")
    axes[1].set(xlabel="trips", ylabel="extra cost vs best route (km-equiv.)",
                title=f"Regret on {a.eval_trips} held-out trips")
    axes[0].legend(fontsize=8)
    fig.suptitle("Green-route feedback loop with a synthetic user (known true weights)", fontsize=10)
    fig.tight_layout()
    out = PROJECT_ROOT / cfg["paths"]["figures_dir"] / f"bandit_simulation{tag}.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved results/bandit_simulation{tag}.csv and .json, "
          f"{out.relative_to(PROJECT_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ask", "simulate"):
        p = sub.add_parser(name)
        p.add_argument("--when", default=None)
        p.add_argument("--model", choices=["auto", "ml", "lur"], default="auto")
        p.add_argument("--rounds", type=int, default=5 if name == "ask" else 60)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--l2", type=float, default=1.0)
    ask = sub.choices["ask"]
    ask.add_argument("--pair")
    ask.add_argument("--random-trips", action="store_true")
    ask.add_argument("--user", default="anonymous")
    sim = sub.choices["simulate"]
    sim.add_argument("--true", default="3.0,0.2,2.0", help="synthetic user's alpha,beta,gamma")
    sim.add_argument("--sharpness", type=float, default=3.0)
    sim.add_argument("--eval-trips", type=int, default=10)
    sim.add_argument("--eval-every", type=int, default=10)
    sim.add_argument("--tag", default="", help="suffix for output files")
    a = ap.parse_args()
    cfg = load_config()
    if a.cmd == "ask":
        if not a.pair and not a.random_trips:
            ap.error("give --pair NAME or --random-trips")
        cmd_ask(a, cfg)
    else:
        cmd_simulate(a, cfg)


if __name__ == "__main__":
    main()
