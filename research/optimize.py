"""Parameter search for a strategy family with three methods (random, Optuna TPE = Bayesian, genetic algorithm).
The objective (experiment.objective) is computed on the FIT period (2008-2021) only. Validation metrics are
recorded for every trial but are NOT used by the optimisers; they are used later by select.py.

  python research/optimize.py <family> <method> <n_trials> <seed>
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "research")
import experiment as X

# search spaces: name -> (kind, low, high[, choices])
SPACES = {
    "donchian": dict(N=("int", 12, 720), M_ratio=("float", 0.2, 1.0), sl=("float", 0.4, 5.0),
                     trail=("float", 0.0, 6.0), trend_ema=("cat", [0, 50, 100, 200, 400]),
                     weekend_flat=("cat", [True, False])),
    "tsmom": dict(L=("int", 5, 250), z=("float", 0.0, 1.5), z_exit=("float", -0.5, 0.5), sl=("float", 1.0, 5.0),
                  trail=("float", 0.0, 5.0), hour=("int", 3, 20), weekend_flat=("cat", [True, False])),
    "ema_cross": dict(fast=("int", 5, 120), slow_ratio=("float", 1.5, 8.0), sl=("float", 1.0, 5.0),
                      trail=("float", 0.0, 6.0), weekend_flat=("cat", [True, False])),
    "asia_breakout": dict(start=("int", 7, 11), last_entry=("int", 12, 18), sl=("float", 0.5, 3.0),
                          tp=("float", 0.0, 4.0), buffer=("float", 0.0, 0.5), rmin=("float", 0.0, 2.0),
                          rmax=("float", 2.0, 8.0)),
}


def decode(family, g):
    """Search-space genome -> strategy params (derived params resolved here)."""
    p = dict(g)
    if family == "donchian":
        p["M"] = max(2, int(round(p.pop("M_ratio") * p["N"])))
    if family == "ema_cross":
        p["slow"] = max(p["fast"] + 2, int(round(p.pop("slow_ratio") * p["fast"])))
    if family == "tsmom" and p["z_exit"] > p["z"]:
        p["z_exit"] = p["z"]
    if p.get("trail", 1) < 0.5:
        p["trail"] = 0.0
    return p


def sample(space, rng):
    g = {}
    for k, s in space.items():
        if s[0] == "int":
            g[k] = int(rng.integers(s[1], s[2] + 1))
        elif s[0] == "float":
            g[k] = float(rng.uniform(s[1], s[2]))
        else:
            g[k] = s[1][int(rng.integers(len(s[1])))]
    return g


def evaluate(family, g, tag):
    p = decode(family, g)
    _, r = X.run(family, p, tag=tag)
    return X.objective(r), r


def random_search(family, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        evaluate(family, sample(SPACES[family], rng), f"random_s{seed}")


def tpe(family, n, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = SPACES[family]

    def f(trial):
        g = {}
        for k, s in space.items():
            if s[0] == "int":
                g[k] = trial.suggest_int(k, s[1], s[2])
            elif s[0] == "float":
                g[k] = trial.suggest_float(k, s[1], s[2])
            else:
                g[k] = trial.suggest_categorical(k, s[1])
        return evaluate(family, g, f"tpe_s{seed}")[0]
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(f, n_trials=n)


def genetic(family, n, seed, pop=24):
    """Simple GA: tournament selection, uniform crossover, gaussian/categorical mutation, elitism 2."""
    rng = np.random.default_rng(seed)
    space = SPACES[family]
    P = [sample(space, rng) for _ in range(pop)]
    F = [evaluate(family, g, f"ga_s{seed}")[0] for g in P]
    done = pop
    while done < n:
        order = np.argsort(F)[::-1]
        new = [P[order[0]], P[order[1]]]
        newF = [F[order[0]], F[order[1]]]
        while len(new) < pop and done < n:
            def pick():
                a, b = rng.integers(pop, size=2)
                return P[a] if F[a] >= F[b] else P[b]
            a, b = pick(), pick()
            c = {k: (a[k] if rng.random() < 0.5 else b[k]) for k in space}
            for k, s in space.items():
                if rng.random() < 0.25:
                    if s[0] == "cat":
                        c[k] = s[1][int(rng.integers(len(s[1])))]
                    else:
                        v = c[k] + rng.normal(0, 0.15 * (s[2] - s[1]))
                        v = min(max(v, s[1]), s[2])
                        c[k] = int(round(v)) if s[0] == "int" else float(v)
            new.append(c); newF.append(evaluate(family, c, f"ga_s{seed}")[0]); done += 1
        P, F = new, newF


if __name__ == "__main__":
    fam, method, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    dict(random=random_search, tpe=tpe, ga=genetic)[method](fam, n, seed)
    print("done", fam, method, n, seed)
