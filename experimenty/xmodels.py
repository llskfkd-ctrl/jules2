"""Dalsie klasifikatory ako kandidati na hlas (kolo 6b): walk-forward bota iba s tymito modelmi.
python xmodels.py <seed> [MODELS] -> xm_<seed>.pkl (stlpce modelov a *_ref)"""
import os, sys, pickle, time
W = os.path.dirname(os.path.abspath(__file__)); os.environ["ENV_FILE"] = f"{W}/base.env"
sys.path.insert(0, os.path.dirname(W)); sys.path.insert(0, W)
seed = sys.argv[1]; models = sys.argv[2] if len(sys.argv) > 2 else "lgbm@H1,logit,forest"
import config                    # nacita base.env (prepise os.environ) -> zmeny az po importe
os.environ.update(MODEL_SEEDS="3", MODEL_SEED=seed, MODELS=models, MTF_MODE="off", MIN_AGREE="1", META_FILTER="false",
                  DAILY_BIAS="", CONF_LOW_LOT="1", PATTERN_MODELS="", VOTE_MODE="count")
cfg = config.Config(); config.cfg = cfg
assert cfg.MODELS == models.split(","), cfg.MODELS
import engine, main, ckpt
main.cfg = cfg
t0 = time.time()
df, pip, _ = main.load_data(); tf = main.load_tf_data(df)
ckpt.patch(f"{W}/ck_xm_{seed}")
res = engine.run_backtest(cfg, df, pip, tf_data=tf)
pickle.dump(res["P"], open(f"{W}/xm_{seed}.pkl", "wb"))
print(seed, "hotovo", round(time.time() - t0), "s", list(res["P"].columns))
