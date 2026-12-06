"""Walk-forward s ulozenim predikcii kazdeho obdobia na disk -> po restarte kontajnera pokracuje."""
import os, pickle
import pandas as pd

def patch(ckdir):
    import engine, mtf
    os.makedirs(ckdir, exist_ok=True)
    def walk_forward(cfg, df, X, fwd, starts, cache=None, progress=False, M=None, extra=None):
        valid = engine.base_valid(X)
        out = []
        skip = pd.Timestamp(os.environ["CK_START"]) if os.environ.get("CK_START") else None
        for i, s in enumerate(starts):
            f = f"{ckdir}/{s:%Y%m}.pkl"
            if skip is not None and s < skip:          # CK_START: obdobia pred testom sa netrenuju (setri cas)
                continue
            if os.path.exists(f):
                part = pickle.load(open(f, "rb"))
            else:
                end = s + pd.DateOffset(months=cfg.RETRAIN_MONTHS)
                mask = valid & (df.index >= s) & (df.index < end)
                part = None
                if mask.any():
                    kw = {"extra": extra} if extra else {}
                    fold = engine.train_fold(cfg, df, X, fwd, s, **kw) if kw else engine.train_fold(cfg, df, X, fwd, s)
                    if fold is not None:
                        if M is not None:
                            fold["mtf"] = mtf.train_fold(cfg, df, M, s)
                        part = engine.predict_fold(cfg, fold, X[mask], **kw) if kw else engine.predict_fold(cfg, fold, X[mask])
                        if M is not None:
                            ex = mtf.predict_fold(cfg, fold["mtf"], M, mask.values)
                            part = pd.concat([part, pd.DataFrame(ex, index=part.index)], axis=1)
                tmp = f + ".tmp"; pickle.dump(part, open(tmp, "wb")); os.replace(tmp, f)
            if part is not None:
                out.append(part)
            if progress:
                print(f"{i + 1}/{len(starts)} {s:%Y-%m}", flush=True)
        return (pd.concat(out) if out else pd.DataFrame()), []
    engine.walk_forward = walk_forward
