"""Spolocne nastavenie testov. Ak v projekte chyba models.py / mtf.py (napr. v cistom klone),
nahradia sa prazdnou atrapou - testy ich funkcie nevolaju."""
import importlib, sys, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

for _name, _attrs in (("models", ("select_features", "build")), ("mtf", ("align", "prepare", "train_fold",
                                                                        "predict_fold", "votes", "combine"))):
    try:
        importlib.import_module(_name)
    except ImportError:
        stub = types.ModuleType(_name)
        for a in _attrs:
            setattr(stub, a, lambda *x, **k: (_ for _ in ()).throw(NotImplementedError(_name)))
        sys.modules[_name] = stub
