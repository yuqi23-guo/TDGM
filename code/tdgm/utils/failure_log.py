import os, json
from collections import Counter
import rdkit.Chem as Chem

_CTX = {}
_I = 0
FLAG_NAMES = {
    0: "NONE", 1: "CLEANUP", 2: "PROPERTIES", 4: "SYMMRINGS", 8: "KEKULIZE",
    16: "FINDRADICALS", 32: "SETAROMATICITY", 64: "SETCONJUGATION",
    128: "SETHYBRIDIZATION", 256: "CLEANUPCHIRALITY", 512: "ADJUSTHS",
}


def set_context(**kw):
    _CTX.clear()
    _CTX.update(kw)


def flag_names(flag):
    try:
        f = int(flag)
    except Exception:
        return ["UNKNOWN"]
    if f == 0:
        return ["NONE"]
    return [name for bit, name in FLAG_NAMES.items() if bit and (f & bit)] or ["UNKNOWN"]


def sanitize_flags(mol):
    try:
        c = Chem.Mol(mol)
        f = Chem.SanitizeMol(c, catchErrors=True)
        return int(f), flag_names(f)
    except Exception as e:
        return -1, ["ERROR:" + repr(e)]


def mol_stats(mol):
    try:
        ats = list(mol.GetAtoms())
        bds = list(mol.GetBonds())
        elems = Counter(a.GetSymbol() for a in ats)
        bts = Counter(str(b.GetBondType()) for b in bds)
        frags = len(Chem.GetMolFrags(mol, sanitizeFrags=False))
        return dict(n_atoms=len(ats), n_bonds=len(bds), elements=dict(elems),
                    bond_types=dict(bts), n_fragments=frags,
                    formal_charge=sum(a.GetFormalCharge() for a in ats))
    except Exception as e:
        return {"stats_err": repr(e)}


def log_failure(stage, mol=None, exc=None, **extra):
    global _I
    _I += 1
    rec = dict(_CTX)
    rec["stage"] = stage
    rec["exc"] = repr(exc) if exc is not None else None
    if mol is not None:
        try:
            rec.update(mol_stats(mol))
        except Exception as _e:
            rec["stats_err"] = repr(_e)
        try:
            flag, names = sanitize_flags(mol)
            rec["sanitize_flag"] = flag
            rec["sanitize_flag_names"] = names
        except Exception as _e:
            rec["sanitize_flag"] = -1
            rec["sanitize_flag_names"] = ["ERROR:" + repr(_e)]
    rec.update(extra)
    path = os.environ.get("TDGM_FAIL_LOG")
    if path:
        try:
            with open(path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            pass
    d = os.environ.get("TDGM_FAIL_MOL_DIR")
    if d and mol is not None:
        try:
            os.makedirs(d, exist_ok=True)
            Chem.MolToMolFile(mol, os.path.join(d, "fail_%06d.mol" % _I), kekulize=False)
        except Exception:
            pass
    return rec
