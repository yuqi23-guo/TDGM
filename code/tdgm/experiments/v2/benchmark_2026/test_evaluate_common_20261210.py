from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

from evaluate_common_20261210 import (
    evaluate_native_sdf_with_raw_npz,
    evaluate_sdf,
    failure,
    geometry_metrics,
    ideal_bond_length,
)


def ethane(path: Path) -> None:
    editable = Chem.RWMol()
    a = editable.AddAtom(Chem.Atom(6))
    b = editable.AddAtom(Chem.Atom(6))
    editable.AddBond(a, b, Chem.BondType.SINGLE)
    molecule = editable.GetMol()
    conformer = Chem.Conformer(2)
    conformer.SetAtomPosition(0, (5.0, 0.0, 0.0))
    conformer.SetAtomPosition(1, (6.54, 0.0, 0.0))
    molecule.AddConformer(conformer)
    writer = Chem.SDWriter(str(path))
    writer.write(molecule)
    writer.close()


with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    sdf = directory / "ethane.sdf"
    ethane(sdf)
    protein = np.asarray([[3.0, 0.0, 0.0]], dtype=float)
    result = evaluate_sdf(sdf, protein)
    assert result["valid"] == 1
    assert abs(result["minpl"] - 2.0) < 1e-10
    assert result["steric"] == 1
    assert result["joint"] == 1
    assert abs(result["bond"]) < 1e-8

    bad = directory / "bad.sdf"
    bad.write_text("not an sdf")
    result = evaluate_sdf(bad, protein)
    assert result["valid"] == 0 and result["steric"] == 0 and result["joint"] == 0

    result = evaluate_sdf(directory / "missing.sdf", protein)
    assert result["valid"] == 0 and result["failure_reason"] == "missing_sdf"

    raw = directory / "raw.npz"
    np.savez(raw, pos=np.asarray([[5.0, 0.0, 0.0], [6.54, 0.0, 0.0]]))
    result = evaluate_native_sdf_with_raw_npz(sdf, raw, protein)
    assert result["valid"] == 1 and result["joint"] == 1
    result = evaluate_native_sdf_with_raw_npz(directory / "missing.sdf", raw, protein)
    assert result["valid"] == 0 and result["minpl"] == 2.0

geom = geometry_metrics(np.asarray([[5.0, 0.0, 0.0]]), np.asarray([[3.0, 0.0, 0.0]]))
assert geom["minpl"] == 2.0
assert failure("explicit_failure")["valid"] == 0
single = Chem.RWMol()
i = single.AddAtom(Chem.Atom(6))
j = single.AddAtom(Chem.Atom(6))
single.AddBond(i, j, Chem.BondType.SINGLE)
assert ideal_bond_length(single.GetMol().GetBondWithIdx(0)) == 1.54
print("EVALUATOR_UNIT_PASS cases=6")

