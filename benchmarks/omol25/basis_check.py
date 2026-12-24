# Licensed under the Apache License, Version 2.0.
"""Compare installed PySCF with the def2-TZVPD file released for OMol25.

Read the orbital definitions and ECPs from the original FAIR-Chem file.
No parameters are installed or changed. Report discrepancies before users
calculate a shard containing unsupported elements.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pyscf import gto, __version__
from pyscf.lib.exceptions import BasisNotFoundError
from pyscf.data.elements import ELEMENTS


# The pinned file's $DATA section lists H through Rn in atomic number order.
# Verify it before interpreting the element names by position.
SHA256 = '7389c56f0cff9e76098b0757a34d1abdd79c48e9249597cea074a0106a3462a6'


def reference(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('Expected the pinned FAIR-Chem def2-tzvpd.bas file')
    text = raw.decode()
    lines = iter(text.split('$DATA')[1].split('$END')[0].strip().splitlines())
    shells = {}
    for line in lines:
        if line.strip().isalpha():
            block = shells[len(shells) + 1] = []
        elif line.strip():
            kind, n = line.split()
            terms = [list(map(float, next(lines).split()[1:])) for _ in range(int(n))]
            block.append(['SPDFGHI'.index(kind), *terms])

    ecps = {}
    for entry in text.split('$ECP')[1:]:
        lines = iter(entry.split('$END')[0].strip().splitlines())
        name, _, core, highest = next(lines).replace(' -ECP', '-ECP').split()
        z = ELEMENTS.index(name.split('-')[0].title())
        terms = []
        for i in range(int(highest) + 1):
            # PySCF places the local potential in channel -1.
            channel = -1 if i == int(highest) else i
            for _ in range(int(next(lines).split()[0])):
                c, power, exponent = next(lines).split()
                terms.append((channel, int(power), float(exponent), float(c)))
        ecps[z] = int(core), sorted(terms)
    return shells, ecps


def orbital_overlap(symbol, reference_basis, actual):
    """Smallest cosine of a principal angle between the two AO spaces."""
    a, b = [gto.M(atom=[(symbol, (0., 0., 0.))], basis={symbol: basis},
                  spin=gto.charge(symbol) % 2, cart=False, verbose=0)
            for basis in (reference_basis, actual)]
    if a.nao != b.nao:
        return a.nao, b.nao, 0.
    # S_AA = L_A L_A.T. The singular values of L_A^-1 S_AB L_B^-T
    # do not depend on shell order, primitive normalization or AO phases.
    la, lb = [np.linalg.cholesky(m.intor_symmetric('int1e_ovlp')) for m in (a, b)]
    cross = np.linalg.solve(la, gto.intor_cross('int1e_ovlp', a, b))
    overlap = np.linalg.solve(lb, cross.T)
    return a.nao, b.nao, float(np.linalg.svd(overlap, compute_uv=False).min())


def compare(z, basis, ecp):
    symbol = ELEMENTS[z]
    item = dict(z=z, symbol=symbol, ok=False)
    try:
        actual = gto.basis.load('def2-tzvpd', symbol)
    except (KeyError, BasisNotFoundError) as exc:
        item.update(reason=str(exc).splitlines()[0])
        return item
    n, m, cosine = orbital_overlap(symbol, basis, actual)
    item.update(omol25_nao=n, installed_nao=m, min_overlap=cosine)
    if ecp:
        data = gto.basis.load_ecp('def2-tzvpd', symbol)
        if not data or data[0] != ecp[0]:
            item.update(reason='ECP absent or wrong core size')
            return item
        terms = sorted((l, j, a, c) for l, block in data[1]
                       for j, power in enumerate(block) for a, c in power)
        if [t[:2] for t in terms] != [t[:2] for t in ecp[1]]:
            item.update(reason='ECP channel or power differs')
            return item
        item['max_ecp_difference'] = float(np.max(np.abs(np.array(terms) - ecp[1])))
    # The ECP file rounds some coefficients to seven decimal places.
    # Both comparisons screen for representation differences, with no
    # extrapolation to energy or force error.
    item['ok'] = abs(1. - cosine) < 1.e-8 and item.get('max_ecp_difference', 0.) < 1.e-7
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--elements', type=int, nargs='+', choices=range(1, 87), metavar='Z')
    args = p.parse_args()
    basis, ecp = reference(args.file)
    elements = sorted(set(args.elements or basis))
    results = [compare(z, basis[z], ecp.get(z)) for z in elements]
    print(json.dumps(dict(pyscf=__version__, source_sha256=SHA256, elements=results),
                     indent=2, allow_nan=False))
    return int(any(not r['ok'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
