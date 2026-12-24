# OMol25 dataset compatibility

**Keep the proposed labels separate from OMol25.** The six-system
tests check the accelerated solver against the specified FP64
calculation. Across 942 distinct geometries, that FP64 calculation
never met both absolute limits against the stored labels. On 786
geometries the two references are too far apart for any single result
to meet both sets of tolerances.

## Comparison across six panels

The [first four panels](RESULTS.md#compatibility-of-the-two-sets-of-tolerances)
initially had 500 converged FP64 controls for 506 inputs. We recovered
the other six with independent starts, then included two more panels
from the training split. The unrestricted panel contains 144 unrestricted
singlets and 144 higher-multiplicity inputs. The final panel contains
the 74 pairs described below. All six panels use fixed grids for the
gradient, with the full auxiliary-basis response.

| Panel | Converged FP64 | Energy passes | Force passes | Both pass | Energy conflicts | Force conflicts | Either conflict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Twenty structures | 20/20 | 0 | 4 | 0 | 20 | 4 | 20 |
| First stratified | 48/48 | 0 | 20 | 0 | 40 | 13 | 42 |
| Second stratified | 96/96 | 2 | 42 | 0 | 89 | 18 | 90 |
| Pairwise | 342/342 | 0 | 191 | 0 | 294 | 10 | 295 |
| Unrestricted | 288/288 | 0 | 160 | 0 | 213 | 57 | 216 |
| Additional pairs | 148/148 | 0 | 60 | 0 | 123 | 14 | 123 |
| **Total** | **942/942** | **2** | **477** | **0** | **779** | **116** | **786** |

A pass compares the FP64 value directly with the published label.
A conflict means the two intervals of acceptable predictions are
disjoint, accounting for each test's units. For forces, a conflict
in any Cartesian component suffices. Across the 942 inputs the
median absolute energy difference was 0.4061 meV/atom and the median
maximum force difference was 4.972 meV/Å. The sample deliberately
includes challenging electronic states. These counts describe this
sample only.

For each of the six recovered controls we kept the lower-energy
converged solution without consulting any labels. Both starts converged
on all six inputs. Five pairs of solutions differed by 111 to 599
meV/Å in at least one component. The remaining pair differed by
0.0402 meV/Å or less. This is a separate source of uncertainty from
the systematic shift in closed-shell energies.

We verified unique atom and coordinate sequences and matched each
control to the input geometry and spin fingerprint. The SHA-256 of
the six geometry-only JSONL files concatenated in table order is
`e4d6e0c780039e56f5f432ccb103243c199498d8744e5eb4207c5d43d888b8e1`.
The additional starts ran on PBS 9258104 under
`022mja9z00fj1d807lk638qb3_Apex`.

## How the comparison was made

The numerical gate uses ωB97M-V, def2-TZVPD with the corresponding
ECPs, def2-universal-jkfit and PySCF integration levels 3 and 1. Both
Coulomb and exchange use density fitting. The [public OMol25 ORCA
recipe](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/calc.py)
uses RIJCOSX, def2/J and DEFGRID3. The exchange algorithms, fitting
sets and numerical quadratures differ. Agreement on the functional
and orbital basis alone does not establish agreement on the labels.

We selected 74 pairs of distinct structures. Each pair shared a
composition, charge, multiplicity, spin treatment and source. The
selection used geometry metadata and a hash of the composition, charge
and multiplicity. We excluded groups seen in the earlier panels and
used at most 900 orbital functions. This diagnostic panel spans eight
chemical groups and is too small to estimate dataset-wide pass rates.
The test split was untouched.

The panel contained 92 restricted singlets, 12 unrestricted singlets
and 44 higher-multiplicity inputs. All 30 elements in the panel passed
the [orbital and ECP checks](README.md#verify-orbital-and-core-potential-definitions)
against the [OMol25 basis file](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/basis/def2-tzvpd.bas)
with PySCF 2.14.0. The check only covers those elements.

We sent only geometries to the workers. We recorded the two original
solver runs, their grid-response variants, the first FP64 run and
the CPU decomposition inputs before attaching the published labels
locally. The original FP64 run converged on 144 of 148 structures.
Follow-up calculations used atomic and MINAO initial guesses and
independent orbital minimization. The lowest converged FP64 energy
determined the control for each geometry. Published values played
no role in selecting an SCF solution. These follow-ups are diagnostic.
They do not constitute a new blind test of any solver changes.

## Raw labels at the stored geometries

Every energy comparison uses the absolute difference per atom.
The force check uses the largest absolute Cartesian component
difference per molecule. Both limits are strict. We used the [ASE
ORCA reader](https://gitlab.com/ase/ase/-/blob/master/ase/io/orca.py)
and [2014 unit convention](https://gitlab.com/ase/ase/-/blob/master/ase/units.py)
for the external comparison. No energies or forces were shifted.

| FP64 control | Converged | Energy below 0.15 meV/atom | Force below 5 meV/Å | Both |
|---|---:|---:|---:|---:|
| Fixed grid | 148/148 | 0 | 60 | 0 |
| With grid response | 148/148 | 0 | 72 | 0 |

The median absolute energy difference was 0.4147 meV/atom. The
median maximum force difference was 5.434 meV/Å at fixed grids and
5.076 meV/Å with grid response. Including grid motion reduced the
median norm of the net force from 2.550 to 1.72e-8 meV/Å.

On 123 structures the energy intervals allowed by the two references
were disjoint. For example, two energy references separated by at
least 0.30 meV/atom in common units cannot both be within the strict
0.15 meV/atom tolerance of one result. The [scorer](labels.py) accounts
for the small difference between the units used by the two tests.
The conflict already exists at the reference level. Further numerical
precision in a PVC kernel cannot resolve it.

## Where the energy difference comes from

For each of the eight chemical groups we chose the pair with the fewest
orbital functions. On these 16 molecules we solved the same equations
independently with CPU PySCF 2.14.0 and Libxc 7.0.0. One MINAO start
failed and another reached a higher-energy state. Atomic starts with
orbital minimization recovered the states reached by the independent
Aurora controls. All 16 CPU controls then agreed with Aurora within
0.00080 meV/atom and 0.050 meV/Å.

At each converged density we changed individual terms for diagnosis.
The table shows absolute differences from the stored energies in
meV/atom. Direct exchange includes the full-range and long-range
contributions with the functional's hybrid coefficients.

| Coulomb calculation | Exchange calculation | Within energy limit | Median | Maximum |
|---|---|---:|---:|---:|
| Required JK fit | Required JK fit | 0/16 | 0.42086 | 0.95938 |
| def2-universal-jfit | Required JK fit | 14/16 | 0.09098 | 0.17264 |
| Required JK fit | Direct | 0/16 | 0.31853 | 0.81844 |
| def2-universal-jfit | Direct | 16/16 | 0.01198 | 0.12813 |
| Direct | Direct | 0/16 | 0.65386 | 1.17676 |

The large effect of the Coulomb fitting set helps explain the discrepancy.
Direct exchange is a diagnostic for the exchange approximation. It does
not implement ORCA's COSX algorithm. These frozen-density calculations
provide neither self-consistent forces nor a certified replacement.
The production auxiliary basis remains def2-universal-jkfit.

## An unstable doublet

The calcium doublet C₄H₂CaO₂⁺ on line 15 of the 148-structure geometry
file illustrates why a converged SCF can give a large label error.
Its geometry fingerprint is
`8f7424c025c4ac97a95d397633f985eeb67fa4316f2833b3c4e30ae092323d66`.
The [CPU stability check](README.md#checking-unrestricted-electronic-states)
used only this geometry, charge and multiplicity. Both runs used the
required JK fit. The last two columns compare with the stored label.

| UKS attempt | Cycles | Energy (Ha) | ⟨S²⟩ | Absolute energy error (meV/atom) | Peak force error (meV/Å) |
|---|---:|---:|---:|---:|---:|
| Atomic start | 40 | −981.131346720627 | 0.75016 | 66.0912 | 4806.28 |
| Restart after a negative stability test | 28 | −981.152977691607 | 0.76585 | 0.6903 | 9.220 |

At one quarter of the rotation proposed by the internal Hessian,
the full energy fell by 0.000268 and 0.000332 hartree in opposite
directions. Half steps also lowered it. Rotating the alpha frontier
pair alone by ±0.12 and ±0.06 radians gave the same sign in all four
tests. The restarted solution passed the internal check. An independent
MINAO start reached the same energy within 2e-12 hartree and agreed
on the fixed-grid forces within 0.0011 meV/Å.

Resolving the instability still leaves this record outside both
published-label limits. These additional starts do not replace any
predictions in the panel scores.

## Reproduction and limits

See the [geometry and scoring instructions](README.md#agreement-with-published-omol25-labels)
and the [CPU fitting diagnostic](README.md#isolate-the-coulomb-and-exchange-fits).
The CPU program supports the two standard initial guesses. The two hard
cases above needed additional orbital optimization. Preserve failed
starts in any report. A difference in stationary state can dominate
the numerical differences between the programs.

The Aurora logs on PBS 9258104 use prefix `022mja9z00fj1d807lk638q`.
The original solver comparisons have suffixes `0_Tide`, `0m_Tide`,
`1_Run` and `2_Move`. The independent controls use `4a_Ref`,
`a0_Orbits`, `a1_Orbits`, `9_Caps` and `a2_Surf`. Geometry-only file
SHA-256 digests are listed here so an input substitution can be detected.

| Panel | SHA-256 |
|---|---|
| 148 structures | `3f54f6c3882d895309a3f5d63290234c54e865e68e231917ec2470648b725f31` |
| 16 structures | `b621b1151489007dac31c1be8a9a1843ef07486be8c1c84e27c150650be46c2d` |
