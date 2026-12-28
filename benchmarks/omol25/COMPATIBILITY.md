# OMol25 dataset compatibility

**Keep the new labels separate from OMol25.** Only 4 of 4,446 independent
FP64 controls passed both absolute limits against the stored labels.
On 4,063 inputs, no result can meet both the project and published-label
limits. These panels deliberately cover different chemical and numerical
cases. The counts do not estimate a population pass rate.

### Two additional validation panels

We froze the geometries before reading the labels. Both panels consist
of restricted singlets from the training split with elements up to argon.
All 988 neutral structures have a composition, charge and multiplicity
combination absent from the earlier inventory. The 150 ions span charges
−3 to +2. Some share compositions with earlier ions. All 4,446 IDs and
sets of nuclear positions are distinct.

The accelerated solver in the [twenty-eighth checkpoint](RESULTS.md#twenty-eighth-pvc-checkpoint)
passed all 1,138 comparisons with the required FP64 calculation. The
largest errors were 0.004016 meV/atom and 2.680 meV/Å. **Neither solver
passed both limits on any of the 1,138 published labels.** The table
counts FP64 results within each strict limit and cases where the two
references differ by at least twice the limit. A conflict in either
quantity precludes a joint pass.

| Panel | Compared | Energy passes | Force passes | Both pass | Energy conflicts | Force conflicts | Either conflict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier panels | 3,308 | 12 | 1,629 | 4 | 2,964 | 212 | 2,985 |
| Additional neutrals | 988 | 1 | 541 | 0 | 935 | 33 | 939 |
| Additional ions | 150 | 0 | 33 | 0 | 139 | 6 | 139 |
| All panels | 4,446 | 13 | 2,203 | 4 | 4,038 | 251 | 4,063 |

All 1,138 FP64 energies exceeded their published values after conversion
with ASE 2014 units. The median excess was 0.39868 meV/atom for neutrals
and 0.47317 for ions. Median peak force errors were 4.787 and 5.795 meV/Å.
These differences are much larger than the numerical errors above. They
do not justify fitting an energy offset to the validation panels.

### Mixing labels across an expanded set of pairs

Combining these panels with the 2,366 restricted singlets below gives
3,504 structures in 3,161 composition, charge and spin groups. Of these,
239 groups contain at least two structures. We tested all 626 pairs,
giving each pair equal weight. The 374 additional pairs are charged.
Of these, 133 connect a new ion to an earlier geometry and 241 link two
new ions. The table compares total energy gaps with published gaps.

| Method | Members recalculated | Comparisons | Mean absolute error, meV | Maximum, meV | Reversals |
|---|---|---:|---:|---:|---:|
| FP64 | Both | 626 | 0.93534 | 6.45671 | 0 |
| FP64 | One | 1,252 | 10.94734 | 23.21765 | 5 |
| Lime842 | Both | 626 | 0.93516 | 6.45072 | 0 |
| Lime842 | One | 1,252 | 10.96119 | 23.20936 | 5 |

Recomputing both members preserved all orderings. The two solvers'
recomputed gaps differed by at most 0.02915 meV. Replacing just one
member reversed the same five orderings with both solvers. Two of the
five are new, with absolute published gaps of 2.478 and 18.964 meV.
There were no asymmetric ties. Comparisons sharing a structure are
dependent. For a pair that crosses the label boundary, recompute both
members with the same method.

For reproduction, use [the label comparison](README.md#agreement-with-published-omol25-labels)
and [mixed_labels.py](mixed_labels.py) on the combined records.
The accelerated predictions used Lime847, New846 and Lime844 with
the same engine. The ordered geometry files have SHA-256 digests
`7ae3a5346a12c3b97cd80bd66f9e554e154002b55ca682007cc25a35af10f031` (neutral)
and `062b5ebab2204fc88214605454a8b464e5cb100c3abf087e5b0d0dad5e0cd19a` (charged).

## What happens when only one structure has a new label?

**Three energy orderings reversed when we combined sources.** A single
method can give consistent energy differences even when combining its
absolute energies with those from a different method changes the ordering.
For example, adding 10 meV to both energies leaves the gap unchanged.
Adding it only to the lower energy of a 3 meV pair reverses the order.

We reused 2,366 restricted singlet structures from the training panels
below. Among 2,162 composition and charge groups, 180 contained multiple
structures, all from the 384-structure paired panel. We checked all 252
possible pairs in those groups, including 60 additional combinations
beyond the 192 originally selected. Each published pair was the reference.
We first recalculated both members with the required FP64 method. We then
replaced one label at a time, giving two comparisons for each pair.

| Recalculated with FP64 | Comparisons | Mean absolute gap error (meV) | Maximum (meV) | Reversed order |
|---|---:|---:|---:|---:|
| Both structures | 252 | 0.90946 | 6.45671 | 0 |
| One structure | 504 | 9.89783 | 23.21765 | 3 |

The three reversals involved distinct pairs with absolute published
gaps of 2.461, 2.991 and 6.304 meV. All three also reversed in the
same direction with the accelerated solver in trial Mix762. No comparison
introduced or removed a tie. Errors here are for the entire energy gap.
A pair can share a composition without representing two conformations
of the same molecule. These comparisons share observations, so 3/504
is specific to this sample.

Keep the label source with each structure. For relative energies that
cross the source boundary, recalculate both members with one method
before using a small difference. The [mixing check](mixed_labels.py)
uses raw training labels and ASE 2014 units. The ordered geometry-only
input has SHA-256
`d2b0f69fbdb8a01b064285dec3aacce4e4f6a0b230f4202de131350baf82ccf3`.

## Independent pairs from 384 neutral singlets

The fixed-grid solver reproduced the FP64 controls on all 384 frames.
**No frame met both absolute limits against the published labels** with
either solver. The energy ordering nevertheless agreed with the stored
labels in all 192 pairs. This ordering result cannot establish agreement
of individual energies or gradients.

We selected disjoint pairs from training geometries without using energies
or forces. Each pair shares a composition, charge and multiplicity. The 180
composition keys, all frame IDs and all sets of nuclear positions were new
relative to the earlier panels. The eligible pool contained only neutral
singlets. For 64 pairs we could match the element-labelled graphs obtained
by joining atoms within 1.25 times the sum of their covalent radii. Of
these, 62 preserved atom order and 45 admitted a common mapping at 1.15,
1.25 and 1.35 times that sum. Geometric connectivity is a proxy. The
other 128 pairs may describe different bonding patterns.

| FP64 vs published | Compared | Energy passes | Force passes | Both pass | Energy conflicts | Force conflicts | Either conflict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier panels | 2,924 | 12 | 1,414 | 4 | 2,614 | 207 | 2,635 |
| New paired set | 384 | 0 | 215 | 0 | 350 | 5 | 350 |
| **Total** | **3,308** | **12** | **1,629** | **4** | **2,964** | **212** | **2,985** |

The accelerated run used the staged Dock530 build. The largest
differences from the fixed-grid FP64 results were 0.001949 meV/atom
and 1.693 meV/Å. The largest differences between FP64 and the published
labels were 1.070 meV/atom and 14.758 meV/Å. The comparisons below use
absolute errors in **total energy differences** in meV per pair, without
subtracting any fitted offsets. Each pair contributes once. The 64 graph
matches form a subset of the 192 pairs.

| Comparison | Pairs | Mean absolute gap error (meV) | Maximum gap error (meV) | Reversed order |
|---|---:|---:|---:|---:|
| Accelerated vs FP64 | 192 | 0.00360 | 0.02912 | 0 |
| FP64 vs published | 192 | 0.98419 | 6.45671 | 0 |
| Accelerated vs published | 192 | 0.98330 | 6.45076 | 0 |
| Accelerated vs FP64, graph matches | 64 | 0.00172 | 0.01133 | 0 |
| FP64 vs published, graph matches | 64 | 0.53861 | 2.38715 | 0 |
| Accelerated vs published, graph matches | 64 | 0.53872 | 2.39388 | 0 |

The smallest absolute published gap was 2.46147 meV. No pair was tied.
The solver comparison uses the certification conversion constants.
Comparisons with published values use ASE 2014 units. The ordered input
SHA-256 is `1631b93a1d48b68a24f85f2bf0dbb183a7fd4ea342df7a54eacde35ff770831e`.
The pair manifest SHA-256 is
`e22ba22a13d4629660dd56590c4eb75e9d693e57a39202f6629ca192d43fc464`.
PBS job 9264314 used log prefix
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1z` with
`jk0_Pairs534` and four independent FP64 batches
`jka_Ref534` through `jkd_Ref534`.

## Independent fixed-grid check on 768 further singlets

The second set contains 660 neutral molecules, 72 cations and 36 anions.
All are training geometries. We froze 192 inputs per memory class and
ran the accelerated solver before scoring the FP64 references. Selection
used no energies or forces. Each composition, charge and multiplicity
combination is unique within the set and absent from the 2,156 earlier
structures. IDs and sets of nuclear positions are also disjoint.

| Comparison on the second set | Both pass | Median absolute energy error (meV/atom) | Maximum energy error (meV/atom) | Median largest force error (meV/Å) | Maximum force error (meV/Å) |
|---|---:|---:|---:|---:|---:|
| Cairn486 vs FP64 | 768/768 | 0.000537 | 0.004447 | 0.583 | 4.210 |
| FP64 vs published labels | 0/768 | 0.415940 | 1.985788 | 5.211 | 86.710 |
| Cairn486 vs published labels | 0/768 | 0.416012 | 1.986956 | 5.210 | 86.726 |

We used the original certification units to compare solvers and ASE 2014
for the direct label comparison. Both calculations converged on every
input. Only one accelerated frame had a force deviation greater than
3 meV/Å against FP64. Its largest component differed by 4.210 meV/Å.
It was retained in every statistic.

| FP64 vs published | Compared | Energy passes | Force passes | Both pass | Energy conflicts | Force conflicts | Either conflict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier panels and first set | 2,156 | 10 | 1,060 | 4 | 1,895 | 166 | 1,910 |
| Second set | 768 | 2 | 354 | 0 | 719 | 41 | 725 |
| **Total** | **2,924** | **12** | **1,414** | **4** | **2,614** | **207** | **2,635** |

Here a conflict means that the distance between the two references is
at least the sum of the two allowed errors after converting both to
the same units. No prediction can satisfy both strict inequalities in
that case. Other structures can still fail the direct comparison.

The ordered input SHA-256 is
`aec4339f7445c3b7b3186a79c9c2792eacb28c7247292a3757bbbde140e86b5f`.
The log prefix is
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1z`. Use
`ibr_Unseen486`, with FP64 blocks `ja_Ref465` through `jh_Ref465`.
The separate `ch0_Proof465` predictions on the same geometries passed
768/768 against those controls. Each geometry contributes once to
the counts above.

## Fixed-grid check on 768 new singlets

We selected 768 more training geometries before reading their labels. They
include 621 neutral molecules, 77 cations and 70 anions. The four memory
classes each contain 192 molecules. All 768 have different combinations
of elemental composition, charge and multiplicity. None of those combinations
or IDs appears in the earlier nine panels. We also excluded repeated sets of
nuclear positions. This sample tests the absolute limits. It adds no pairs
to the relative-energy comparison.

The restricted FP64 controls converged on all 768 with the original
functional, basis, auxiliary basis and fixed grids. We used the ASE 2014
units for the stored labels. Individual columns count structures, including
those that failed the other check. A conflict means the two permitted
intervals do not overlap for the energy or for at least one force component.

| FP64 vs published | Compared | Energy passes | Force passes | Both pass | Energy conflicts | Force conflicts | Either conflict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier nine panels | 1,388 | 5 | 699 | 2 | 1,183 | 137 | 1,195 |
| Additional singlets | 768 | 5 | 361 | 2 | 712 | 29 | 715 |
| **Total** | **2,156** | **10** | **1,060** | **4** | **1,895** | **166** | **1,910** |

On the new panel, the median absolute energy discrepancy was 0.4133 meV/atom.
The median largest force discrepancy was 5.109 meV/Å. The median magnitude
of the net force was 4.173 meV/Å for the fixed-grid controls and
0.000115 meV/Å in the published data.

The first accelerated pass failed one force check against FP64. A second
solver version and a different packing schedule reproduced the miss.
For this 28-atom structure, the restricted density had changed substantially
since the VV10 potential was built. Tightening the SCF stopping thresholds
alone exhausted the 40-cycle budget. Recomputing the VV10 potential near
convergence reduced the error from 17.98 to 1.37 meV/Å in a diagnostic run.

A subsequent run checked motion of the occupied subspace and refreshed
VV10 when needed. It passed 768/768 against FP64, with maximum errors of
0.009473 meV/atom and 2.424 meV/Å. Only two accelerated results met both
limits against the published labels. This panel is now development evidence
because its failure informed the refresh check. All counts include the
original difficult geometry. No published energy or force enters the solver.

The SHA-256 of the ordered geometry-only JSONL is
`4b134f16f2e08bc0dd93ecf088f099129b6ec1a2ad9e584cc6f8227cf6e43cd1`.
Aurora logs share the prefix
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm`. The eight FP64 batches
are `0a_HoldRef` through `0h_HoldRef`. The original runs are `1_HoldAuto`
and `1z0_Seal409`. The replay is `1zbbcz0_HoldDrift460`. Compare the
geometry fingerprints before joining shuffled predictions by ID.

### Two open-shell starting protocols

The earlier nine panels include 107 higher-multiplicity geometries with
at least one partner of the same composition, charge and multiplicity.
We repeated all 107 independent unrestricted FP64 solves from two initial
densities. Both protocols used the same level 3 and level 1 grids, a
1e-10 integral cutoff, 1e-9 energy and 1e-6 orbital-gradient tolerances
and a budget of 165 cycles. MINAO used eight DIIS vectors and no level
shift. The atomic guess used 18 vectors and a 0.2 Hartree shift.

MINAO converged on 103 geometries and the atomic protocol on 97.
Both converged on 94, but for eight of those the two results differed
by at least 0.15 meV/atom **and** 5 meV/Å. Neither converged on one
geometry. Selecting the lower converged energy produced 83 usable
pairs out of the original 84. All 21 earlier relative-energy misses
at 0.5 meV/atom remained, and six additional pairs missed. We rejected
this rule. The controls and counts in the nine-panel comparison below
are unchanged.

The two 107-record runs are `0fz00_UKS363` and `0fz10_UKS363` under
the same log prefix. The attempts include all failures.

## Expanded comparison with published labels

We kept the original six-panel results below and extended the comparison
in two ways. First, independent orbital rotations found lower solutions
for two unrestricted singlets. We replaced their original controls for
this comparison. Second, we added three disjoint panels of restricted
singlets from the training split. We chose each panel from the geometries
before comparing with the published labels. The three extra panels include
only elements with atomic number at most 18 and use fixed integration
grids for forces. The test split remained sealed.

| FP64 panel | Converged | Energy passes | Force passes | Both pass | Energy conflicts | Force conflicts | Either conflict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Six earlier panels with two lower solutions | 942/942 | 2 | 477 | 0 | 778 | 116 | 786 |
| Additional charged structures | 110/110 | 3 | 37 | 2 | 97 | 12 | 99 |
| First neutral panel | 144/144 | 0 | 71 | 0 | 133 | 5 | 134 |
| Second neutral panel | 192/192 | 0 | 114 | 0 | 175 | 4 | 176 |
| **Total** | **1,388/1,388** | **5** | **699** | **2** | **1,183** | **137** | **1,195** |

Across these nine panels the median absolute energy difference was
0.4082 meV/atom. The median largest Cartesian force difference was
4.988 meV/Å. The median magnitude of the net force was
2.742 meV/Å on the fixed grids and 0.0000891 meV/Å in the published
data. All counts compare the two references directly. These panels
deliberately emphasize difficult cases and do not estimate the fraction
of the entire dataset that would pass.

For the extra panels, we ranked distinct inputs within strata by a
hash of composition, charge and multiplicity. The charged panel used
charge sign, charge magnitude and basis size. Each neutral panel used five ranges of orbital basis
size. The first had 36, 36, 36, 24 and 12 structures, with upper bounds
of 384, 640, 960, 1,280 and 1,664 functions. The second excluded the
compositions already selected and had 36, 36, 48, 36 and 36 structures,
with upper bounds of 384, 640, 856, 1,060 and 1,536 functions. Both
used at most 3,500 auxiliary functions. We confirmed that the ordered
atom and coordinate sequences were distinct on all 1,388 inputs.
The SHA-256 of the nine geometry-only JSONL files concatenated
in table order, with the original six ordered as below, is
`0c74446779f912cdce7a7e8df2a0dbe62e7e95e29d792cbe3c43e0293b1e9920`.

PBS 9258105 ran all three additional FP64 panels with the prefix
`022mja9z00fj1d807lk638qf`.

| Log suffix | Geometry-only SHA-256 |
|---|---|
| `315o0_Ref` | `3f8f16bff22b2271a77bca4ac880641af91b860b4f738bc76119eec106497ce3` |
| `33a_NeuRef` | `c873df2deeb7bdc4026ac2a9b70e8d5e91bda78a477aabdf05f8bc512d8baacd` |
| `33z0_NewRef` | `5fad4ca4780c7ea136765f9c072abf3a542833246a358345e6b7429bffb13f6b` |

### Relative energy and component errors

We grouped the same nine panels by atomic composition, charge and
multiplicity. Every distinct pair in a group contributed the absolute
difference of the two signed energy errors per atom. A group of size
three contributed three pairs. Each Cartesian force component
contributed one absolute error, including for unpaired geometries.
Singlets include both restricted and unrestricted calculations.

| Subset | Structures | Groups with pairs | Pairs | Energy MAE | Largest error | Pairs ≥ 0.5 | Force components | Force MAE | Force p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1,388 | 227 | 1,201 | 0.20460 | 65.46948 | 21 | 87,393 | 4.49507 | 40.90171 |
| Singlets | 1,137 | 180 | 1,117 | 0.05310 | 0.29045 | 0 | 74,034 | 1.61002 | 6.26849 |
| Higher multiplicities | 251 | 47 | 84 | 2.21921 | 65.46948 | 21 | 13,359 | 20.48369 | 432.21576 |

Energy errors are in meV/atom and force errors in meV/Å. All 21 pairs at
or above 0.5 meV/atom involved higher multiplicities. Together those pairs
contained 28 distinct structures. Excluding the 139 singlet pairs that mixed
restricted and unrestricted treatments left the same 21 misses. The singlet
averages can conceal large absolute offsets. Only two singlets met both
per-geometry limits against published values.

To repeat this check, use the nine label files and their corresponding
FP64 controls. The scorer joins by ID, validates the geometry fingerprint,
and includes unconverged records in the attempted counts. It returns a
nonzero status if any record fails the absolute test.

```bash
python benchmarks/omol25/labels.py audit --labels labels/*.jsonl --control controls/*.jsonl
```


### Independent checks of the two singlet solutions

The [sixth checkpoint](RESULTS.md#broader-tests-beyond-the-six-reference-systems)
reached lower energies than the initial FP64 calculations on two anions
in the 48-input panel. We used the MINAO start in
`stability.py` with `--restarts 2 --forces` on a CPU running PySCF
2.14.0 and Libxc 7.0.0. We supplied only
the geometry, charge and spin information. At each unstable solution,
both signs of the proposed rotation lowered the full energy at both
step sizes. The last solution passed the internal stability test.

| Line in 48-input file | Atoms | SCF cycles per CPU attempt | Final ⟨S²⟩ | Energy decrease from initial PVC control, meV/atom | Max force difference from lower PVC control, meV/Å | Max force difference from accelerated PVC, meV/Å |
|---|---:|---|---:|---:|---:|---:|
| 17, Au and Se | 17 | 80, 50, 34 | 0.92370 | 14.1015 | 0.0051 | 0.1131 |
| 35, Sc | 21 | 39, 27 | 0.44853 | 3.3106 | 0.0233 | 0.1198 |

Force differences in this table are rounded up. Both final CPU
energies agreed with the lower PVC controls and the accelerated results
to within 0.0002 meV/atom. The initial and lower controls differed in
forces by over 1,350 meV/Å on each input. This evidence supports the
lower solutions. It does not prove a global minimum. Neither solution
met both absolute limits against the stored labels.

A second CPU calculation for the scandium complex started from
atomic densities. Its initial state was also unstable. After a restart
it reached the same stable solution within 3e-12 hartree, with a
maximum force difference of 0.0019 meV/Å from the MINAO calculation.

### Four unrestricted singlets with lower solutions

We used [spin_restart.py](README.md#checking-a-second-uks-solution-on-pvc)
on four training geometries to check the influence of the SCF solution.
These are separate diagnostics. The counts above and the controls used
to score the accelerated solver remain unchanged. Inputs contained no
energies or forces. PBS 9260797 ran the 12 FP64 calculations under
`022mja9z00fj1d807lk638qf343zjl9449z3n37_Check276`.

We used MINAO with rotations of +0.2 and −0.2 radians and the atomic
guess with +0.2 radians. All three starts for each input finished
within 1.4 × 10⁻¹¹ hartree and 0.018 meV/Å of each other. On the
tungsten input the atomic start already reached the lower solution.
The table reports the positive MINAO run. Line numbers start at one.
The energy decrease uses the original FP64 control. The last two
columns compare the lower solution with the published label.

| Panel and line | Element | Final ⟨S²⟩ | Decrease, mHa | Signed energy error, meV/atom | Max force error, meV/Å |
|---|---|---:|---:|---:|---:|
| Pairwise 18 | Zr | 1.02907 | 22.0882 | −18.20216 | 3659.27 |
| Pairwise 15 | Zr | 1.02404 | 40.2289 | −33.59624 | 3556.40 |
| Second stratified 53 | W | 0.47054 | 1.3119 | +0.68225 | 4.56 |
| Second stratified 70 | Ti | 0.87390 | 11.3782 | −5.62212 | 1505.63 |

All four lower solutions still fail the energy tolerance. Only the
tungsten case meets the force tolerance. Repeated convergence establishes
neither a ground state nor the state used for a published calculation.

An independent [CPU stability check](stability.py) on the 29-atom
tungsten structure used PySCF 2.14.0 and Libxc 7.0.0. The atomic start
converged in 44 cycles with ⟨S²⟩ below 10⁻⁹. The internal UKS stability
test found an instability. Restarting along that direction converged
in 32 cycles to an internally stable solution with ⟨S²⟩ of 0.47053.
Its energy and forces agreed with all three lower FP64 GPU solutions
within 0.000120 meV/atom and 0.0121 meV/Å. This verifies the lower
solution across implementations. It still misses the published energy.

The same CPU test on the 32-atom zirconium complex in Pairwise 15
started from atomic densities. After 42 cycles, ⟨S²⟩ was below
10⁻⁹. The internal stability check found a downhill direction.
Evaluating the full UKS energy at positive and negative steps of
0.25 and 0.125 along that path confirmed a decrease at all four
points. Restarting along the mode converged in 35 more cycles at
an energy 40.22891 millihartree lower, with ⟨S²⟩ of 1.02404.

The second state passed the internal stability check. Separate rotations
of the frontier orbitals in each spin channel raised its energy in both
directions. For both stationary states, all three GPU calculations agreed
with their CPU counterparts within 0.000097 meV/atom and 0.0065 meV/Å.
The force change between the two CPU states reached 3,554 meV/Å.
The lower solution still disagrees with the published label. We kept the
original controls and acceptance counts.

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

## Relaxing the density changes the force comparison

We followed the frozen-density test on the same 16 inputs with a
self-consistent CPU calculation. We used def2-universal-jfit for J
and direct full-range and long-range exchange. This changes the
specified fit and does not implement COSX. It is a diagnostic only.
The orbital basis, functional, charge, multiplicity, ECPs and grid
levels stayed the same. Each row reports agreement with the stored
labels using the ASE 2014 unit conversion.

| Self-consistent calculation | Energy passes | Joint passes, fixed grid | Joint passes, grid response | Median absolute energy difference, meV/atom | Median peak force difference with grid response, meV/Å |
|---|---:|---:|---:|---:|---:|
| Required JK fit, after independent state checks | 0/16 | 0/16 | 0/16 | 0.42086 | 4.994 |
| J fit and direct K, first attempt | 15/16 | 12/16 | 13/16 | 0.01653 | 2.135 |
| J fit and direct K, after one additional start | 16/16 | 13/16 | 14/16 | 0.01498 | 1.901 |

All three rows use a self-consistent energy and its corresponding
analytical gradient including the auxiliary-basis response. A joint
pass requires both strict limits on the same calculation. The two
gradient columns use different conventions for the quadrature. For
the first direct-exchange attempt, the input on line 138 of the
148-geometry panel reached a higher stationary point. Its absolute
energy and peak force differences were 14.85 meV/atom and 2,518 meV/Å.
Starting from the independently optimized UKS solution lowered the
energy from −303.703035369 to −303.711226295 hartree. The two errors
fell to 0.00711 meV/atom and 1.704 meV/Å with grid response. We retained
both attempts. No stored label entered the SCF or the state selection.

After that restart the worst energy error was 0.13512 meV/atom.
The two remaining grid-response force failures were 5.272 and
14.579 meV/Å. These results motivate a separate validation of the
reference recipe. They give no basis for substituting a new fit in
the accelerated evaluator or combining the two sets of labels.

## Checking effective core potentials in the CPU grid derivative

On two mercury-containing structures the default CPU PySCF 2.14.0
Becke derivative and the energy quadrature indexed the atomic radius
table differently. The derivative used the ionic charge of 20, while
the energy used the atomic number of 80. At fixed density, the
uncanceled net force came from the nonlocal grid response. We used
the element radii on private copies of the CPU derivative grids. The
force comparisons above include this correction. The SYCL response
and energy paths already use the same element radii. Fixed-grid
derivatives do not use the response code.

The following table compares the required JK fit on CPU with the
sixth PVC checkpoint with grid response enabled. Each finite difference
used the energy evaluated on the corresponding platform. The CPU used
a normalized direction and central differences at ±0.0002 bohr.
The PVC test used two independent center solves and the two step
sizes from `gate0.py` along a geometry-derived direction.

| Line in the 148-input file | CPU–PVC max force difference before, meV/Å | After, meV/Å | CPU derivative error, Ha/bohr | PVC derivative error, Ha/bohr |
|---:|---:|---:|---:|---:|
| 63 | 5.054 | 0.02890 | 1.11e−9 | 3.02e−7 |
| 64 | 4.336 | 0.01160 | 6.14e−9 | 4.55e−8 |

The largest absolute difference between the energy and response grid
weights dropped from 62.52 to below 7e−13 across both levels and
both geometries. The PVC records are in
`022mja9z00fj1d807lk638qeo0_Hg` on PBS 9258104.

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
