# Aurora PVC measurements

These results use one Aurora node with twelve PVC tiles. The [benchmark
guide](README.md) gives the fixtures, acceptance criteria and timing
boundaries. All times below are seconds. A tile rate multiplied by twelve
is a projection unless all twelve tiles were timed together.

**Scope of validation.** These speed measurements use the project's
PySCF reference. A separate [comparison with stored OMol25 labels](#comparison-with-stored-omol25-labels)
found discrepancies even in the tight FP64 control. Treat the PVC results
as numerical benchmarks. They do not certify a direct dataset extension.

## Starting point

The enzyme fixture is `haloalkane-dehalogenase/c0-w000-002500.npz`. Its
stored QM charge is −2, with spin zero, 576 electrons, 3,384 orbital basis
functions, 6,883 auxiliary functions and 6,393 MM sites. The original
certification worker reads the charge from the bundle. The benchmarks do
the same. Setting the charge to zero would change this comparison.

The certified revision was `2f7156f7`. Its original 136-atom cold run took
159.40 s with 14 SCF cycles. The original 12-tile wall time was 198.22 s
(217.9 frames per node-hour) and the mean evaluator time was 173.91 s
(248.4 normalized frames per node-hour). The original logs contain
per-tile totals and cycle counts, with no per-cycle breakdown.

| 136-atom control | Cold one tile | 12-tile wall | Mean evaluation | SCF cycles on 12 tiles |
|---|---:|---:|---:|---:|
| Certified | 159.40 | 198.22 | 173.91 | 13–19 |
| Independent rebuild | 152.91 | 197.18 | 168.74 | 12–18 |

For the original run, the cycle counts in tile order were
15, 15, 14, 14, 16, 14, 16, 16, 14, 15, 13 and 19. A new instrumented
12-tile trace reproduced the spread in stopping times with 13–16 cycles.
At cycle 13, energy changes ranged from −129 to +108 microhartree.
Several workers reached an orbital gradient below 0.002 before the
absolute energy change fell below 50 microhartree. For instance, the
slowest worker passed the gradient check by cycle 14 and needed two more
steps to pass the energy check. The canonical overlap solve removed 21
directions and retained 3,363. The trace establishes sensitivity to the
stopping criteria. It cannot identify the cause of each extra step in the
earlier 19-cycle run.

### Exclusive time in the baseline evaluator

A separate synchronized run of the original source took 164.069315 s
with 14 cycles. Nested measurements counted each interval once. The
52 exclusive timers covered 164.069266 s, leaving 0.000049 s between
timers. The profile uses the original installed libraries. The independent
rebuild above measures end-to-end performance without instrumentation.

| Work | Exclusive seconds |
|---|---:|
| Exchange contractions and density factors | 41.030 |
| Coulomb contractions, solve and screening | 22.578 |
| Semilocal and VV10 integration, grid setup and indexing | 18.959 |
| Three-center build, basis transforms, whitening and packing | 18.504 |
| Overlap and Fock diagonalization | 15.058 |
| Rys derivative kernels, including embedding work | 12.156 |
| Other Coulomb and exchange gradient work | 9.528 |
| Occupied density-fitting tensors for the gradient | 8.659 |
| Integral preparation and two-center integrals | 7.179 |
| Semilocal and VV10 gradients | 7.159 |
| Core Hamiltonian and remaining embedding work | 1.815 |
| DIIS, occupations, density and Fock updates | 0.735 |
| Initialization, energy evaluation and remaining calls | 0.708 |

The inclusive exchange timer was 60.889 s and included a 19.859 s
density-fitting build. Counting both as separate costs would overstate
the opportunity. Five calls to prepare the integral data took 6.840 s.
DIIS itself took 0.503 s. The QM gradient included 5.168 s in a call for
MM integrals, so the separate MM timer alone understates embedding work.

### Smaller fixtures

On the second call in a single-worker baseline profile, the 21-atom
fixture took 3.785 s. Semilocal integration took 0.790 s, and repeated
integral setup took 0.673 s. On the 42-atom fixture the same two costs
were 1.446 s and 0.865 s out of 6.880 s. On 63 atoms, integration took
3.991 s out of 16.514 s, with another 2.200 s for the two Coulomb
contractions. These diagnostic runs used synchronization at nested
boundaries. The packed benchmarks measure throughput separately.

The supplied 63-atom packing fixture includes an H–O separation of about
0.212 Å. Its large gradient exposed force errors in the original defaults
even when the energy passed. Keep the original coordinates and check
every force component against a tight FP64 reference.

The control measurements are in `022i_CleanB` and `022j_CleanS`.
The trace and exclusive profiles are in `001_trace` and `003b_profile`
under `astra_20261223_2059/logs` in the Aurora campaign directory.

## Validated PVC checkpoint

On December 24, 2026, one Aurora node ran the molecular evaluator with the
owner's changes through `12c62db6`. The campaign recorded `f9839791` as
`O23`. Its compiled sources match the clean 14-library build `CleanB22`.
The only `GPU4PYSCF_*` setting selected the SYCL backend. No SCF data or
molecular integrals were shared between independent evaluations.

| Enzyme metric | Certified | Checkpoint | Throughput gain |
|---|---:|---:|---:|
| One tile, cold evaluation | 159.40 s | 57.77 s | 2.76× |
| Twelve tiles, independent cold processes | 198.22 s | 72.00 s | 2.75× |
| Mean of twelve evaluations | 173.91 s | 63.80 s | 2.73× |

The 12 processes delivered 600.0 frames per node-hour. All took 13 SCF
cycles. Individual evaluator times ranged from 62.19 to 65.27 seconds.
The mean consisted of 50.50 s for SCF, 12.31 s for the QM gradient,
0.05 s for the MM gradient and 0.94 s for setup. The cold one-tile
evaluation spent 45.25, 11.55 and 0.05 s in those three phases. Its
normalized rate of 747.8 frames per node-hour assumes perfect scaling.

For a separate sustained run, each worker evaluated four independent
frames. Timing started at the first molecule construction after all
processes were ready, including the first cold evaluation on every tile.
The last evaluation finished after 247.576 s. All 48 frames passed,
delivering **697.97 frames per node-hour**. Of these, 41 took 13 cycles
and seven took 14. Maximum errors were 0.01349 meV per QM atom,
1.433 meV/Å on QM atoms and 0.268 meV/Å on MM sites. Process startup
is outside this window. Use the independent cold-process benchmark
above for a like-for-like comparison with the certified 198.22 s.

### Packed frames

All 12 tiles ran together. Each worker performed one checked warmup
before joining the timing barrier. All 792 evaluations passed, including
the 144 warmups, with no out-of-memory errors in these configurations.

| Atoms | Workers per tile | Timed frames | Wall, s | Certified per tile-h | Measured per tile-h | Measured per node-h | Gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 | 31.31 | 900.6 | 3,449.0 | 41,388 | 3.83× |
| 42 | 4 | 192 | 47.87 | 401.1 | 1,203.3 | 14,439 | 3.00× |
| 63 | 2 | 96 | 81.29 | 167.2 | 354.3 | 4,252 | 2.12× |

The three fixtures took 9, 10 and 15 cycles respectively. Across the
packed runs, the absolute errors stayed below 0.0044 meV per atom and
1.23 meV/Å per force component. These rates are for repeated fresh
evaluations of each fixture. A production distribution of elements,
charges, spins and geometries will have different timings and memory use.

### Counterfactuals at fixed QM geometry

Each tile ran a six-environment batch, starting with native charges. All
72 results passed against independently converged FP64 calculations with
live VV10. The 60 additional environments averaged 36.65 s for SCF and
both gradients, or 36.70 s including evaluator setup. The slowest took
45.42 s. The maximum errors for these charge changes were 0.01491 meV
per atom, 4.234 meV/Å on QM sites and 0.483 meV/Å on MM sites.

| Charge variant | Mean evaluator, s | Maximum evaluator, s |
|---|---:|---:|
| Half strength | 40.78 | 42.10 |
| Vacuum | 43.96 | 45.42 |
| Random charge changes | 39.09 | 40.17 |
| Local charge redistribution | 33.53 | 35.24 |
| Remote quadrupole | 26.12 | 26.79 |

### Acceptance checks

The seven core test files passed all 69 collected tests, including the
original 68. The additional SYCL and batch suites passed 42 tests.
All 10 FP64 parity comparisons passed, covering each of the five
small systems in both int16 and float32 storage. All 12 enzyme tiles
passed the independent certification worker. These tests measure error
against the project's own FP64 reference. Agreement with published ORCA
labels requires a separate [dataset audit](README.md). The largest
certification errors were as follows.

| Fixture | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|
| Acetate | 0.003348 | 1.5436 |
| Iodomethane | 0.057139 | 1.2197 |
| Hexaaquamagnesium | 0.012141 | 0.2781 |
| Zinc complex | 0.017872 | 0.8584 |
| High-spin hexaaquairon | 0.003617 | 0.0742 |
| Enzyme, 12 workers | 0.011249 | 1.2235 |

The checkpoint logs share the prefix `022mja9z00fb`. The suffixes are
`a_O23gate`, `b_O23single`, `c_O23cert`, `d_O23P21`, `e_O23P42`,
`f_O23P63`, `g_O23CF` and `h_O23Sust`. The machine ran PBS job 9256098.

## Second PVC checkpoint

The second build used the same fixtures, thread allocation and timing
boundaries. It used conservative full-Coulomb bounds for screening the
range-separated exchange integrals and their derivatives. The FP64
Coulomb calculation retained its independent screening. Coarse-grid
exchange updates stop before the final fine-grid energies and gradients.

| Enzyme metric | Certified, s | First build, s | Second build, s | Gain over certified |
|---|---:|---:|---:|---:|
| One tile, cold evaluation | 159.40 | 57.77 | 49.43 | 3.22× |
| Twelve cold processes, wall | 198.22 | 72.00 | 63.15 | 3.14× |
| Mean of twelve evaluations | 173.91 | 63.80 | 55.53 | 3.13× |

The single evaluation used 37.72 s for SCF, 10.87 s for the QM gradient
and 0.05 s for the MM gradient. The corresponding means on the full node
were 43.01 s, 11.67 s and 0.05 s. The 12 cold processes delivered
**684.04 frames per node-hour**. Ten tiles needed 12 cycles and two
needed 13. Evaluator times ranged from 54.15 to 58.91 s.

The sustained run finished 48 frames in 217.908 s, or **793.00 frames
per node-hour**. This improves on the first build by 13.6% using the
same timing window, including all cold frames and excluding interpreter
startup. The mean evaluation took 52.62 s. All 48 passed, with 36 at
12 cycles and 12 at 13 cycles. The largest differences were 0.01603
meV/atom, 2.490 meV/Å on QM atoms and 0.251 meV/Å on MM sites.

| Atoms | Workers per tile | Timed / checked | Wall, s | Per tile-h | Per node-h | Gain over certified |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 30.17 | 3,579.7 | 42,956 | 3.97× |
| 42 | 4 | 192 / 240 | 44.51 | 1,294.1 | 15,529 | 3.23× |
| 63 | 2 | 96 / 120 | 75.12 | 383.4 | 4,601 | 2.29× |

All 792 packed evaluations passed, including 144 warmups, with zero
out-of-memory errors. The maxima were 0.00298 meV/atom and 1.228 meV/Å.
On the 24 displaced enzyme structures, all workers converged in 12 or
13 cycles. The maximum differences were 0.01082 meV/atom, 2.744 meV/Å
on QM sites and 0.488 meV/Å on MM sites.

With fixed QM geometry, the 12 native frames and all 60 charge
counterfactuals passed. The 60 additional environments averaged 29.62 s
for SCF plus both gradients, or 29.67 s with setup. The longest SCF
plus gradients took 40.28 s. The mean total times were 33.17 s for half
charges, 37.01 s for vacuum, 33.03 s for random charge changes, 25.85 s
for local charge redistribution and 19.31 s for the remote quadrupole.
The maximum errors across the batch were 0.01391 meV/atom, 3.508 meV/Å on
QM sites and 0.415 meV/Å on MM sites.

### Numerical checks for the second build

The seven core test files passed all 69 tests. The additional SYCL and
batch suites passed 49 tests. The table gives the maximum error over both
storage modes for each small molecule (10/10 passes) and over the 12
enzyme workers (12/12 passes).

| System | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|
| Acetate | 0.003214 | 1.5668 |
| Iodomethane | 0.055178 | 1.2327 |
| Hexaaquamagnesium | 0.013652 | 0.2549 |
| Zinc complex | 0.018400 | 0.8422 |
| High-spin hexaaquairon | 0.003032 | 0.0685 |
| Enzyme | 0.012811 | 2.3686 |

All 60 additional comparisons against independent frozen references
passed at the original geometry and three displacements of each small
molecule, using automatic, int16 and float32 storage. The largest
differences were 0.05717 meV/atom and 2.206 meV/Å.

The second build, `af721b25`, ran on PBS job 9256851. The source snapshot
was `Gamma24` and its 14 libraries were built as `CleanBeta24`. The log
prefix is `022mja9z00fj0z`. The suffixes are `0_GT` for the tests
and parity, `3_GT` and `4_GT` for displaced geometries, and
`5b_Gamma24single`, `5c_Gamma24cert`, `5d_Gamma24P21`, `5e_Gamma24P42`,
`5f_Gamma24P63`, `5g_Gamma24CF`, `5h_Gamma24Sust` and `5i_Gamma24Acc`
for the benchmarks.

## Third PVC checkpoint

The third build uses FP64 exchange for small restricted calculations
with automatic storage. It reuses occupied orbital projections for
gradients and evaluates the spin-dependent functional on the device.
On the counterfactual path, the first iterations can reuse a linear
approximation to the native potential. The convergence test requires
two full fine-grid updates after the last predicted step.

A single cold enzyme calculation took **51.08 s**, including 38.90 s
for SCF and 11.38 s for gradients. The second build was faster on this
one-tile test. Twelve cold processes finished in **62.41 s**, or **692.2
frames per node-hour** (3.18× the certified rate). The mean evaluation
took 56.28 s. Eight tiles needed 12 cycles and four needed 13. These
differences between builds are small relative to cycle-to-cycle variation.

The sustained run finished **48 frames in 216.635 s**, or **797.66
frames per node-hour**, 0.6% above the second build. The mean evaluator
time was 52.86 s. All 48 passed, with 37 at 12 cycles and 11 at 13.
The maximum differences were 0.00648 meV/atom, 2.317 meV/Å on QM atoms
and 0.242 meV/Å on MM sites. This window includes cold evaluations and
excludes interpreter startup.

| Atoms | Workers per tile | Timed / checked | Wall, s | Per tile-h | Per node-h | Gain over certified |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 28.09 | 3,844.8 | 46,138 | 4.27× |
| 42 | 4 | 192 / 240 | 44.54 | 1,293.1 | 15,517 | 3.22× |
| 63 | 2 | 96 / 120 | 74.75 | 385.3 | 4,623 | 2.30× |

All 792 packed evaluations passed, including warmups. The worst errors
were 0.00177 meV/atom and 1.404 meV/Å. There were no HBM allocation
failures. The 21-atom rate increased by 7.4% over the second build.
Both larger sizes were within 1% of their previous rates.

All 12 native environments and 60 counterfactuals passed. The additional
environments averaged **27.16 s** for SCF and both gradients (37.10 s
maximum), down from 29.62 s. With setup, the mean was 27.22 s. The worst
differences across the batch were 0.00679 meV/atom, 3.374 meV/Å on QM
atoms and 0.405 meV/Å on MM sites.

### Numerical checks for the third build

A fresh build of all 14 libraries passed the 69 core tests, 62 additional
tests, 10 small-system comparisons and 12 cold enzyme comparisons.
The following are the maximum absolute errors across both requested
storage types or across the 12 tiles.

| System | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|
| Acetate | 0.005260 | 0.8749 |
| Iodomethane | 0.056868 | 2.3304 |
| Hexaaquamagnesium | 0.008619 | 0.2819 |
| Zinc complex | 0.017030 | 0.8748 |
| High-spin hexaaquairon | 0.001793 | 0.0682 |
| Enzyme | 0.006278 | 2.2272 |

The original geometry and three displacements of each small molecule
also passed in automatic, int16 and float32 storage modes (60/60).
The maximum errors were 0.05687 meV/atom and 2.394 meV/Å.

The third build, `2a07e8b6`, ran on PBS job 9257488. The source snapshot
was `Frost25`, rebuilt as `CleanFrost25`. In the logs, append
`gate`, `single`, `cert`, `P21`, `P42`, `P63`, `CF`, `Sust` and `Acc`
to `022mja9z00fj1d807i{letter}_CleanFrost25` using letters a through i
respectively. The only GPU4PySCF environment setting was backend selection.

## Comparison with stored OMol25 labels

The initial comparison used 48 distinct records from a local validation
subset of the OMol25 training data. It included six records per chemical
stratum, 12 open shells and 22 charged species. Molecules contained 6 to
31 atoms. The sample covered eight strata and does not estimate their
frequencies in the complete dataset. Only geometry, elements, charge
and multiplicity were used to evaluate each molecule. The
[audit procedure](README.md#agreement-with-published-omol25-labels)
uses ASE 2014 constants for the external comparison.

| Calculation | Converged / 48 | Both absolute checks passed / 48 | Median absolute energy error, meV/atom | Median maximum force error, meV/Å |
|---|---:|---:|---:|---:|
| First PVC build | 43 | 0 | 0.4934 | 5.833 |
| Tight FP64 control | 47 | 0 | 0.4924 | 5.868 |

Medians use only converged calculations. In a separate comparison of the
first build directly with FP64, 40 of 43 converged pairs passed both
limits. Different integral approximations, the response of atom-centred
integration grids and convergence to different electronic states all
require attention when comparing with the ORCA data. No fitted energy
offset or electronic state selection based on target labels was used.

### Derivative diagnostic

On four closed-shell examples, the largest grid response component at
each geometry was also checked with central energy differences at
±0.0008 and ±0.0004 Bohr, followed by Richardson extrapolation. Every
point used an independent SCF. With the same tight FP64 control on PVC,
the largest mismatch to the analytical gradient was 0.000187 Ha/Bohr
with fixed grids and 0.000000023 Ha/Bohr with grid response included.
The reference used by the six-system benchmark holds the grids fixed.

The second build's default evaluations gave differences up to
0.00231 Ha/Bohr on those four components. Repeated energies varied by
up to 0.000000518 Ha at identical coordinates. Small displacements
amplify this variation in the finite difference. Passing a force
comparison to the fixed-grid control does not establish energy
conservation to 0.00001 Ha/Bohr, even at a geometry where it passes.
The log suffix is `5hb_FD` under the second build's prefix.
