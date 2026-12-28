# Aurora PVC measurements

These results use one Aurora node with twelve PVC tiles. The [benchmark
guide](README.md) gives the fixtures, acceptance criteria and timing
boundaries. All times below are seconds. A tile rate multiplied by twelve
is a projection unless all twelve tiles were timed together.

**Scope of validation.** These speed measurements use the project's
PySCF reference. A separate [comparison with stored OMol25 labels](#comparison-with-stored-omol25-labels)
found discrepancies even in the tight FP64 control. Treat the PVC results
as numerical benchmarks. They do not certify a direct dataset extension.

## Latest verified performance

The [thirty-third checkpoint](#thirty-third-pvc-checkpoint) used the default
evaluator on all twelve tiles of one Aurora node. The
[component table](#component-times-for-the-thirty-third-build) compares
its synchronized profiles with the original implementation. The
[release verification](#release-verification) repeats the benchmarks
after the Python fixes.

| 136-atom QM/MM | Certified `2f7156f7` | Cypress1053 | Speedup |
|---|---:|---:|---:|
| One cold evaluation | 159.40 s | 22.50 s | 7.08× |
| Wall time for twelve cold evaluations | 198.22 s | 31.667 s | 6.26× |
| Mean evaluation in that run | 173.91 s | 24.748 s | 7.03× |

The cold wall time gives 1,364.21 frames per node-hour.
The sustained test completed 48 frames in 94.195 s including
startup, or 1,834.48 frames per node-hour. At fixed geometry,
the 60 additional charge environments took 12.021 s on average
and at most 16.795 s for SCF and both gradients.

| QM atoms | Original frames per tile-hour | Cypress1053 frames per tile-hour | Cypress1053 frames per node-hour | Speedup |
|---|---:|---:|---:|---:|
| 21 | 900.6 | 6,618.01 | 79,416.08 | 7.35× |
| 42 | 401.1 | 2,246.32 | 26,955.88 | 5.60× |
| 63 | 167.2 | 684.79 | 8,217.52 | 4.10× |

The packed rates use the common wall interval after warmup. All 792
evaluations passed verification, including 144 warmups. For estimates
on diverse geometries, see the [2,366-frame training panel](#subpanels-on-the-mixed-training-workload).
The [benchmark guide](README.md) explains how to measure a new workload.

## Release verification

The release check on 28 December 2026 used the solver in `ef1b0da5`
and the same native libraries as Cypress1053. It passed all 269 SYCL
tests, ten parity cases and twelve simultaneous enzyme evaluations.
Separate checks exercised the 512-dimensional generalized eigensolver,
a two-tile spin-unrestricted gradient against the CPU result and four
periodic QM/MM tests.

The 136-atom enzyme took 22.56 s on one tile and 31.936 s for twelve
cold evaluations together. The sustained run delivered 1,840.56 frames
per node-hour over 48 frames. All 72 fixed-geometry calculations passed.
The 60 additional environments averaged 12.043 s for SCF and both
gradients, with a maximum of 16.735 s. All 792 packed evaluations
passed, including warmups. The measured rates after warmup were
79,324, 27,161 and 8,320 frames per node-hour for 21, 42 and 63 atoms
respectively.

The [mixed panel](#mixed-training-workload-on-cypress1053) took
456.904 s from input ingest to process exit, or 18,642 structures per
node-hour. All 2,366 structures passed against their original FP64
controls. The largest errors were 0.009473 meV/atom in energy and
4.42720 meV/Å in force. All 252 energy comparisons retained their
ordering, with a maximum gap error of 0.029180 meV. These runs check
reproducibility. They were timed independently of the earlier runs.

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

## Fourth PVC checkpoint

Build `ebbc619d` uses direct FP64 Coulomb contractions at higher angular
momentum and combines derivative contributions on the same center.
For some diffuse systems the late SCF steps form the exchange action
on occupied orbitals and reuse its projection for the gradient. The
spin-dependent integrator forms the symmetric potential in blocks.
Larger open shells keep their fitting factors in FP32. An explicitly
requested unrestricted singlet starts on the final grid with a temporary
shift unless the caller supplies a guess or a shift.

| Enzyme measurement | Previous build | This build | Certified baseline |
|---|---:|---:|---:|
| One tile, cold, s | 51.08 | 52.24 | 159.40 |
| Twelve cold processes, wall, s | 62.41 | 63.38 | 198.22 |
| Twelve cold processes, mean evaluation, s | 56.28 | 54.46 | 173.91 |
| Cold wall rate, frames per node-hour | 692.2 | 681.6 | 217.9 |
| Sustained wall rate, frames per node-hour | 797.7 | 827.9 | — |

The single evaluation took 13 cycles, with 40.51 s in SCF and 10.92 s
in gradients. The twelve cold processes needed 12 cycles on eight tiles
and 13 on four. The slowest evaluation took 57.09 s. The launcher and
startup costs are included in the cold wall time. Both cold timings
regressed slightly from the third build.

The sustained run completed **48/48 frames in 208.726 s** across twelve
tiles. This window starts with cold evaluations and excludes interpreter
startup. The mean evaluation took 51.15 s. There were 34 evaluations
with 12 cycles and 14 with 13 cycles. The maximum differences were
0.00678 meV/atom, 2.413 meV/Å on QM atoms and 0.244 meV/Å on MM sites.
Throughput increased 3.8% over the previous sustained measurement.

| Atoms | Workers per tile | Timed / checked | Wall, s | Per tile-h | Per node-h | Gain over certified |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 28.13 | 3,839.9 | 46,078 | 4.26× |
| 42 | 4 | 192 / 240 | 44.03 | 1,308.2 | 15,699 | 3.26× |
| 63 | 2 | 96 / 120 | 70.90 | 406.2 | 4,875 | 2.43× |

All 792 packed evaluations passed, including warmups, with no HBM
allocation failures. Maximum errors were 0.00177 meV/atom and
1.741 meV/Å. The 63-atom rate increased 5.4% over the previous build.
These are repeated benchmark fixtures with independent evaluations.
A heterogeneous production workload may have different throughput.

All 12 native environments and 60 additional environments passed.
Incremental SCF and both gradients took **26.38 s on average**, with
a minimum of 17.94 s and a maximum of 35.49 s. Including setup raises
the mean to 26.44 s. Maximum errors were 0.00682 meV/atom, 3.187 meV/Å
on QM atoms and 0.406 meV/Å on MM sites.

### Numerical checks for the fourth build

A fresh build of the 14 libraries passed all 69 core tests and 65
additional tests. The five small systems passed in both storage modes
(10/10), and all cold enzyme calculations passed (12/12). The table
gives maximum absolute errors against the fixed-grid FP64 references.

| System | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|
| Acetate | 0.005260 | 0.8586 |
| Iodomethane | 0.056868 | 2.2773 |
| Hexaaquamagnesium | 0.008619 | 0.2397 |
| Zinc complex | 0.017030 | 0.8895 |
| High-spin hexaaquairon | 0.001793 | 0.0687 |
| Enzyme | 0.006071 | 2.2982 |

The original geometry and three displacements of each small molecule
also passed in automatic, int16 and float32 storage (60/60), with
maxima of 0.05687 meV/atom and 2.397 meV/Å.

The snapshot was `Larch25` with the libraries from `CleanAspen25` on
PBS 9257488. The only GPU4PySCF environment setting selected the SYCL
backend. Append `gate`, `single`, `cert`, `P21`, `P42`, `P63`, `CF`, `Sust`,
`Acc`, `Prot` and `Gas` to `022mja9z00fj1d807h{letter}_Larch25` using
letters a through k respectively.

Two additional checks covered 24 displaced enzyme geometries and 72
gas-phase structures. All passed. The displaced enzyme maxima were
0.00914 meV/atom in energy, 2.842 meV/Å on QM atoms and 0.439 meV/Å on
MM sites. The 72 gas-phase cases comprised 12 distorted clusters,
36 closed shells and 24 open shells. Their maximum errors were below
0.0028 meV/atom and 1.771 meV/Å. The log suffixes under
`022mja9z00fj1d807` are `jg2_S1`, `jg3_S2`, `hp_Gas`, `hq_Org` and
`hr_Rad`.

### Exclusive profiles on one allocation

The following tables use independent builds from the original revision
and the two latest checkpoints on PBS 9257488. These are synchronized,
instrumented cold evaluations. Every interval is attributed once,
including work nested in the exchange build and the gradient. The largest
unattributed interval per evaluation was under 0.000061 s. Totals use
unrounded timings. The certification and packing tables above use
separate runs without these timers.

The enzyme table averages six tile profiles per revision. In this run the
original workers took 13–17 cycles, with 14.50 on average. All 12 enzyme
evaluations per build passed, including the six additional profiles with
lower-level matrix timers.

| Work | Original, s | Third, s | Fourth, s |
|---|---:|---:|---:|
| Exchange and predictors | 40.020 | 12.116 | 12.516 |
| Coulomb builds and solves | 23.321 | 5.875 | 4.153 |
| Density-fitting construction | 18.822 | 9.572 | 9.586 |
| Integral setup | 8.013 | 0.655 | 0.662 |
| Semilocal potential and grid setup | 17.793 | 7.296 | 7.501 |
| VV10 potential and gradient | 5.157 | 3.924 | 3.931 |
| Overlap and orbital solves | 14.915 | 5.015 | 5.001 |
| SCF updates and initial density | 1.013 | 0.901 | 0.906 |
| Core Hamiltonian and embedding | 1.759 | 0.258 | 0.251 |
| Semilocal gradient | 4.405 | 1.605 | 1.603 |
| Occupied fitting for forces | 8.429 | 0.893 | 0.889 |
| Rys derivatives including embedding | 13.723 | 2.486 | 2.504 |
| Other Coulomb and exchange forces | 9.859 | 4.614 | 4.232 |
| Other gradient and evaluation | 0.590 | 0.096 | 0.094 |
| Total | 167.818 | 55.307 | 53.829 |
| Mean cycles | 14.500 | 12.167 | 12.333 |

The smaller tables share one node across the three sizes. Each column
averages two cold tile profiles with the same instrumentation. **All four
63-atom profiles on the original revision failed the force check**, with a
maximum error of 69.91 meV/Å. Those timings describe the old bottlenecks
only. All 12 fourth-build profiles across the three sizes passed, with a
maximum error of 1.335 meV/Å. The table omits the six profiles per build
with extra matrix timers.

| Work | 21 original, s | 21 fourth, s | 42 original, s | 42 fourth, s | 63 original, s | 63 fourth, s |
|---|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.194 | 0.823 | 0.999 | 1.662 | 2.627 |
| Coulomb builds and solves | 0.560 | 0.332 | 0.943 | 0.638 | 2.631 | 1.180 |
| Density-fitting construction | 0.799 | 0.455 | 0.975 | 0.831 | 1.489 | 0.928 |
| Integral setup | 1.131 | 0.085 | 1.157 | 0.112 | 1.252 | 0.144 |
| Semilocal potential and grid setup | 2.532 | 0.436 | 2.391 | 0.823 | 5.038 | 2.306 |
| VV10 potential and gradient | 0.216 | 0.156 | 0.579 | 0.423 | 0.919 | 1.240 |
| Overlap and orbital solves | 0.718 | 0.849 | 1.166 | 1.454 | 1.930 | 1.982 |
| SCF updates and initial density | 0.285 | 0.211 | 0.307 | 0.247 | 0.439 | 0.409 |
| Core Hamiltonian and embedding | 0.177 | 0.040 | 0.172 | 0.059 | 0.236 | 0.078 |
| Semilocal gradient | 0.180 | 0.088 | 0.548 | 0.166 | 0.913 | 0.521 |
| Occupied fitting for forces | 0.083 | 0.052 | 0.147 | 0.015 | 0.513 | 0.040 |
| Rys derivatives including embedding | 0.162 | 0.084 | 0.451 | 0.179 | 1.057 | 0.369 |
| Other Coulomb and exchange forces | 0.473 | 0.239 | 0.630 | 0.291 | 0.985 | 0.673 |
| Other gradient and evaluation | 0.385 | 0.398 | 0.465 | 0.463 | 0.390 | 0.398 |
| Total | 8.619 | 3.617 | 10.752 | 6.700 | 19.454 | 12.895 |
| Mean cycles | 10.500 | 9.000 | 8.000 | 10.000 | 12.500 | 15.000 |

The original profile logs use suffixes `807jz1_Base` and `807jz2_Base`
after `022mja9z00fj1d`. The third and fourth builds use `Prot` and `Gas`
as described above.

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

### Fourth build on distinct structures

The fourth build repeated the 48-record comparison using the
`unrestricted_singlet` flag for singlets identified from the chemical
metadata as transition-metal or bond-breaking cases. Reference calculations
used the same spin flags. None of the workers received published energies
or forces. The audit uses the original, unshifted energies and Cartesian
forces. The limits here are the two absolute per-structure limits in the
engine parity tests.

| Comparison | Converged pairs | Both limits passed | Median absolute energy error, meV/atom | Median maximum force error, meV/Å | Worst energy, meV/atom | Worst force, meV/Å |
|---|---:|---:|---:|---:|---:|---:|
| Fourth build vs tight FP64 | 48 | 48 | 0.00081 | 0.307 | 0.01179 | 1.863 |
| Fourth build vs published | 48 | 0 | 0.44126 | 5.619 | 10.589 | 2,519.03 |
| Tight FP64 vs published | 48 | 0 | 0.44034 | 5.623 | 10.590 | 2,518.88 |

The large force discrepancies persist in FP64. The two methods can
also reach different stationary states. A converged frame still needs
validation before joining the dataset. Only three pairs in this sample
share composition, charge and spin, so the relative energy check requires
a larger panel.

### Streaming the same 48 structures

Each run used 12 tiles with at most two workers per tile. There were
28 single-worker inputs and 20 inputs eligible for two workers. The
first two rows isolate the effect of allowing a tile to start work
from the following window. In the last row all records fit in one window.

| Scheduling | Window | End-to-end seconds | Evaluation seconds | Converged per node-hour including startup |
|---|---:|---:|---:|---:|
| Wait for every tile | 16 | 77.77 | 75.15 | 2,222 |
| Advance independently | 16 | 39.32 | 36.67 | 4,395 |
| Advance independently | 4,096 | 35.66 | 32.95 | 4,845 |

All 144 evaluations converged and passed both internal comparisons.
The absolute label table uses the final row. The 1.98× gain applies to
the 16-record window. No measured speedup is claimed for an input that
already fits in one window. Logs on PBS 9257488 use the prefix
`022mja9z00fj1d807` and suffixes `il0_Queue`, `jc0_Roll`, `jc1_Roll`.

### Twenty structures selected before label comparison

Twenty additional records came from a separate train shard. We grouped
records by elemental composition, charge and spin multiplicity. We required
the same data source and singlet treatment within each pair. Among eligible
groups we chose the lowest hash in each of ten composition and spin
categories, then took two distinct geometries in hashed ID order. They
cover 10 to 55 atoms and 267 to 1,404 orbital functions. We locked the
coordinates and spin choices before comparing with published labels.
The geometry file SHA-256 is
`64bfda240d5c8a8d319ecfe38758c313268eecd8baa977eb3dad60fe47770261`.

Each test used two independent evaluations at the center and four displaced
geometries along one reproducible direction per structure. All 120
fourth-build evaluations converged. Errors against the published data
use the first evaluation at each center. Derivative checks use both
centers and the two step sizes documented in [the guide](README.md#relative-energies-and-derivative-consistency).

| Metric | Measured | Limit | Outcome |
|---|---:|---:|---|
| Relative energy MAE over 10 pairs, meV/atom | 0.06398 | < 0.15 | Pass |
| Maximum relative energy error, meV/atom | 0.14592 | < 0.5 | Pass |
| Force MAE over 1,350 components, meV/Å | 1.725 | < 5 | Pass |
| Force p99, meV/Å | 10.216 | < 15 | Pass |
| Worst directional derivative error, Ha/Bohr | 0.0003971 | < 0.00001 | Fail |
| Maximum absolute energy error, meV/atom | 1.381 | < 0.15 | Fail |
| Maximum component error, meV/Å | 36.562 | < 5 | Fail |

Only 3/20 directional checks passed. None of the 20 absolute energies
met the per-structure bound. Agreement in pairwise differences can coexist
with errors in individual energies. No shifts were fitted. The fixed-grid
force used for engine certification excludes the movement of the numerical
integration grids as the nuclei move. This makes derivative consistency
a separate requirement. The log is `022mja9z00fj1d807l20_Grid` on PBS
9257488.

### Element coverage

The pinned [basis and ECP file](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/basis/def2-tzvpd.bas)
and PySCF 2.14.0 passed `basis_check.py` for 71 of 86 elements on
both the analysis host and Aurora. The installed orbital basis was
unavailable for Ce through Lu. For Ba both sides had 40 functions,
but the last f shell used four primitives in the published file and
one in the installed library. Its normalized overlap was 0.89003.
Checking the number of functions alone misses this difference.

Six restricted singlet Ba examples were evaluated twice in tight FP64
with the same auxiliary basis, grid levels and geometries. Using the
published Ba orbital shell reduced the worst absolute energy difference
from 3.716 to 0.951 meV/atom and the largest fixed-grid force difference
from 154.80 to 14.80 meV/Å. All six still exceeded the absolute energy
limit. This was a diagnostic only. The installed libraries and production
basis settings were unchanged. The log is `022mja9z00fj1d807jz5_Ba`
on PBS 9257488.

### Independent controls for the twenty structures

We ran tight, full-grid FP64 controls from the geometry file above. The
ordinary initial guess converged for 18 records. Two Ag doublets hit the
85-cycle limit. Four additional FP64 starts per Ag geometry used up to
165 cycles, with three MINAO variants and one atomic start. We kept the
lowest-energy converged control per structure, without using the published
energies for selection. The atomic starts converged in 38 and 37 cycles,
respectively. Five of the eight retries failed to converge. One MINAO variant
converged to a higher state. The 18 original successes were unchanged.

| Comparison, 20 records | Passed | Max energy difference, meV/atom | Max force difference, meV/Å |
|---|---:|---:|---:|
| Fourth build vs fixed-grid FP64 | 20 | 0.00574 | 2.081 |
| Fixed-grid FP64 vs published | 0 | 1.376 | 36.550 |
| Experimental grid response vs moving-grid FP64 | 20 | 0.00584 | 0.303 |
| Moving-grid FP64 vs published | 0 | 1.376 | 38.291 |

The FP64 energy exceeded the published value on every structure by
0.327 to 1.375 meV/atom. This exceeds the sum of two 0.15 meV/atom
tolerances even after accounting for the different unit conversions.
On these records one raw energy cannot satisfy that absolute limit
against both sources. Adjusting floating-point precision alone cannot
close the gap while preserving numerical parity.

An independent CPU PySCF 2.14.0 calculation used the same functional,
orbital and auxiliary basis definitions, grid levels and spin on two
singlets and a Ni quartet. In fixed-grid mode the fourth build agreed
with CPU within 0.00124 meV/atom and 0.869 meV/Å. The CPU energies
differed from the published labels by 0.740, 0.515 and 0.540 meV/atom,
respectively. All three CPU controls used live VV10, an energy tolerance
of 1e-11 Ha and an orbital-gradient tolerance of 2e-7.

The independent GPU logs on PBS 9258115 use the prefix
`022mja9z00fj1d807` and suffixes `ld0_New20FP`, `ld1_MovFP` and
`le0_Silver`. The alternate starts used the same converged orbitals to
compute both force conventions.

### Response of the numerical grids

The integration points move with their parent atoms. The analytical
response also includes derivatives of Becke partition weights and of
the distances in the nonlocal VV10 energy. The molecular SYCL path for
`grid_response=True` computes these contributions on the tile. For
the probes below the automatic settings store the fitting factors in
FP64, refresh VV10 in the final SCF iterations and rebuild the final
Coulomb potential from the full density. The fixed-grid option remains
the default for comparison with the certification references.

On PBS 9258115 all 120 calculations for the twenty structures converged.
The two centers of each probe agreed within 1.82e-12 Ha. The twenty
center calculations also passed against independent response controls,
with maximum errors of 0.00584 meV/atom and 0.303 meV/Å. This used no
adjustment to the energies or forces. The following comparisons use
published labels for energy and force errors and independent displaced
calculations for the derivative error.

| Metric | Measured | Limit | Outcome |
|---|---:|---:|---|
| Relative energy MAE over 10 pairs, meV/atom | 0.06390 | < 0.15 | Pass |
| Maximum relative energy error, meV/atom | 0.14579 | < 0.5 | Pass |
| Force MAE over 1,350 components, meV/Å | 1.839 | < 5 | Pass |
| Force p99, meV/Å | 9.452 | < 15 | Pass |
| Worst sampled derivative error across 20 records, Ha/Bohr | 2.130e-6 | < 1e-5 | Pass |
| Maximum absolute energy error, meV/atom | 1.381 | < 0.15 | Fail |
| Maximum force component error, meV/Å | 38.309 | < 5 | Fail |

The relative, statistical and directional checks passed as a group.
All 20 absolute energy comparisons failed. One direction per geometry
leaves the remaining force directions untested. An additional twelve
tile run on just the 20 centers gave the same numerical pass counts in
110.65 s including startup. The run used two workers per tile on 12
small inputs and one on the other eight. Logs used the prefix above
and suffixes `lfo_Bresp` and `lfp_Br20`.

### Compatibility of the two sets of tolerances

We assembled four panels with distinct geometries, including the 20
structures above. The other three panels used stored validation records,
with 48 and 96 selected by stratum and 342 for pairwise comparisons.
This is a diagnostic sample. Its chemical composition and state
distribution do not estimate those of the complete OMol25 dataset.
The comparison uses the original unperturbed geometries, raw energies,
physical forces and the spin treatment specified for each input. The
test shard was left out.

We compared the fixed-grid FP64 controls themselves with the stored
labels, including every converged control. For each pair of references
we also counted how often a single energy or force component could
satisfy both sets of strict bounds. A gap at least as large as the
sum of the two tolerances makes that impossible. The audit uses the
corresponding unit conversions on both sides. This check depends only
on the references, independent of the optimized solver.

| Panel | Converged controls | Passed both absolute tests | Disjoint energy intervals | Disjoint force intervals | Either conflict |
|---|---:|---:|---:|---:|---:|
| First stratified panel | 48 / 48 | 0 | 40 | 13 | 42 |
| Second stratified panel | 92 / 96 | 0 | 85 | 15 | 86 |
| Pairwise panel | 340 / 342 | 0 | 292 | 8 | 293 |
| Twenty structures | 20 / 20 | 0 | 20 | 4 | 20 |
| Total | 500 / 506 | 0 | 437 | 40 | 441 |

The median absolute FP64 differences were 0.4170 meV/atom for energy
and 4.939 meV/Å for the largest force component on each molecule.
The other six controls did not converge. The distribution includes
large outliers, particularly among open shells. A different stationary
point can lead to very different forces. Matching a reference also
requires matching the electronic state.

For example, a subset of 137 small unrestricted inputs from the first
stratified and pairwise panels converged with analytical grid response.
The end-to-end rate was 8,964 structures per node-hour with two workers
per tile. The maximum component discrepancy exceeded 15 meV/Å on three
doublets. The two most severe discrepancies exceeded 2,400 meV/Å,
also seen in the independent fixed-grid controls. These inputs are
included in the counts above. The additional timing log is
`022mja9z00fj1d807li0_BrUKS`.

**The six-system certification establishes accuracy against the
corresponding engine references. It cannot certify that raw output
can be combined with published OMol25 labels at the same tolerances.**

## Fifth PVC checkpoint

In `e11e1fe0` the VV10 kernel normalizes the product of four denominators
by a power of two before
forming an initial reciprocal. Two FP64 Newton steps use fused multiply
and add operations to refine the result. The kernel retains a division
fallback for extreme products. The analytical grid response described
above is a separate, explicitly requested derivative convention.

| Enzyme measurement | Certified baseline | Fourth build | Fifth build |
|---|---:|---:|---:|
| One tile, cold, s | 159.40 | 52.24 | 47.82 |
| Twelve cold processes, wall, s | 198.22 | 63.38 | 60.55 |
| Twelve cold processes, mean evaluation, s | 173.91 | 54.46 | 53.86 |
| Cold wall rate, frames per node-hour | 217.9 | 681.6 | 713.5 |
| Sustained wall rate, frames per node-hour | — | 827.9 | 837.4 |

The single-tile calculation took 12 cycles, including 36.31 s in SCF
and 10.72 s in the two gradients. Ten cold workers needed 12 cycles and
two needed 13. The slowest took 56.53 s. Cold wall time includes process
startup. The single-tile speedup over the certified baseline was 3.33×,
and the cold node speedup was 3.27×. The cold times vary with convergence.
Separate synchronized profiles measured 3.83 s in VV10 compared with
3.93 s in the fourth build, while total profile time was 53.93 s versus
53.83 s. The measured change in VV10 accounts for only a small fraction
of the difference between cold runs.

The sustained run completed **48/48 evaluations in 206.352 s**. The mean
evaluation took 50.87 s. There were 37 evaluations with 12 cycles and 11
with 13. The timing started at the first cold evaluation and excluded
interpreter startup. The sustained rate was 1.15% above the fourth build.
Maximum differences were 0.006981 meV/atom, 2.4376 meV/Å for QM forces
and 0.2506 meV/Å for MM forces.

| Atoms | Workers per tile | Timed / total | Timed wall, s | Frames per tile-hour | Frames per node-hour | Speedup over baseline |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 28.38 | 3,804.8 | 45,658 | 4.22× |
| 42 | 4 | 192 / 240 | 44.16 | 1,304.4 | 15,653 | 3.25× |
| 63 | 2 | 96 / 120 | 70.88 | 406.3 | 4,876 | 2.43× |

All 792 packed evaluations passed including warmups. No HBM allocation
failed. The largest differences were 0.00177 meV/atom and 1.390 meV/Å.
The 21- and 42-atom rates were 0.91% and 0.29% below the previous
build. The 63-atom rate changed by less than 0.03%. These are repeated,
independent fixture evaluations.

The 12 native environments and 60 fixed-geometry counterfactuals all
passed. The incremental SCF and gradient time averaged **26.44 s**,
ranging from 18.12 to 35.66 s. With setup included the average was
26.50 s. Maximum energy, QM and MM force errors were 0.00713 meV/atom,
3.192 meV/Å and 0.404 meV/Å.

### Numerical checks for the fifth build

All 14 libraries were rebuilt on PBS 9258115. All 69 core tests,
68 additional tests and six subtests passed. Both storage modes
passed the five-system checks (10/10), and all cold enzyme workers
passed (12/12). The table gives the largest absolute differences from
the fixed-grid FP64 controls.

| System | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|
| Acetate | 0.005261 | 0.8581 |
| Iodomethane | 0.056868 | 2.3246 |
| Hexaaquamagnesium | 0.008619 | 0.2431 |
| Zinc complex | 0.017030 | 0.8839 |
| High-spin hexaaquairon | 0.001793 | 0.0683 |
| Enzyme | 0.006956 | 2.2612 |

All 60 additional comparisons against stored FP64 results passed in
automatic, int16 and float32 storage across four geometries per system.
The largest differences were 0.056868 meV/atom and 2.4132 meV/Å.

The analytical response also passed separate derivative kernel checks
on 120 semilocal cases and 108 VV10 cases. Across the original five
molecules and three displacements each, all 20 response calculations
agreed with moving-grid controls within 0.00173 meV/atom and
0.080 meV/Å. Changing conventions moved some force components by more
than 5 meV/Å. Controls and predictions must use the same convention.

The code snapshot was `Brook26` with libraries from `CleanRiver26`.
The only GPU4PySCF environment setting selected SYCL. Logs use prefix
`022mja9z00fj1d807l`. Append `fa_Brook26gate`, `fc_Brook26cert` or
`fj_Brook26Prot` for the main checks, cold node or profiles. The
single-tile, three packing, counterfactual, sustained, displacement
and small profile logs use `j{letter}_Brook26` with letters b, d, e,
f, g, h, i and k and suffixes `single`, `P21`, `P42`, `P63`, `CF`,
`Sust`, `Acc` and `Gas`. The response check logs end in `fm_GMM`
and `fn_Mcheck`.

### Net force on isolated molecules

A uniform translation of an isolated molecule leaves the molecular energy
unchanged. For the same twenty structures used in the derivative diagnostic
we summed the raw Cartesian force vectors, then took the length of the
result for each structure. All values below are in meV/Å.

| Source | Median | Maximum |
|---|---:|---:|
| Published OMol25 | 0.000103 | 0.000218 |
| Fixed-grid FP64 | 4.7984 | 20.2322 |
| Moving-grid FP64 | 2.46e-8 | 6.52e-7 |
| Fifth build with grid response | 1.51e-8 | 1.64e-7 |

The fixed and moving FP64 calculations agreed in energy within 1.1e-11 Ha
on every molecule. Including the motion of the atom-centered grids restored force
balance to within 1e-6 meV/Å for this panel. The energy and individual force
checks against published values still fail. No net force was subtracted.
The fifth build measurements are from `022mja9z00fj1d807lfp_Br20`.

### Independent starting guesses

We used six difficult unrestricted inputs to test the
[two-start comparison](README.md#agreement-with-published-omol25-labels).
These were selected for diagnosis after convergence or state disagreements.
They are separate from the six certification systems. The test used
12 independent FP64 calculations with the same input geometries, basis,
spin populations and fixed-grid gradients. Each pair used MINAO and an
atomic initial density. Both were allowed 165 cycles.

| Result | Structures | Largest absolute force difference between starts, meV/Å |
|---|---:|---:|
| Both converged and agreed | 2 | 0.0684 |
| Both converged to different solutions | 3 | 4,920.39 |
| Only the atomic start converged | 1 | Unavailable |

For the three disagreements, the atomic starts gave energies lower
by 19.47 to 28.78 meV/atom. The audit returned a failing status for
the group while retaining the lower-energy solutions for inspection.
No published energies or forces entered the selection. A converged
calculation at the requested multiplicity can still occupy the wrong
electronic state. These are diagnostic cases, so the fractions in this
table cannot be extrapolated to the full dataset.

The Aurora logs use `022mja9z00fj1d807lk439_Proof` on PBS 9258336.
The corresponding geometry file SHA-256 is
`c7c7e44ec55c8debc92bb2865dcca8fa525faae562de3747d1dab242c26f7838`.

## Sixth PVC checkpoint

The overlap diagonalization now starts on a separate queue during
the initial potential build. The evaluator checks the FP64 result
and waits for any pending operation before returning or propagating
an exception. Small restricted calculations with 128–512 orbitals
can use host LAPACK for the Fock matrix and check the eigenpairs on
the tile. The enzyme still uses the GPU solver. The sparse exchange
kernel writes the two scaled components of its projected orbitals
directly. The force calculation uses a symmetric rank update for
the auxiliary Gram matrix.

For difficult spin states the evaluator can compare two starting
densities or try orbital minimization before resuming the SCF iterations.
These steps count against the cycle budget. A failed final unshifted
check on the high-spin path can restart from that density with the
remaining cycles. The [state diagnostics](COMPATIBILITY.md#an-unstable-doublet)
show why convergence alone cannot establish agreement with a published
electronic state.

| Measurement | Original | Fifth | Sixth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 47.82 | 45.53 | 3.50× |
| Twelve cold workers, wall, s | 198.22 | 60.55 | 58.52 | 3.39× |
| Twelve cold workers, mean evaluation, s | 173.91 | 53.86 | 50.85 | 3.42× |
| Cold wall rate, frames per node-hour | 217.9 | 713.5 | 738.2 | 3.39× |
| Mean evaluation rate, frames per node-hour | 248.4 | 802.1 | 849.5 | 3.42× |
| Sustained wall rate, frames per node-hour | — | 837.4 | 876.1 | — |

The cold single-tile run used 12 iterations and took 34.47 s for SCF,
10.28 s for the QM gradient and 0.05 s for the MM gradient. Its equivalent
rate of 948.8 frames per node-hour assumes ideal scaling. All 12 cold
workers converged in 12 iterations. Their wall time includes process
startup. The sustained test timed four independent evaluations per tile
from the first cold evaluation to the last completion, excluding interpreter
startup. All 48 passed in 197.229 s with a mean evaluation time of 48.34 s.
There were 47 twelve-cycle evaluations and one thirteen-cycle evaluation.
The measured wall rate improved 4.6% over the fifth build.

| Atoms | Workers per tile | Timed / total | Timed wall, s | Fifth per tile-hour | Sixth per tile-hour | Sixth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 25.564 | 3,804.8 | 4,224.7 | 50,697 | 4.69× |
| 42 | 4 | 192 / 240 | 43.760 | 1,304.4 | 1,316.3 | 15,795 | 3.28× |
| 63 | 2 | 96 / 120 | 70.543 | 406.3 | 408.3 | 4,899 | 2.44× |

All 792 packed evaluations passed including warmups. No HBM allocation
failed. Every worker took 9, 10 and 15 cycles for 21, 42 and 63 atoms,
respectively. The largest energy and force differences were 0.001764
meV/atom and 1.400 meV/Å. The changes in the 42- and 63-atom rates
were both below 1%. These rates measure repeated, independent fixture
calculations. Estimating production capacity requires a representative
mix of geometries, spin states and sizes.

The 12 native solves and 60 fixed-geometry perturbations all passed.
Incremental SCF and gradient time averaged **24.52 s** with a range
of 17.27 to 34.44 s. Including setup it averaged 24.58 s.

### Numerical checks for the sixth build

All 69 core tests, 80 additional tests and 12 subtests passed. Both
storage modes passed on all five molecules (10/10), and the cold
enzyme test passed on all tiles (12/12). The additional checks
with auto, i16 and f32 on five native and 15 displaced geometries passed 60/60
with maxima of 0.056869 meV/atom and 2.401 meV/Å. The table gives
the largest absolute differences from the local FP64 controls.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005261 | 0.8791 | — |
| Iodomethane | 0.056869 | 2.2823 | — |
| Hexaaquamagnesium | 0.008619 | 0.2589 | — |
| Zinc complex | 0.017030 | 0.8880 | — |
| Iron quintet | 0.001793 | 0.0684 | — |
| Enzyme, one cold evaluation | 0.004217 | 2.0715 | — |
| Enzyme, twelve cold workers | 0.005837 | 2.5531 | — |
| Enzyme, sustained | 0.006352 | 2.8670 | 0.2213 |
| Native and changed charges | 0.006482 | 3.4547 | 0.4260 |

The cold harness reports the QM force maximum. The sustained and
counterfactual harnesses check the MM forces separately. See the
[stored-label comparison](COMPATIBILITY.md) for the independent
dataset test. Passing these local controls does **not** certify
interchangeability with OMol25.

### Where the time went

These exclusive times in seconds come from separate synchronized
runs. Each entry is the mean of six enzyme profiles or two profiles
per small system. The largest unassigned interval was under 61 µs.
Time spent waiting for a pending calculation can move between rows
as the work overlaps. The profile totals and the cold certification
measurements have different timing boundaries.

| Work | Original, s | Fifth, s | Sixth, s |
|---|---:|---:|---:|
| Exchange and predictors | 40.020 | 12.626 | 11.651 |
| Coulomb builds and solves | 23.321 | 4.117 | 3.867 |
| Density-fitting construction | 18.822 | 9.618 | 9.496 |
| Integral setup | 8.013 | 0.658 | 0.673 |
| Semilocal potential and grid setup | 17.793 | 7.558 | 7.190 |
| VV10 potential and gradient | 5.157 | 3.831 | 3.859 |
| Overlap and orbital solves | 14.915 | 5.033 | 2.877 |
| SCF updates and initial density | 1.013 | 0.913 | 1.477 |
| Core Hamiltonian and embedding | 1.759 | 0.252 | 0.253 |
| Semilocal gradient | 4.405 | 1.600 | 1.561 |
| Occupied fitting for forces | 8.429 | 0.893 | 0.879 |
| Rys derivatives including embedding | 13.723 | 2.492 | 2.474 |
| Other Coulomb and exchange forces | 9.859 | 4.242 | 3.818 |
| Other gradient and evaluation | 0.590 | 0.095 | 0.100 |
| Total | 167.818 | 53.928 | 50.175 |
| Mean cycles | 14.500 | 12.333 | 12.000 |

| Work | 21 fifth, s | 21 sixth, s | 42 fifth, s | 42 sixth, s | 63 fifth, s | 63 sixth, s |
|---|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.194 | 0.202 | 1.004 | 0.998 | 2.662 | 2.639 |
| Coulomb builds and solves | 0.333 | 0.356 | 0.637 | 0.653 | 1.188 | 1.209 |
| Density-fitting construction | 0.453 | 0.449 | 0.833 | 0.846 | 0.935 | 0.923 |
| Integral setup | 0.085 | 0.088 | 0.111 | 0.115 | 0.144 | 0.146 |
| Semilocal potential and grid setup | 0.429 | 0.417 | 0.843 | 0.839 | 2.335 | 2.323 |
| VV10 potential and gradient | 0.152 | 0.155 | 0.423 | 0.416 | 1.211 | 1.207 |
| Overlap and orbital solves | 0.844 | 0.290 | 1.446 | 0.614 | 2.030 | 0.814 |
| SCF updates and initial density | 0.207 | 0.357 | 0.248 | 0.386 | 0.407 | 0.572 |
| Core Hamiltonian and embedding | 0.038 | 0.039 | 0.057 | 0.068 | 0.077 | 0.078 |
| Semilocal gradient | 0.087 | 0.089 | 0.169 | 0.170 | 0.526 | 0.526 |
| Occupied fitting for forces | 0.052 | 0.053 | 0.018 | 0.018 | 0.040 | 0.040 |
| Rys derivatives including embedding | 0.086 | 0.082 | 0.184 | 0.183 | 0.381 | 0.381 |
| Other Coulomb and exchange forces | 0.243 | 0.244 | 0.298 | 0.295 | 0.670 | 0.661 |
| Other gradient and evaluation | 0.409 | 0.422 | 0.473 | 0.488 | 0.395 | 0.444 |
| Total | 3.612 | 3.242 | 6.743 | 6.090 | 13.002 | 11.963 |
| Mean cycles | 9.000 | 9.000 | 10.000 | 10.000 | 15.000 | 15.000 |

### Independent checks for the sixth build

A separate CPU PySCF 2.14.0 calculation evaluated the same 20 native
and displaced geometries at the fixed-grid convention. Each row gives
the largest differences from that independent CPU calculation.

| Aurora mode | Passed | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|---:|
| FP64 control | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001823 | 1.12269 |
| i16 | 20/20 | 0.056418 | 2.42244 |
| f32 | 20/20 | 0.002081 | 2.37751 |

On distinct geometries with known FP64 solutions, the following checks
used the geometry, charge and spin without exposing the stored labels to
the calculation. The final column scores the same predictions against
the published values. The two runs on 148 geometries use the same inputs.

| Panel and derivative | Passed vs FP64 | Max energy, meV/atom | Max force, meV/Å | Passed vs stored labels |
|---|---:|---:|---:|---:|
| Twenty structures, fixed | 20/20 | 0.005732 | 2.08015 | 0/20 |
| Unrestricted, fixed | 288/288 | 0.004719 | 1.39577 | 0/288 |
| Additional pairs, fixed | 148/148 | 0.002779 | 3.49776 | 0/148 |
| Additional pairs, grid response | 148/148 | 0.002221 | 0.20136 | 0/148 |

For 123 of the 148 additional geometries, the allowed energy intervals
around the two references are disjoint. Enabling grid response changes
forces only. [Dataset compatibility](COMPATIBILITY.md) describes the
separate sources of disagreement.

The staged Aurora source archive for this build is `Cedar31`, with SHA-256
`8b823bf789c075addafd42ce9b895688c37781427b56755e3777b05561e33560`.
The sorted SHA-256 manifest of the 46 source files matches the local
checkout at `764a89f640bd155f4013f8015c44116dd4c09010be9ca8fe7b65edb8ea6da2fb`.
The evaluator uses the 14 libraries from the clean `CleanPark29` build on PBS
9258104. Only Python files changed after that build. The Aurora
log prefix is `022mja9z00fj1d807lk638qe` followed by `na` through
`nl` for certification, timing, profiles and CPU comparisons, and
`o1_Guard` through `o4_Guard` for the distinct-geometry panels.

## Seventh PVC checkpoint

The evaluator ranks auxiliary rows by the sum of squared block scales.
The final complete coarse exchange supplies the tail contributions. It
updates about 15%, 15% and 25% of the rows on the first three fine steps.
An earlier small orbital residual ends this shortcut. Reuse requires
the same integral storage. The evaluator returns to complete exchange
before testing convergence and computing forces. In a matched test on
12 tiles, the change reduced exchange time from 11.69 to 10.56 s and
total time from 48.99 to 48.09 s. All 12 tiles improved.

Three other changes reduce repeated work. The closed-shell DIIS
residual uses the occupied factors when they match the density.
The final semilocal integration can supply its force contribution
for exactly matching orbitals and grid data. When memory permits,
the gradient retains the device auxiliary transform and handles each
symmetric pair of occupied orbitals once. The exchange Gram matrix
weights off-diagonal pairs twice. The force kernels on smaller systems
use bounded batches to leave memory for other workers.

| Enzyme measurement | Original | Sixth | Seventh | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 45.53 | 42.50 | 3.75× |
| Twelve cold workers, wall, s | 198.22 | 58.52 | 55.56 | 3.57× |
| Twelve cold workers, mean evaluation, s | 173.91 | 50.85 | 48.73 | 3.57× |
| Cold wall rate, frames per node-hour | 217.9 | 738.2 | 777.5 | 3.57× |
| Mean evaluation rate, frames per node-hour | 248.4 | 849.5 | 886.4 | 3.57× |
| Sustained wall rate, frames per node-hour | — | 876.1 | 914.4 | — |

One cold evaluation took 12 cycles, with 33.53 s in SCF, 8.19 s in
the QM gradient and 0.05 s in the MM gradient. The equivalent node
rate of 1,016.5 frames per hour assumes ideal scaling. Of the 12 cold
workers, 11 took 12 cycles and one took 13. The cold wall rate includes
process startup. The sustained measurement spans the first cold
evaluation through the last of four independent evaluations per tile.
All 48 passed in 188.985 s, with a mean evaluation time of 46.25 s.
Of these, 43 took 12 and 5 took 13 cycles.

| Atoms | Workers per tile | Timed / total | Wall, s | Sixth per tile-hour | Seventh per tile-hour | Seventh per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 25.776 | 4,224.7 | 4,189.9 | 50,279 | 4.65× |
| 42 | 4 | 192 / 240 | 44.325 | 1,316.3 | 1,299.5 | 15,594 | 3.24× |
| 63 | 2 | 96 / 120 | 70.308 | 408.3 | 409.6 | 4,916 | 2.45× |

All 792 packed evaluations passed, including warmups. There were
no HBM allocation failures. The largest differences were 0.001764
meV/atom and 1.763 meV/Å. The first two rates fell by 0.8% and 1.3%
from the previous checkpoint. The third rose by 0.3%. Single runs
cannot distinguish changes this small from run-to-run variation.
These rates describe repeated independent evaluations of the fixtures.

All 12 native and 60 perturbed charge calculations passed. Incremental
SCF and gradients averaged **24.01 s**, ranging from 17.05 to 34.10 s.
Including setup the increments averaged 24.07 s.

### Numerical checks for the seventh build

All 69 core SYCL tests, 84 additional tests and 12 subtests passed.
The certification scripts passed 10/10 and 12/12. The five small
systems with three storage modes at four geometries each passed 60/60,
with maxima of 0.056868 meV/atom and 2.4141 meV/Å. Each table
entry is the largest absolute difference from an FP64 control.
The [published-label comparison](COMPATIBILITY.md) is a separate test.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005260 | 0.8770 | — |
| Iodomethane | 0.056868 | 2.3123 | — |
| Hexaaquamagnesium | 0.008619 | 0.2811 | — |
| Zinc complex | 0.017030 | 0.8924 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.004393 | 2.3748 | — |
| Enzyme, twelve cold workers | 0.005765 | 2.9859 | — |
| Enzyme, sustained | 0.006166 | 2.8972 | 0.2339 |
| Enzyme, 24 displaced geometries | 0.009391 | 3.8338 | 0.4694 |
| Native and changed charges | 0.006872 | 3.5140 | 0.4177 |

### Component times for the seventh build

The tables report seconds per evaluation under instrumentation. The
semilocal potential now includes work formerly timed under the gradient.
The application wall times above determine throughput.

| Work | Original, s | Sixth, s | Seventh, s |
|---|---:|---:|---:|
| Exchange and predictors | 40.020 | 11.651 | 10.610 |
| Coulomb builds and solves | 23.321 | 3.867 | 3.878 |
| Density-fitting construction | 18.822 | 9.496 | 9.614 |
| Integral setup | 8.013 | 0.673 | 0.685 |
| Semilocal potential and grid setup | 17.793 | 7.190 | 8.212 |
| VV10 potential and gradient | 5.157 | 3.859 | 3.747 |
| Overlap and orbital solves | 14.915 | 2.877 | 2.877 |
| SCF updates and initial density | 1.013 | 1.477 | 1.243 |
| Core Hamiltonian and embedding | 1.759 | 0.253 | 0.252 |
| Semilocal gradient | 4.405 | 1.561 | 0.006 |
| Occupied fitting for forces | 8.429 | 0.879 | 0.803 |
| Rys derivatives including embedding | 13.723 | 2.474 | 2.484 |
| Other Coulomb and exchange forces | 9.859 | 3.818 | 3.359 |
| Other gradient and evaluation | 0.590 | 0.100 | 0.099 |
| Total | 167.818 | 50.175 | 47.870 |
| Mean cycles | 14.500 | 12.000 | 12.000 |

The small-system profiles compare consecutive runs on the same node.
The first run on a fresh allocation, with only the seventh build,
took 4.047, 6.998 and 12.930 s. It includes extra initialization time.

| Work | 21 sixth, s | 21 seventh, s | 42 sixth, s | 42 seventh, s | 63 sixth, s | 63 seventh, s |
|---|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.196 | 0.195 | 0.993 | 0.993 | 2.589 | 2.626 |
| Coulomb builds and solves | 0.349 | 0.348 | 0.662 | 0.657 | 1.206 | 1.216 |
| Density-fitting construction | 0.451 | 0.451 | 0.852 | 0.842 | 0.928 | 0.924 |
| Integral setup | 0.090 | 0.087 | 0.115 | 0.113 | 0.147 | 0.146 |
| Semilocal potential and grid setup | 0.406 | 0.465 | 0.849 | 0.937 | 2.326 | 2.717 |
| VV10 potential and gradient | 0.157 | 0.153 | 0.424 | 0.418 | 1.207 | 1.203 |
| Overlap and orbital solves | 0.409 | 0.282 | 0.632 | 0.623 | 0.817 | 0.809 |
| SCF updates and initial density | 0.327 | 0.333 | 0.404 | 0.384 | 0.583 | 0.577 |
| Core Hamiltonian and embedding | 0.038 | 0.038 | 0.070 | 0.070 | 0.079 | 0.080 |
| Semilocal gradient | 0.087 | 0.003 | 0.172 | 0.004 | 0.522 | 0.004 |
| Occupied fitting for forces | 0.055 | 0.052 | 0.015 | 0.018 | 0.040 | 0.040 |
| Rys derivatives including embedding | 0.084 | 0.122 | 0.183 | 0.307 | 0.383 | 0.587 |
| Other Coulomb and exchange forces | 0.246 | 0.225 | 0.282 | 0.375 | 0.661 | 0.759 |
| Other gradient and evaluation | 0.562 | 0.409 | 0.567 | 0.498 | 0.456 | 0.433 |
| Total | 3.456 | 3.163 | 6.222 | 6.239 | 11.946 | 12.122 |
| Mean cycles | 9.000 | 9.000 | 10.000 | 10.000 | 15.000 | 15.000 |

### Independent CPU checks for the seventh build

The CPU controls used PySCF 2.14.0, fixed quadrature weights for the
gradient and all 20 native or displaced small-system geometries.
Coordinates matched the inputs of the Aurora runs in bohr.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001823 | 1.12269 |
| i16 | 20/20 | 0.056418 | 2.46355 |
| f32 | 20/20 | 0.002081 | 2.37789 |

The source archive `Dawn35` has SHA-256
`cc873b815aa3d7e911d45d7a23ff70d27b1551c2b12dd6d370cbe7623d7b3862`.
The 46 files in the sorted SHA-256 manifest match the checkout with
manifest hash `9d31f59e0e38247783590a0ac799970ae07868d443669ac6eda872a3681466c6`.
Both nodes matched all 14 libraries from `CleanPark29`. The benchmark
logs use prefix `022mja9z00fj1d807lk638qf`. PBS 9259230 ran the
certification and packing tests (`309a` through `309f`), displaced
geometries (`309a0` and `309a1`), fixed-geometry and sustained runs,
additional parity checks and enzyme profiles (`315g` through `315j`).
PBS 9258105 ran the other profiles and CPU comparisons (`315k`,
`315l`, `315la` and `315lb`).

### Broader tests beyond the six reference systems

The sixth build passed 930 of 942 distinct geometries against the
archived FP64 results. Seven did not converge, four differed in
electronic state and one failed the force limit. On two unrestricted
singlets the fast solver reached a lower energy. Independent FP64
calculations with opposing frontier rotations reproduced both lower
solutions, giving 932 passes with the extra controls. Retain both
counts when assessing state selection. A single converged solution
does not establish the ground state.

The remaining force failure also occurred on the seventh build.
For a 475-orbital dication, reducing the orbital-gradient tolerance
from 0.00035 to 0.0001 reduced the largest force difference from 6.258
to 0.588 meV/Å. This diagnostic used an explicit argument. The table
above uses unchanged defaults. The six-system gates alone cannot
qualify a release of new dataset labels.

The three additional panels for the sixth build used logs `310_Guard`
through `312_Guard` on PBS 9259230. The corresponding independent
singlet controls used `313a_Choice` on that node. Four rotated starts
per singlet finished. The two other starts per singlet needed a
corrected benchmark helper on PBS 9258105. The dication diagnostic
used `315ma_Polar` on PBS 9258105.

## Eighth PVC checkpoint

This build improves throughput on all three packed fixtures. On the
enzyme, cold wall throughput was within 0.3% of the seventh build.
The [published-label discrepancy](COMPATIBILITY.md) still applies.

| Atoms | Workers per tile | Timed / total | Wall, s | Seventh per tile-hour | Eighth per tile-hour | Eighth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 23.733 | 4,189.9 | 4,550.7 | 54,608 | 5.05× |
| 42 | 4 | 192 / 240 | 43.500 | 1,299.5 | 1,324.1 | 15,890 | 3.30× |
| 63 | 2 | 96 / 120 | 65.806 | 409.6 | 437.6 | 5,252 | 2.62× |

All 792 packed evaluations passed, including warmups. There were no
HBM allocation failures. The largest absolute differences were
0.001763 meV/atom and 1.378 meV/Å. These figures apply to repeated
independent evaluations on the same fixtures. A production stream
of chemically distinct structures has different costs.

A native SYCL kernel evaluates spherical s through f functions and
their first derivatives in one launch per grid block. For compact
closed shells, the evaluator can process 24,576 grid points at once
and reuse the FP64 auxiliary transformation for Coulomb contractions.
The integration levels and points are unchanged. For larger sparse
AO pairs, the exchange path can now pack FP32 integrals directly for
the matrix engines. VV10 uses fused multiply-adds.

For compact ions the automatic orbital-gradient tolerance changed
from 0.00035 to 0.0001. An independent test of this change on 110
additional charged structures raised the FP64 pass count from
106 to 110. The maximum force difference fell from 24.835 to
3.376 meV/Å. With 12 workers the evaluation span increased from
42.66 to 46.97 s. This test used the seventh build with and without
the tighter criterion. Explicit tolerances still take precedence.

### Enzyme throughput on the eighth build

| Measurement | Original | Seventh | Eighth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, first cold evaluation, s | 159.40 | 42.50 | 47.72 | 3.34× |
| Twelve cold workers, wall, s | 198.22 | 55.56 | 55.69 | 3.56× |
| Twelve cold workers, mean evaluation, s | 173.91 | 48.73 | 48.10 | 3.62× |
| Cold wall rate, frames per node-hour | 217.9 | 777.5 | 775.8 | 3.56× |
| Mean evaluation rate, frames per node-hour | 248.4 | 886.4 | 898.2 | 3.62× |
| Sustained wall rate, frames per node-hour | — | 914.4 | 929.4 | — |

The first single-tile measurement needed 13 cycles. It spent 38.70 s
in SCF, 8.23 s in the QM gradient and 0.05 s in the MM gradient.
Back-to-back cold repeats on the same node took 43.26 s on the
seventh build and 43.47 s on the eighth, both in 12 cycles.
In a separate rotation across all 12 tiles, profiled times averaged
48.61 and 48.20 s respectively, with a median paired saving of 0.16 s.

All twelve cold workers needed 12 cycles. The sustained run took
185.921 s for 48 independent evaluations, including the first on
each tile. Mean evaluation time was 45.90 s. Of the 48 evaluations,
45 took 12 cycles and three took 13. The fixed-geometry test passed
all 12 native fields and 60 charge changes. For the changed fields,
SCF and gradients averaged 23.82 s, ranging from 16.57 to 34.13 s.
Including setup, the mean was 23.88 s.

### Numerical checks for the eighth build

The two certification scripts passed 10/10 and 12/12. All 69 core
SYCL tests and 87 additional tests passed. Each entry below is the
largest absolute difference from the corresponding FP64 calculation.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1649 | — |
| Iodomethane | 0.056868 | 2.2998 | — |
| Hexaaquamagnesium | 0.008617 | 0.2387 | — |
| Zinc complex | 0.017076 | 0.3507 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.003772 | 1.3578 | — |
| Enzyme, twelve cold workers | 0.006529 | 2.8247 | — |
| Enzyme, sustained | 0.006112 | 2.9158 | 0.2324 |
| Enzyme, 24 displaced geometries | 0.008437 | 3.9829 | 0.4689 |
| Native and changed charges | 0.006468 | 3.4910 | 0.4142 |
| Small systems, 60 evaluations | 0.056868 | 2.4404 | — |

An independent PySCF calculation on CPU verified all 20 small-system
geometries for each of four paths. It used fixed grid weights and
the full auxiliary-basis response.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42204 |
| i16 | 20/20 | 0.056418 | 2.41863 |
| f32 | 20/20 | 0.001984 | 2.38510 |

### Component times for the eighth build

These instrumented measurements use the same phase definitions as
the seventh build. Each column reports seconds per evaluation. The
largest unassigned interval was below 62 microseconds.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.198 | 1.035 | 2.058 | 10.513 |
| Coulomb builds and solves | 0.309 | 0.691 | 1.254 | 3.907 |
| Density-fitting construction | 0.431 | 0.860 | 0.924 | 9.575 |
| Integral setup | 0.088 | 0.119 | 0.158 | 0.724 |
| Semilocal potential and grid setup | 0.432 | 0.994 | 2.728 | 8.315 |
| VV10 potential and gradient | 0.139 | 0.429 | 1.135 | 3.734 |
| Overlap and orbital solves | 0.283 | 0.637 | 0.877 | 2.936 |
| SCF updates and initial density | 0.341 | 0.380 | 0.618 | 1.231 |
| Core Hamiltonian and embedding | 0.038 | 0.058 | 0.084 | 0.263 |
| Semilocal gradient | 0.003 | 0.003 | 0.004 | 0.006 |
| Occupied fitting for forces | 0.052 | 0.016 | 0.041 | 0.811 |
| Rys derivatives including embedding | 0.120 | 0.302 | 0.588 | 2.470 |
| Other Coulomb and exchange forces | 0.227 | 0.302 | 0.803 | 3.351 |
| Other gradient and evaluation | 0.438 | 0.487 | 0.463 | 0.101 |
| Total | 3.100 | 6.315 | 11.735 | 47.937 |
| Mean cycles | 9.000 | 10.000 | 15.000 | 12.000 |

PBS 9258105 ran the tests under prefix `022mja9z00fj1d807lk638qf`.
The runs used `324a` through `324i`, `324l`, `3250` through `3252`,
`328a0`, `328a1`, `328j`, `328k`, `329ab` and `329b`. The separate
charge study used `315o0` through `315o2`. The archive `Canopy39`
has SHA-256
`8dba7f68645c0823432904bdc9ee8a2bf25d3e1ee2d1f353fc26a1bc9a1fa7d4`.
All 46 source files matched the checkout, with sorted manifest hash
`753b1ce7ddcce4f58da74347b476da6cd1796cbe7a484a5a48dd818a86ac2a84`.
All 14 installed libraries matched the clean build `CleanField39`.

## Ninth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
54.16 s and 48 consecutive evaluations in 179.05 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Eighth | Ninth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 47.72 | 41.94 | 3.80× |
| Twelve cold workers, wall, s | 198.22 | 55.69 | 54.16 | 3.66× |
| Twelve cold workers, mean evaluation, s | 173.91 | 48.10 | 46.44 | 3.74× |
| Cold wall rate, frames per node-hour | 217.9 | 775.8 | 797.6 | 3.66× |
| Mean evaluation rate, frames per node-hour | 248.4 | 898.2 | 930.2 | 3.74× |
| Sustained wall rate, frames per node-hour | — | 929.4 | 965.1 | — |

The single-tile time includes 33.51 s in SCF, 7.64 s in the QM
gradient and 0.05 s in the MM gradient. It needed 12 cycles. The
first run on the eighth build needed 13 and a repeat with 12 cycles
took 43.47 s. All twelve cold workers needed 12 cycles here. In the
sustained run the mean evaluation time was 44.15 s. All 48 evaluations
took 12 cycles.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 21.97 s, with a range of
16.34 to 29.03 s. Including setup, they averaged 22.01 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the ninth build

| Atoms | Workers per tile | Timed / total | Wall, s | Eighth per tile-hour | Ninth per tile-hour | Ninth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 23.168 | 4,550.7 | 4,661.6 | 55,939 | 5.18× |
| 42 | 4 | 192 / 240 | 42.373 | 1,324.1 | 1,359.4 | 16,312 | 3.39× |
| 63 | 2 | 96 / 120 | 62.374 | 437.6 | 461.7 | 5,541 | 2.76× |

All 792 evaluations passed, including the warmups. No worker ran
out of HBM. The largest absolute differences were 0.001763 meV/atom
and 1.016 meV/Å. These rates describe these three repeated fixtures.
A stream of distinct structures varies in basis size and SCF cost.

### What changed in the ninth build

* A native C++ solver tracks the occupied space for small closed
  shells. Larger systems can reduce the Rayleigh–Ritz problem on
  the host. A SYCL norm bound checks for lower virtual states.
  If the bound is inconclusive, the solver uses Cholesky. Failed
  checks trigger a full eigensolve.
* The compact closed-shell path solves the Pulay mixing equations
  on the device. For eligible neutral systems, it corrects two recent
  Fock matrices at the first fine-grid density and recomputes the
  commutators. Final convergence still requires two full fine-grid
  builds. The automatic orbital-gradient tolerance for compact
  neutral systems tightened to 0.0001.
* The native implementation orders and filters shell pairs, shares
  the nuclear-attraction plan with the gradient, and combines work
  in spherical derivatives, grid weights and VV10 integration.

### Numerical checks for the ninth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 94.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1852 | — |
| Iodomethane | 0.057115 | 0.7739 | — |
| Hexaaquamagnesium | 0.008617 | 0.2513 | — |
| Zinc complex | 0.017076 | 0.3525 | — |
| Iron quintet | 0.001793 | 0.0684 | — |
| Enzyme, one cold evaluation | 0.005385 | 2.7466 | — |
| Enzyme, twelve cold workers | 0.005674 | 2.8450 | — |
| Enzyme, sustained | 0.005821 | 2.7505 | 0.2237 |
| Enzyme, 24 displaced geometries | 0.009058 | 3.9756 | 0.4727 |
| Native and changed charges | 0.006411 | 3.4915 | 0.4236 |
| Small systems, 60 evaluations | 0.057115 | 0.8369 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42210 |
| i16 | 20/20 | 0.056665 | 0.86593 |
| f32 | 20/20 | 0.001984 | 0.82740 |

### Component times for the ninth build

Instrumented wall times in seconds use the same categories as the
eighth build. On the ninth build all 24 profiles passed and the
largest unassigned interval was below 60 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 ninth | 42 original | 42 ninth | 63 original | 63 ninth | 136 original | 136 ninth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.207 | 0.823 | 0.476 | 1.662 | 2.061 | 40.020 | 10.536 |
| Coulomb builds and solves | 0.560 | 0.312 | 0.943 | 0.679 | 2.631 | 1.159 | 23.321 | 3.856 |
| Density-fitting construction | 0.799 | 0.430 | 0.975 | 0.845 | 1.489 | 0.928 | 18.822 | 9.542 |
| Integral setup | 1.131 | 0.103 | 1.157 | 0.124 | 1.252 | 0.144 | 8.013 | 0.486 |
| Semilocal potential and grid setup | 2.532 | 0.434 | 2.391 | 1.004 | 5.038 | 2.434 | 17.793 | 7.702 |
| VV10 potential and gradient | 0.216 | 0.136 | 0.579 | 0.391 | 0.919 | 1.045 | 5.157 | 3.451 |
| Overlap and orbital solves | 0.718 | 0.176 | 1.166 | 0.360 | 1.930 | 0.627 | 14.915 | 2.303 |
| SCF updates and initial density | 0.285 | 0.340 | 0.307 | 0.400 | 0.439 | 0.576 | 1.013 | 1.306 |
| Core Hamiltonian and embedding | 0.177 | 0.035 | 0.172 | 0.050 | 0.236 | 0.075 | 1.759 | 0.254 |
| Semilocal gradient | 0.180 | 0.003 | 0.548 | 0.003 | 0.913 | 0.004 | 4.405 | 0.006 |
| Occupied fitting for forces | 0.083 | 0.052 | 0.147 | 0.017 | 0.513 | 0.040 | 8.429 | 0.808 |
| Rys derivatives including embedding | 0.162 | 0.102 | 0.451 | 0.251 | 1.057 | 0.477 | 13.723 | 2.003 |
| Other Coulomb and exchange forces | 0.473 | 0.246 | 0.630 | 0.325 | 0.985 | 0.799 | 9.859 | 3.391 |
| Other gradient and evaluation | 0.385 | 0.420 | 0.465 | 0.494 | 0.390 | 0.443 | 0.590 | 0.101 |
| Total | 8.619 | 2.996 | 10.752 | 5.418 | 19.454 | 10.811 | 167.818 | 45.746 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 15.000 | 14.500 | 12.000 |

PBS 9258105 ran the tests under prefix `022mja9z00fj1d807lk638qf`.
The run suffixes were `33z6a` through `33z6l`, `33z6m0` and `33z6m1`.
The `Elm50` source archive has SHA-256
`6bc7c641ec0fdb665042115320cde452491ea86cd65e96d3ca67eddf8a800190`.
The 51 test and implementation files matched the checkout, with
sorted manifest hash
`b233585d9287efeb454e4090660ae12c9cae22ea103d90209a98192ad4259e35`.
All 14 libraries matched `LinkElm50`. The build reused twelve from
`CleanHarp48` and rebuilt the SYCL runtime and oneMKL helper.

### Additional molecular checks

We also ran 446 distinct structures from the three new panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6964 | 49.184 | 51.332 |
| Second neutral | 192/192 | 0.001812 | 1.7658 | 69.270 | 71.476 |
| Charged | 110/110 | 0.004052 | 3.3751 | 39.644 | 41.876 |

Each panel ran once with 12 workers on PBS 9258105. The suffixes
were `33z70_Elm50`, `33z71_Elm50` and `33z72_Elm50`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

On the first neutral panel the eighth build (`33c_Neu39`) passed
140 of 144 checks against FP64. The maximum force discrepancy fell
from 6.9561 to 1.6964 meV/Å on the ninth build, with both maxima
rounded up. Evaluation wall time fell from 54.24 to 49.18 s.

## Tenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
52.91 s and 48 consecutive evaluations in 174.71 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Ninth | Tenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 41.94 | 41.98 | 3.80× |
| Twelve cold workers, wall, s | 198.22 | 54.16 | 52.91 | 3.75× |
| Twelve cold workers, mean evaluation, s | 173.91 | 46.44 | 45.46 | 3.83× |
| Cold wall rate, frames per node-hour | 217.9 | 797.6 | 816.5 | 3.75× |
| Mean evaluation rate, frames per node-hour | 248.4 | 930.2 | 950.2 | 3.83× |
| Sustained wall rate, frames per node-hour | — | 965.1 | 989.1 | — |

The single-tile time includes 33.87 s in SCF, 7.30 s in the QM
gradient and 0.05 s in the MM gradient. It needed 12 cycles. All twelve cold workers needed 12 cycles here. In the
sustained run the mean evaluation time was 43.26 s. All 48 evaluations
took 12 cycles.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 21.20 s, with a range of
15.64 to 28.28 s. Including setup, they averaged 21.25 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the tenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Ninth per tile-hour | Tenth per tile-hour | Tenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 23.835 | 4,661.6 | 4,531.1 | 54,373 | 5.03× |
| 42 | 4 | 192 / 240 | 42.294 | 1,359.4 | 1,361.9 | 16,343 | 3.40× |
| 63 | 2 | 96 / 120 | 61.629 | 461.7 | 467.3 | 5,608 | 2.79× |

All 792 evaluations passed, including the warmups. No worker ran
out of HBM. The largest absolute differences were 0.001763 meV/atom
and 1.052 meV/Å. These rates describe these three repeated fixtures.
A stream of distinct structures varies in basis size and SCF cost.

### What changed in the tenth build

* The packed exchange gradient now uses a SYCL matrix kernel for
  its first projection. It writes the split coefficients directly
  in the layout needed by the second contraction. The previous path
  wrote a full intermediate and then packed it. The new tests cover
  nonsymmetric inputs and partial final blocks.
* C++ builds the pair lists for exchange and its derivatives. A
  first-occurrence map preserves the original choice of scale when
  both orders of a pair are present.
* The occupied-space solve, its spectral check and reconstruction
  now share one SYCL workspace. The solver estimates a momentum
  coefficient from two ordinary iterations. If a check fails,
  the evaluator diagonalizes the full matrix.

### Numerical checks for the tenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 97.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1676 | — |
| Iodomethane | 0.057115 | 0.7604 | — |
| Hexaaquamagnesium | 0.008617 | 0.2447 | — |
| Zinc complex | 0.017076 | 0.3575 | — |
| Iron quintet | 0.001793 | 0.0685 | — |
| Enzyme, one cold evaluation | 0.005638 | 2.7669 | — |
| Enzyme, twelve cold workers | 0.005496 | 2.8171 | — |
| Enzyme, sustained | 0.005587 | 2.8066 | 0.2243 |
| Enzyme, 24 displaced geometries | 0.009073 | 3.9513 | 0.4740 |
| Native and changed charges | 0.007055 | 3.4418 | 0.4230 |
| Small systems, 60 evaluations | 0.057115 | 0.8420 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42187 |
| i16 | 20/20 | 0.056665 | 0.85617 |
| f32 | 20/20 | 0.001984 | 0.83194 |

### Component times for the tenth build

Instrumented wall times in seconds use the same categories as the
ninth build. On the tenth build all 24 profiles passed and the
largest unassigned interval was below 57 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 tenth | 42 original | 42 tenth | 63 original | 63 tenth | 136 original | 136 tenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.215 | 0.823 | 0.438 | 1.662 | 2.027 | 40.020 | 10.335 |
| Coulomb builds and solves | 0.560 | 0.318 | 0.943 | 0.707 | 2.631 | 1.236 | 23.321 | 3.847 |
| Density-fitting construction | 0.799 | 0.432 | 0.975 | 0.867 | 1.489 | 0.933 | 18.822 | 9.561 |
| Integral setup | 1.131 | 0.105 | 1.157 | 0.131 | 1.252 | 0.153 | 8.013 | 0.498 |
| Semilocal potential and grid setup | 2.532 | 0.438 | 2.391 | 1.054 | 5.038 | 2.521 | 17.793 | 7.768 |
| VV10 potential and gradient | 0.216 | 0.142 | 0.579 | 0.405 | 0.919 | 1.082 | 5.157 | 3.514 |
| Overlap and orbital solves | 0.718 | 0.179 | 1.166 | 0.284 | 1.930 | 0.539 | 14.915 | 2.215 |
| SCF updates and initial density | 0.285 | 0.339 | 0.307 | 0.412 | 0.439 | 0.637 | 1.013 | 1.369 |
| Core Hamiltonian and embedding | 0.177 | 0.035 | 0.172 | 0.050 | 0.236 | 0.081 | 1.759 | 0.256 |
| Semilocal gradient | 0.180 | 0.003 | 0.548 | 0.003 | 0.913 | 0.004 | 4.405 | 0.006 |
| Occupied fitting for forces | 0.083 | 0.054 | 0.147 | 0.016 | 0.513 | 0.041 | 8.429 | 0.806 |
| Rys derivatives including embedding | 0.162 | 0.102 | 0.451 | 0.249 | 1.057 | 0.477 | 13.723 | 2.028 |
| Other Coulomb and exchange forces | 0.473 | 0.247 | 0.630 | 0.341 | 0.985 | 0.872 | 9.859 | 2.900 |
| Other gradient and evaluation | 0.385 | 0.415 | 0.465 | 0.480 | 0.390 | 0.450 | 0.590 | 0.104 |
| Total | 8.619 | 3.025 | 10.752 | 5.438 | 19.454 | 11.054 | 167.818 | 45.207 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 15.000 | 14.500 | 12.000 |

PBS 9259224 ran the tests under prefix `022mja9z00fj1d807lk638qf`.
The run suffixes were `343z8a` through `343z8l`, `343z8m0` and `343z8m1`.
The `Maple58` source archive has SHA-256
`6967af19908cadfdd533c5cb0e676c70824f8ed2d5e641e801df030c0a2499e5`.
The 51 test and implementation files matched the checkout, with
sorted manifest hash
`77012bdcf804c7f1ba568856fbd06ff286d466ecd6081225cc8dd035dad8bc50`.
All 14 libraries matched a clean build (`CleanForge58`) on this node.

### Checks on 446 training geometries

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6963 | 49.042 | 51.500 |
| Second neutral | 192/192 | 0.001812 | 1.7656 | 67.935 | 70.248 |
| Charged | 110/110 | 0.004052 | 3.3751 | 38.871 | 41.139 |

Each panel ran once with 12 workers on PBS 9259224. The suffixes
were `343z90_Maple58`, `343z91_Maple58` and `343z92_Maple58`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

## Eleventh PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
52.87 s and 48 consecutive evaluations in 175.01 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Tenth | Eleventh | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 41.98 | 41.73 | 3.82× |
| Twelve cold workers, wall, s | 198.22 | 52.91 | 52.87 | 3.75× |
| Twelve cold workers, mean evaluation, s | 173.91 | 45.46 | 45.22 | 3.85× |
| Cold wall rate, frames per node-hour | 217.9 | 816.5 | 817.1 | 3.75× |
| Mean evaluation rate, frames per node-hour | 248.4 | 950.2 | 955.3 | 3.85× |
| Sustained wall rate, frames per node-hour | — | 989.1 | 987.4 | — |

The single-tile time includes 33.59 s in SCF, 7.32 s in the QM
gradient and 0.06 s in the MM gradient. It needed 12 cycles. All twelve cold workers needed 12 cycles here. In the
sustained run the mean evaluation time was 43.11 s. All 48 evaluations
took 12 cycles.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 21.19 s, with a range of
15.68 to 28.22 s. Including setup, they averaged 21.24 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the eleventh build

| Atoms | Workers per tile | Timed / total | Wall, s | Tenth per tile-hour | Eleventh per tile-hour | Eleventh per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 23.010 | 4,531.1 | 4,693.5 | 56,322 | 5.21× |
| 42 | 4 | 192 / 240 | 41.378 | 1,361.9 | 1,392.1 | 16,705 | 3.47× |
| 63 | 2 | 96 / 120 | 58.679 | 467.3 | 490.8 | 5,890 | 2.94× |
| 63 | 3 | 144 / 180 | 87.309 | — | 494.8 | 5,938 | 2.96× |

All 972 evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001843 meV/atom
and 1.034 meV/Å. These rates describe three repeated fixtures.
A stream of distinct structures varies in basis size and SCF cost.
The three-worker run has suffix `343zgcha_Oak75sW63`.

### Changes in the eleventh build

* A SYCL reduction ranks the auxiliary rows used to predict
  exchange. It sums squared scales in double precision and excludes
  the sentinel for empty blocks.
* For eligible restricted calculations with 1,024 to 1,600 basis
  functions, the occupied exchange calculation retains one FP64
  projection within a solve. It aligns the current occupied orbitals
  with the reference by an orthogonal rotation and applies the
  scaled split product to the difference. Each update uses the
  original reference. A SYCL kernel adds the correction and arranges
  the result for the next contraction. The gradient uses the original
  orbital frame. Large changes and limited memory use the dense path.
* On PVC the direct integral derivative kernel uses 512 threads per
  workgroup for up to 1,600 basis functions. The workgroup handles
  twice as many shell pairs with the same lanes per auxiliary shell.

### Numerical checks for the eleventh build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 99.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1826 | — |
| Iodomethane | 0.057115 | 0.7841 | — |
| Hexaaquamagnesium | 0.008617 | 0.2113 | — |
| Zinc complex | 0.017076 | 0.3495 | — |
| Iron quintet | 0.001793 | 0.0685 | — |
| Enzyme, one cold evaluation | 0.004874 | 2.8003 | — |
| Enzyme, twelve cold workers | 0.005545 | 2.9376 | — |
| Enzyme, sustained | 0.006125 | 2.8312 | 0.2256 |
| Enzyme, 24 displaced geometries | 0.008485 | 3.9337 | 0.4800 |
| Native and changed charges | 0.006692 | 3.4504 | 0.4263 |
| Small systems, 60 evaluations | 0.057115 | 0.8316 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42222 |
| i16 | 20/20 | 0.056665 | 0.85460 |
| f32 | 20/20 | 0.001984 | 0.85030 |

### Component times for the eleventh build

Instrumented wall times in seconds use the same categories as the
tenth build. On the eleventh build all 24 profiles passed and the
largest unassigned interval was below 57 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 eleventh | 42 original | 42 eleventh | 63 original | 63 eleventh | 136 original | 136 eleventh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.211 | 0.823 | 0.435 | 1.662 | 1.679 | 40.020 | 9.992 |
| Coulomb builds and solves | 0.560 | 0.309 | 0.943 | 0.679 | 2.631 | 1.171 | 23.321 | 3.829 |
| Density-fitting construction | 0.799 | 0.430 | 0.975 | 0.846 | 1.489 | 0.935 | 18.822 | 9.539 |
| Integral setup | 1.131 | 0.106 | 1.157 | 0.125 | 1.252 | 0.143 | 8.013 | 0.488 |
| Semilocal potential and grid setup | 2.532 | 0.441 | 2.391 | 1.014 | 5.038 | 2.447 | 17.793 | 7.725 |
| VV10 potential and gradient | 0.216 | 0.138 | 0.579 | 0.392 | 0.919 | 1.027 | 5.157 | 3.490 |
| Overlap and orbital solves | 0.718 | 0.176 | 1.166 | 0.263 | 1.930 | 0.482 | 14.915 | 2.197 |
| SCF updates and initial density | 0.285 | 0.355 | 0.307 | 0.377 | 0.439 | 0.569 | 1.013 | 1.332 |
| Core Hamiltonian and embedding | 0.177 | 0.039 | 0.172 | 0.047 | 0.236 | 0.077 | 1.759 | 0.250 |
| Semilocal gradient | 0.180 | 0.004 | 0.548 | 0.003 | 0.913 | 0.004 | 4.405 | 0.006 |
| Occupied fitting for forces | 0.083 | 0.054 | 0.147 | 0.016 | 0.513 | 0.040 | 8.429 | 0.802 |
| Rys derivatives including embedding | 0.162 | 0.084 | 0.451 | 0.212 | 1.057 | 0.432 | 13.723 | 2.054 |
| Other Coulomb and exchange forces | 0.473 | 0.250 | 0.630 | 0.307 | 0.985 | 0.820 | 9.859 | 2.877 |
| Other gradient and evaluation | 0.385 | 0.419 | 0.465 | 0.496 | 0.390 | 0.432 | 0.590 | 0.102 |
| Total | 8.619 | 3.017 | 10.752 | 5.213 | 19.454 | 10.258 | 167.818 | 44.684 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 15.000 | 14.500 | 12.000 |

PBS 9259224 ran the tests under prefix `022mja9z00fj1d807lk638qf`.
The run suffixes were `343zgca` through `343zgcl`, `343zgcm0` and `343zgcm1`.
The `Oak75s` source archive has SHA-256
`b9920acfe8c8ca0a7cc2fdc5fa6f768531e9018023ecf0ef3f8d97b3d6e56cec`.
The 51 test and implementation files matched the checkout, with
sorted manifest hash
`ffd54a3743f2d5af0ba3038f2587ebff220a301f6723602b4a557b17a68949c0`.
All 14 libraries matched a clean build (`CleanSlate75`) on this node.

### Training panel results for the eleventh build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6964 | 47.532 | 49.729 |
| Second neutral | 192/192 | 0.001812 | 1.7656 | 66.270 | 68.579 |
| Charged | 110/110 | 0.004052 | 3.3751 | 38.911 | 41.051 |

Each panel ran once with 12 workers on PBS 9259224. The suffixes
were `343zgd0_Oak75s`, `343zgd1_Oak75s` and `343zgd2_Oak75s`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

### Moving-grid check on the eleventh build

We explicitly enabled integration-grid response for this separate
compatibility test. The default benchmarks above use fixed grids.
All 120 evaluations converged on PBS 9259224 (`343zge_Oak75s`).
The geometry-only input file for the 20 centers had SHA-256
`64bfda240d5c8a8d319ecfe38758c313268eecd8baa977eb3dad60fe47770261`.

All 20 sampled derivatives passed at a step of 0.0008 bohr. The
maximum directional error was 2.072 × 10⁻⁶ hartree/bohr. Against
the published data, the mean absolute relative-energy error across
10 pairs was 0.0639 meV/atom. The mean absolute force-component
error across 1,350 components was 1.8385 meV/Å and the 99th percentile
was 9.4512 meV/Å. These results pass the sampled Gate 0 criteria.
**Zero of the 20 centers passed both absolute limits.** The median
absolute energy difference was 0.6116 meV/atom and the median maximum
force-component difference was 6.240 meV/Å.

## Twelfth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
48.51 s and 48 consecutive evaluations in 163.38 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Eleventh | Twelfth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 41.73 | 37.64 | 4.23× |
| Twelve cold workers, wall, s | 198.22 | 52.87 | 48.51 | 4.09× |
| Twelve cold workers, mean evaluation, s | 173.91 | 45.22 | 41.75 | 4.17× |
| Cold wall rate, frames per node-hour | 217.9 | 817.1 | 890.6 | 4.09× |
| Mean evaluation rate, frames per node-hour | 248.4 | 955.3 | 1034.7 | 4.17× |
| Sustained wall rate, frames per node-hour | — | 987.4 | 1057.6 | — |

The single-tile time includes 30.37 s in SCF, 6.27 s in the QM
gradient and 0.05 s in the MM gradient. The cold and sustained runs all took 12 cycles.
Mean evaluation time on the 48-frame run was 39.71 s.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 20.01 s, with a range of
14.55 to 27.10 s. Including setup, they averaged 20.06 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the twelfth build

| Atoms | Workers per tile | Timed / total | Wall, s | Eleventh per tile-hour | Twelfth per tile-hour | Twelfth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 21.912 | 4,693.5 | 4,928.9 | 59,147 | 5.47× |
| 42 | 4 | 192 / 240 | 40.611 | 1,392.1 | 1,418.4 | 17,020 | 3.54× |
| 63 | 2 | 96 / 120 | 59.140 | 490.8 | 487.0 | 5,844 | 2.91× |
| 63 | 3 | 144 / 180 | 90.264 | 494.8 | 478.6 | 5,743 | 2.86× |

All 972 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001764 meV/atom
and 1.107 meV/Å.

For 21 and 42 atoms the rates use six and four workers, respectively.
These are repeated fixtures. A stream of distinct geometries also
depends on the distribution of basis sizes and SCF cycle counts.

A separate check sampled free tile memory in one worker per tile at
intervals of about 28 ms. All 540 evaluations passed. The samples can
miss short peaks. These timings did not enter the throughput table.

| Atoms | Workers per tile | Evaluations | Lowest sampled free HBM, GB |
|---:|---:|---:|---:|
| 21 | 6 | 216 | 15.15 |
| 42 | 4 | 144 | 24.67 |
| 63 | 2 | 72 | 16.22 |
| 63 | 3 | 108 | 10.84 |

The memory checks used PBS 9260797 and suffixes
`343zjl9449x1z0_Cap182` through `343zjl9449x1z3_Cap182`.

### Changes in the twelfth build

* A native SYCL loop dispatches a complete set of semilocal grid
  panels, including AO evaluation, projection, FP64 density reduction,
  ωB97M-V evaluation and accumulation. It uses the same points and
  weights. The occupied path combines four projections in one matrix
  product. Gradient and unsupported paths keep their existing drivers.
* A C++ pass expands shell pairs into AO addresses and diagonal
  indices. The Coulomb engine groups nearby shell pairs and reuses
  radial work for products on one center. The integral derivative
  kernel collects Cartesian products with the same derivative
  before multiplying by their shared factor.
* The bounded FP64 VV10 kernel reuses the product of the two
  denominator factors in the derivatives for both points in a pair.
* On eligible large restricted systems, a separate queue can solve
  the first Fock eigenproblem while the geometry-dependent exchange
  fit is built. The fit uses the same signed range parameter as the
  subsequent contraction. An independent residual check guards the
  eigensolve. A build error also joins the pending solve.
* For late exchange updates, let H be a saved rounded projection and
  R the current projection after an orthogonal rotation in the occupied
  subspace. With M = (R + H)/2 and D = R − H, the updated product is
  HHᵀ + MDᵀ + DMᵀ. The implementation reuses HHᵀ and rescales D
  separately. It restores the orbital frame for the gradient.
  Memory limits and large rotations disable this update.
* On medium systems the optional FP64 reference is split into panels.
  The code rechecks available tile memory before reserving the panels.
  A failed reservation falls back to a full contraction. This addresses
  an allocation failure in an earlier three-worker profiling trial.
  Two regression tests inject failed allocations during exchange caching.
* The cold large-system convergence test also checks the last two
  orbital gradients together, to reduce the risk that the nuclear
  forces lag behind the SCF residual.


### Numerical checks for the twelfth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 107, with 22 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1628 | — |
| Iodomethane | 0.057115 | 0.7852 | — |
| Hexaaquamagnesium | 0.008617 | 0.2056 | — |
| Zinc complex | 0.017076 | 0.3507 | — |
| Iron quintet | 0.001793 | 0.0681 | — |
| Enzyme, one cold evaluation | 0.001188 | 2.5963 | — |
| Enzyme, twelve cold workers | 0.002169 | 2.7238 | — |
| Enzyme, sustained | 0.002968 | 2.6106 | 0.2475 |
| Enzyme, 24 displaced geometries | 0.011843 | 3.6678 | 0.3823 |
| Native and changed charges | 0.007474 | 3.4656 | 0.4151 |
| Small systems, 60 evaluations | 0.057115 | 0.8470 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42242 |
| i16 | 20/20 | 0.056665 | 0.86617 |
| f32 | 20/20 | 0.001984 | 0.83249 |

### Component times for the twelfth build

Instrumented wall times in seconds use the same categories as the
eleventh build. On the twelfth build all 24 profiles passed and the
largest unassigned interval was below 59 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 twelfth | 42 original | 42 twelfth | 63 original | 63 twelfth | 136 original | 136 twelfth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.209 | 0.823 | 0.449 | 1.662 | 1.407 | 40.020 | 9.618 |
| Coulomb builds and solves | 0.560 | 0.310 | 0.943 | 0.677 | 2.631 | 1.172 | 23.321 | 2.999 |
| Density-fitting construction | 0.799 | 0.436 | 0.975 | 0.850 | 1.489 | 0.927 | 18.822 | 9.138 |
| Integral setup | 1.131 | 0.102 | 1.157 | 0.125 | 1.252 | 0.144 | 8.013 | 0.528 |
| Semilocal potential and grid setup | 2.532 | 0.339 | 2.391 | 0.966 | 5.038 | 2.454 | 17.793 | 7.882 |
| VV10 potential and gradient | 0.216 | 0.120 | 0.579 | 0.342 | 0.919 | 0.906 | 5.157 | 3.094 |
| Overlap and orbital solves | 0.718 | 0.173 | 1.166 | 0.272 | 1.930 | 0.483 | 14.915 | 1.541 |
| SCF updates and initial density | 0.285 | 0.347 | 0.307 | 0.371 | 0.439 | 0.574 | 1.013 | 1.398 |
| Core Hamiltonian and embedding | 0.177 | 0.036 | 0.172 | 0.048 | 0.236 | 0.078 | 1.759 | 0.251 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.003 | 4.405 | 0.003 |
| Occupied fitting for forces | 0.083 | 0.052 | 0.147 | 0.016 | 0.513 | 0.040 | 8.429 | 0.816 |
| Rys derivatives including embedding | 0.162 | 0.084 | 0.451 | 0.209 | 1.057 | 0.414 | 13.723 | 1.972 |
| Other Coulomb and exchange forces | 0.473 | 0.238 | 0.630 | 0.318 | 0.985 | 0.812 | 9.859 | 2.295 |
| Other gradient and evaluation | 0.385 | 0.414 | 0.465 | 0.484 | 0.390 | 0.424 | 0.590 | 0.101 |
| Total | 8.619 | 2.863 | 10.752 | 5.130 | 19.454 | 9.838 | 167.818 | 41.637 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 15.000 | 14.500 | 12.000 |

PBS 9260064 ran the core and parity gate. PBS 9260797 ran the other tests.
Both used prefix `022mja9z00fj1d807lk638qf`.
The run suffixes were `343zjl9449x08a` through `343zjl9449x08l`, `343zjl9449x08m0` and `343zjl9449x08m1`.
The three-worker run used `343zjl9449x08ga_Brig175W63`.
The `Brig175` source archive has SHA-256
`7b7248e875a077ca18b82e7ad47ea4814c68681e823d8a3986227c50baa9f5dc`.
The 54 test and implementation files matched the checkout, with
sorted manifest hash
`60b66ed4eaa29cc25286999a75f01e475c7d01d9c4d232b28c3f7c3cc3d8d3a1`.
All 14 libraries matched a clean build (`CleanBrig175`) from PBS 9260064.

### Training panel results for the twelfth build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6984 | 46.122 | 48.336 |
| Second neutral | 192/192 | 0.001812 | 1.7806 | 63.728 | 65.883 |
| Charged | 110/110 | 0.004052 | 3.3756 | 38.052 | 40.201 |

Each panel ran once with 12 workers on PBS 9260797. The suffixes
were `343zjl9449x090_Brig175`, `343zjl9449x091_Brig175` and `343zjl9449x092_Brig175`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

## Thirteenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
45.38 s and 48 consecutive evaluations in 155.13 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Twelfth | Thirteenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 37.64 | 35.98 | 4.43× |
| Twelve cold workers, wall, s | 198.22 | 48.51 | 45.38 | 4.37× |
| Twelve cold workers, mean evaluation, s | 173.91 | 41.75 | 39.71 | 4.38× |
| Cold wall rate, frames per node-hour | 217.9 | 890.6 | 951.9 | 4.37× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1034.7 | 1087.8 | 4.38× |
| Sustained wall rate, frames per node-hour | — | 1057.6 | 1113.9 | — |

The single-tile time includes 28.69 s in SCF, 6.48 s in the QM
gradient and 0.05 s in the MM gradient. The cold and sustained runs all took 12 cycles.
Mean evaluation time on the 48-frame run was 38.10 s.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 19.99 s, with a range of
14.52 to 27.09 s. Including setup, they averaged 20.04 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the thirteenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Twelfth per tile-hour | Thirteenth per tile-hour | Thirteenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 21.896 | 4,928.9 | 4,932.4 | 59,189 | 5.48× |
| 42 | 4 | 192 / 240 | 40.422 | 1,418.4 | 1,425.0 | 17,100 | 3.55× |
| 63 | 2 | 96 / 120 | 53.479 | 487.0 | 538.5 | 6,462 | 3.22× |
| 63 | 3 | 144 / 180 | 81.397 | 478.6 | 530.7 | 6,369 | 3.17× |

All 972 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001768 meV/atom
and 2.233 meV/Å.

For 21 and 42 atoms the rates use six and four workers, respectively.
These are repeated fixtures. A stream of distinct geometries also
depends on the distribution of basis sizes and SCF cycle counts.

A separate check sampled free tile memory in one worker per tile at
intervals of about 28 ms. All 540 evaluations passed. The samples can
miss short peaks. These timings did not enter the throughput table.

| Atoms | Workers per tile | Evaluations | Lowest sampled free HBM, GB |
|---:|---:|---:|---:|
| 21 | 6 | 216 | 14.91 |
| 42 | 4 | 144 | 24.83 |
| 63 | 2 | 72 | 16.25 |
| 63 | 3 | 108 | 11.32 |

The memory checks used PBS 9260797 and suffixes
`343zjl9449y9pr0_Cap222` through `343zjl9449y9pr3_Cap222`.

### Changes in the thirteenth build

* For large restricted systems, a full-rank change of basis groups
  the auxiliary functions by the strength of their far field and by
  spatial proximity. The PVC kernel screens products in the rotated
  triangular solve. It bounds each omitted eight-term slice by
  1.25 × 10⁻⁹ in absolute value. The fit retains all auxiliary
  functions and maps the gradient back to the original basis.
  Coulomb fitting and fixed-geometry reuse keep their original paths.
* The exchange fit uses a separate scale for each group of four AO
  pairs in this basis. Larger groups caused a convergence failure on a
  displaced enzyme. The solver updates a fraction of the rows at the
  start of the fine grid and estimates the remaining exchange response.
  Full updates resume before convergence and gradient evaluation.
* On selected neutral, closed-shell molecules with short contacts,
  a small atomic charge response solve preconditions the DIIS step.
  The solver measures how much the density has changed in the overlap
  metric since the VV10 update. If that distance reaches 0.03 it
  refreshes VV10 and requires two energies with the updated potential.

Three rotations through all 12 tiles compared the exchange changes
against the twelfth build with instrumentation enabled. Mean fit time
fell from 8.98 to 7.11 s. The subsequent exchange contractions cost
9.68 s compared with 9.33 s. All 12 tiles improved overall, with
mean evaluation time falling from 41.18 to 40.24 s. The tests used
the same orbital basis and grid settings as the reference calculation.

### Numerical checks for the thirteenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 111, with 25 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1675 | — |
| Iodomethane | 0.057115 | 0.7713 | — |
| Hexaaquamagnesium | 0.008617 | 0.2260 | — |
| Zinc complex | 0.017076 | 0.3604 | — |
| Iron quintet | 0.001793 | 0.0684 | — |
| Enzyme, one cold evaluation | 0.001619 | 2.6786 | — |
| Enzyme, twelve cold workers | 0.001809 | 2.7276 | — |
| Enzyme, sustained | 0.002389 | 2.6735 | 0.2392 |
| Enzyme, 24 displaced geometries | 0.006577 | 3.7603 | 0.4721 |
| Native and changed charges | 0.007480 | 3.5174 | 0.4130 |
| Small systems, 60 evaluations | 0.057115 | 0.8602 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42191 |
| i16 | 20/20 | 0.056665 | 0.84358 |
| f32 | 20/20 | 0.001984 | 0.80992 |

We verified the 63-atom convergence change on 96 additional fixtures
with short contacts. All passed against separate restricted FP64
calculations with SCF tolerances of 10⁻¹⁰ for energy and 10⁻⁶ for the
orbital gradient. The maximum differences were
0.002245 meV/atom and 3.2194 meV/Å.
These synthetic stress tests include nuclear separations as short as
0.101 Å. The `contacts` option in [perturbations.py](perturbations.py)
reproduced all 96 geometry and atom-order hashes on Aurora.

Twelve additional repeats on enzyme displacements 6, 9 and 10 all
passed. The worst QM force difference was
3.9980 meV/Å.
The contact runs used suffixes `343zjl9449y9ps0_Point222` and
`343zjl9449y9pt0_Point222`. The enzyme repeats used
`343zjl9449y9ph_Point222`.

### Component times for the thirteenth build

Instrumented wall times in seconds use the same categories as the
twelfth build. On the thirteenth build all 24 profiles passed and the
largest unassigned interval was below 56 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 thirteenth | 42 original | 42 thirteenth | 63 original | 63 thirteenth | 136 original | 136 thirteenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.211 | 0.823 | 0.442 | 1.662 | 1.080 | 40.020 | 9.888 |
| Coulomb builds and solves | 0.560 | 0.312 | 0.943 | 0.682 | 2.631 | 1.093 | 23.321 | 3.082 |
| Density-fitting construction | 0.799 | 0.429 | 0.975 | 0.843 | 1.489 | 0.923 | 18.822 | 7.124 |
| Integral setup | 1.131 | 0.105 | 1.157 | 0.124 | 1.252 | 0.143 | 8.013 | 0.531 |
| Semilocal potential and grid setup | 2.532 | 0.339 | 2.391 | 0.961 | 5.038 | 1.963 | 17.793 | 7.793 |
| VV10 potential and gradient | 0.216 | 0.120 | 0.579 | 0.344 | 0.919 | 0.888 | 5.157 | 3.255 |
| Overlap and orbital solves | 0.718 | 0.175 | 1.166 | 0.257 | 1.930 | 0.475 | 14.915 | 1.727 |
| SCF updates and initial density | 0.285 | 0.348 | 0.307 | 0.384 | 0.439 | 1.330 | 1.013 | 1.435 |
| Core Hamiltonian and embedding | 0.177 | 0.035 | 0.172 | 0.048 | 0.236 | 0.078 | 1.759 | 0.247 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.003 | 4.405 | 0.004 |
| Occupied fitting for forces | 0.083 | 0.052 | 0.147 | 0.017 | 0.513 | 0.040 | 8.429 | 0.859 |
| Rys derivatives including embedding | 0.162 | 0.085 | 0.451 | 0.209 | 1.057 | 0.412 | 13.723 | 1.950 |
| Other Coulomb and exchange forces | 0.473 | 0.250 | 0.630 | 0.317 | 0.985 | 0.789 | 9.859 | 2.266 |
| Other gradient and evaluation | 0.385 | 0.403 | 0.465 | 0.491 | 0.390 | 0.432 | 0.590 | 0.096 |
| Total | 8.619 | 2.866 | 10.752 | 5.121 | 19.454 | 9.646 | 167.818 | 40.257 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 13.000 | 14.500 | 12.000 |

PBS 9260797 ran these tests on a single node with prefix `022mja9z00fj1d807lk638qf`.
The run suffixes were `343zjl9449y9pba` through `343zjl9449y9pbl`, `343zjl9449y9pbm0` and `343zjl9449y9pbm1`.
The three-worker run used `343zjl9449y9pbga_Point222W63`.
The `Point222` source archive has SHA-256
`1736842c9581e861509535d0b6e9196b0492873cbc94155068fdd32997e5b5dd`.
The 56 test and implementation files matched the checkout, with
sorted manifest hash
`431128a0ebf2bb4f3aeb7f7bf231b111e2198caa8f2f896492f2d96c2ff98caa`.
All 14 libraries matched a clean build (`CleanArc215`) from PBS 9260797.

### Training panel results for the thirteenth build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6963 | 45.761 | 47.947 |
| Second neutral | 192/192 | 0.001812 | 1.9000 | 63.251 | 65.397 |
| Charged | 110/110 | 0.004052 | 3.3756 | 37.494 | 39.670 |

Each panel ran once with 12 workers on PBS 9260797. The suffixes
were `343zjl9449y9q0_Point222`, `343zjl9449y9q1_Point222` and `343zjl9449y9q2_Point222`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

## Fourteenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
45.65 s and 48 consecutive evaluations in 153.36 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Thirteenth | Fourteenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 35.98 | 35.29 | 4.52× |
| Twelve cold workers, wall, s | 198.22 | 45.38 | 45.65 | 4.34× |
| Twelve cold workers, mean evaluation, s | 173.91 | 39.71 | 39.09 | 4.45× |
| Cold wall rate, frames per node-hour | 217.9 | 951.9 | 946.3 | 4.34× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1087.8 | 1105.3 | 4.45× |
| Sustained wall rate, frames per node-hour | — | 1113.9 | 1126.7 | — |

The single-tile time includes 28.05 s in SCF, 6.44 s in the QM
gradient and 0.05 s in the MM gradient. The cold and sustained runs all took 12 cycles.
Mean evaluation time on the 48-frame run was 37.60 s.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 19.72 s, with a range of
14.14 to 26.88 s. Including setup, they averaged 19.76 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the fourteenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Thirteenth per tile-hour | Fourteenth per tile-hour | Fourteenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 21.752 | 4,932.4 | 4,965.2 | 59,582 | 5.51× |
| 42 | 4 | 192 / 240 | 40.431 | 1,425.0 | 1,424.6 | 17,096 | 3.55× |
| 63 | 2 | 96 / 120 | 53.284 | 538.5 | 540.5 | 6,486 | 3.23× |
| 63 | 3 | 144 / 180 | 81.621 | 530.7 | 529.3 | 6,351 | 3.17× |

All 972 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001768 meV/atom
and 2.241 meV/Å.

For 21 and 42 atoms the rates use six and four workers, respectively.
These are repeated fixtures. A stream of distinct geometries also
depends on the distribution of basis sizes and SCF cycle counts.

### Changes in the fourteenth build

* The SYCL packing kernel transposes and quantizes blocks of
  three-center integrals in one pass. It preserves the existing scale
  groups, including partial blocks and unaligned starts.
* For a full occupied projection the exchange gradient now reads the
  existing sparse FP32 panel with a single matrix multiplication. Only
  the smaller occupied matrix changes layout.
* For small closed-shell molecules without embedding, the SYCL
  kernel assembles the hybrid potential and its energy traces together.
  It uses a saved core trace once, with the corresponding density,
  potential and core matrix.
* The fallback for an unsupported exchange transform now catches
  the SYCL allocation exceptions separately. The compatibility layer
  exposes a tuple of exception types. Nesting it in another tuple
  could hide the original failure.

Before the fallback fix, we exchanged the positions of `Point222` and
`Cove243` on all 12 tiles. They used the same paths as the thirteenth
and fourteenth builds on these inputs. With timing instrumentation,
the mean enzyme fit fell from 7.106 to 6.691 s. The mean evaluation
fell from 39.972 to 39.535 s. Ten of twelve tiles improved. In separate
packed comparisons, the mean tile rate for 21 atoms rose from 5,043
to 5,085. For 42 and 63 atoms the rates changed by less than 0.1%.
These paired runs used suffixes `343zjl9449z3ka0_Foil247` through
`343zjl9449z3kd1_Foil247`.

### Numerical checks for the fourteenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 115, with 25 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1782 | — |
| Iodomethane | 0.057115 | 0.7609 | — |
| Hexaaquamagnesium | 0.008617 | 0.2124 | — |
| Zinc complex | 0.017076 | 0.3546 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.001486 | 2.7017 | — |
| Enzyme, twelve cold workers | 0.002376 | 2.7819 | — |
| Enzyme, sustained | 0.002253 | 2.7080 | 0.2407 |
| Enzyme, 24 displaced geometries | 0.006638 | 3.7474 | 0.4764 |
| Native and changed charges | 0.006963 | 3.4577 | 0.4147 |
| Small systems, 60 evaluations | 0.057115 | 0.8369 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42238 |
| i16 | 20/20 | 0.056665 | 0.85887 |
| f32 | 20/20 | 0.001984 | 0.83419 |

### Component times for the fourteenth build

Instrumented wall times in seconds use the same categories as the
thirteenth build. On the fourteenth build all 24 profiles passed and the
largest unassigned interval was below 58 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 fourteenth | 42 original | 42 fourteenth | 63 original | 63 fourteenth | 136 original | 136 fourteenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.211 | 0.823 | 0.442 | 1.662 | 1.080 | 40.020 | 9.653 |
| Coulomb builds and solves | 0.560 | 0.315 | 0.943 | 0.689 | 2.631 | 1.091 | 23.321 | 3.070 |
| Density-fitting construction | 0.799 | 0.430 | 0.975 | 0.842 | 1.489 | 0.918 | 18.822 | 6.729 |
| Integral setup | 1.131 | 0.104 | 1.157 | 0.124 | 1.252 | 0.144 | 8.013 | 0.531 |
| Semilocal potential and grid setup | 2.532 | 0.340 | 2.391 | 0.974 | 5.038 | 1.979 | 17.793 | 7.815 |
| VV10 potential and gradient | 0.216 | 0.120 | 0.579 | 0.354 | 0.919 | 0.882 | 5.157 | 3.267 |
| Overlap and orbital solves | 0.718 | 0.179 | 1.166 | 0.262 | 1.930 | 0.476 | 14.915 | 1.705 |
| SCF updates and initial density | 0.285 | 0.331 | 0.307 | 0.349 | 0.439 | 1.341 | 1.013 | 1.399 |
| Core Hamiltonian and embedding | 0.177 | 0.035 | 0.172 | 0.047 | 0.236 | 0.077 | 1.759 | 0.246 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.003 | 4.405 | 0.004 |
| Occupied fitting for forces | 0.083 | 0.053 | 0.147 | 0.016 | 0.513 | 0.039 | 8.429 | 0.864 |
| Rys derivatives including embedding | 0.162 | 0.084 | 0.451 | 0.210 | 1.057 | 0.415 | 13.723 | 1.948 |
| Other Coulomb and exchange forces | 0.473 | 0.241 | 0.630 | 0.316 | 0.985 | 0.819 | 9.859 | 2.265 |
| Other gradient and evaluation | 0.385 | 0.405 | 0.465 | 0.491 | 0.390 | 0.434 | 0.590 | 0.097 |
| Total | 8.619 | 2.850 | 10.752 | 5.117 | 19.454 | 9.698 | 167.818 | 39.594 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 13.000 | 14.500 | 12.000 |

PBS 9260797 ran these tests on a single node with prefix `022mja9z00fj1d807lk638qf`.
The run suffixes were `343zjl9449z3la` through `343zjl9449z3ll`, `343zjl9449z3lm0` and `343zjl9449z3lm1`.
The three-worker run used `343zjl9449z3lga_Cove248W63`.
The `Cove248` source archive has SHA-256
`5e90909465689c8f47b164a0cf36ee8c447d0fc6f7d58910c58165aab4a24702`.
The 57 test and implementation files matched the checkout, with
sorted manifest hash
`58587f8f8425d241ff49a70301cfa08f3380352efa4aa9f0dff6c6ba6ad72117`.
All 14 libraries matched a clean build (`CleanLake237`) from PBS 9260797.

### Training panel results for the fourteenth build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6964 | 45.943 | 48.238 |
| Second neutral | 192/192 | 0.001812 | 1.7656 | 63.821 | 66.127 |
| Charged | 110/110 | 0.004052 | 3.3750 | 37.728 | 40.105 |

Each panel ran once with 12 workers on PBS 9260797. The suffixes
were `343zjl9449z3n0_Cove248`, `343zjl9449z3n1_Cove248` and `343zjl9449z3n2_Cove248`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

## Fifteenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
42.75 s and 48 consecutive evaluations in 143.80 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Fourteenth | Fifteenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 35.29 | 37.04 | 4.30× |
| Twelve cold workers, wall, s | 198.22 | 45.65 | 42.75 | 4.64× |
| Twelve cold workers, mean evaluation, s | 173.91 | 39.09 | 36.93 | 4.71× |
| Cold wall rate, frames per node-hour | 217.9 | 946.3 | 1010.4 | 4.64× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1105.3 | 1169.9 | 4.71× |
| Sustained wall rate, frames per node-hour | — | 1126.7 | 1201.7 | — |

The single-tile time includes 29.80 s in SCF, 6.43 s in the QM
gradient and 0.05 s in the MM gradient. The single evaluation took 12 cycles.
The 12 cold workers took 11 cycles on 12 frames.
On the 48-frame run the counts were 11 cycles on 48 frames.
Mean evaluation time on the 48-frame run was 35.33 s.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 19.70 s, with a range of
14.26 to 26.82 s. Including setup, they averaged 19.75 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the fifteenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Fourteenth per tile-hour | Fifteenth per tile-hour | Fifteenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 21.933 | 4,965.2 | 4,924.1 | 59,089 | 5.47× |
| 42 | 4 | 192 / 240 | 40.436 | 1,424.6 | 1,424.5 | 17,094 | 3.55× |
| 63 | 2 | 96 / 120 | 53.370 | 540.5 | 539.6 | 6,476 | 3.23× |
| 63 | 3 | 144 / 180 | 81.077 | 529.3 | 532.8 | 6,394 | 3.19× |

All 972 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001768 meV/atom
and 2.200 meV/Å.

For 21 and 42 atoms the rates use six and four workers, respectively.
These are repeated fixtures. A stream of distinct geometries also
depends on the distribution of basis sizes and SCF cycle counts.

On PBS 9261700 we rotated the previous build, this build and a second
response setting across all 12 tiles. The previous build averaged
39.10 s and this build 37.41 s in the instrumented runs.
The new build finished sooner on 12 of 12 tiles. The previous build
took 12 cycles and the new build 11 on every tile. The log suffixes
were `343zjl9449z3n43m0_Check280` through `343zjl9449z3n43m2_Check280`.

Across 24 displaced geometries the new build took 11 cycles on
22 inputs and 12 on the rest. The average time decreased by
3.03 s. The two displacement runs used different nodes.


### Changes in the fifteenth build

* The exchange fit sums error bounds over the contributing part of
  each triangular tile. It can skip more small products while preserving
  the same upper bound on the total omitted contribution to every entry.
  The original per-slice mask is still available for independent tests.
* For large restricted QM/MM calculations the solver now saves one
  s function per atom from the mixed-range exchange integrals.
  A SYCL kernel fits the linearized charge response to these functions.
  Duplicate AO pairs count once. Only the Fock matrix supplied to DIIS
  gets this correction. The unmodified physical Fock matrix supplies
  the convergence residual, energy and forces.
* When the response is active, the solver switches to the larger
  exchange update one step sooner and resumes full grid integration
  one step sooner. Convergence still requires two complete fine steps.
  The fixed-geometry and small-system paths keep their previous schedules.

### Numerical checks for the fifteenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 116, with 28 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1840 | — |
| Iodomethane | 0.057115 | 0.7581 | — |
| Hexaaquamagnesium | 0.008617 | 0.2352 | — |
| Zinc complex | 0.017076 | 0.3500 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.000174 | 0.8593 | — |
| Enzyme, twelve cold workers | 0.001642 | 1.0874 | — |
| Enzyme, sustained | 0.001090 | 1.2441 | 0.1525 |
| Enzyme, 24 displaced geometries | 0.006174 | 2.3232 | 0.5002 |
| Native and changed charges | 0.006955 | 3.5065 | 0.4153 |
| Small systems, 60 evaluations | 0.057115 | 0.8705 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42185 |
| i16 | 20/20 | 0.056665 | 0.86180 |
| f32 | 20/20 | 0.001984 | 0.82231 |

### Component times for the fifteenth build

Instrumented wall times in seconds use the same categories as the
fourteenth build. On the fifteenth build all 24 profiles passed and the
largest unassigned interval was below 59 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient.

| Work | 21 original | 21 fifteenth | 42 original | 42 fifteenth | 63 original | 63 fifteenth | 136 original | 136 fifteenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.211 | 0.823 | 0.435 | 1.662 | 1.114 | 40.020 | 8.318 |
| Coulomb builds and solves | 0.560 | 0.306 | 0.943 | 0.679 | 2.631 | 1.103 | 23.321 | 2.857 |
| Density-fitting construction | 0.799 | 0.433 | 0.975 | 0.842 | 1.489 | 0.931 | 18.822 | 6.275 |
| Integral setup | 1.131 | 0.102 | 1.157 | 0.124 | 1.252 | 0.143 | 8.013 | 0.530 |
| Semilocal potential and grid setup | 2.532 | 0.342 | 2.391 | 0.962 | 5.038 | 2.053 | 17.793 | 7.702 |
| VV10 potential and gradient | 0.216 | 0.120 | 0.579 | 0.349 | 0.919 | 0.904 | 5.157 | 3.276 |
| Overlap and orbital solves | 0.718 | 0.179 | 1.166 | 0.269 | 1.930 | 0.475 | 14.915 | 1.519 |
| SCF updates and initial density | 0.285 | 0.326 | 0.307 | 0.346 | 0.439 | 1.327 | 1.013 | 1.542 |
| Core Hamiltonian and embedding | 0.177 | 0.035 | 0.172 | 0.048 | 0.236 | 0.079 | 1.759 | 0.247 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.003 | 4.405 | 0.004 |
| Occupied fitting for forces | 0.083 | 0.053 | 0.147 | 0.016 | 0.513 | 0.040 | 8.429 | 0.860 |
| Rys derivatives including embedding | 0.162 | 0.084 | 0.451 | 0.212 | 1.057 | 0.417 | 13.723 | 1.933 |
| Other Coulomb and exchange forces | 0.473 | 0.241 | 0.630 | 0.318 | 0.985 | 0.820 | 9.859 | 2.274 |
| Other gradient and evaluation | 0.385 | 0.451 | 0.465 | 0.476 | 0.390 | 0.418 | 0.590 | 0.100 |
| Total | 8.619 | 2.886 | 10.752 | 5.076 | 19.454 | 9.827 | 167.818 | 37.435 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 13.000 | 14.500 | 11.000 |

Each job ran on a single node. Run names have prefix
`022mja9z00fj1d807lk638qf343zjl9449z3n40a`. PBS 9260797 ran the gate,
single and 12-tile tests, the sustained test and the main packed runs
(letters `a` through `f` and `h`). PBS 9261700 ran the counterfactuals,
the three-worker 63-atom test and the accuracy checks (`g`, `ga`, `i`
through `l`, `m0` and `m1`).
The `Tide278` source archive has SHA-256
`52f6de79e3ba7da69eb4b34d48ff654a69c1e0d4bc78ad659646f8a2c140b86a`.
The 58 test and implementation files matched the checkout, with
sorted manifest hash
`a0a01c1ae473af8453e6986aea19fb9357b7bd6bc117a089baa862487b1b3859`.
All 14 libraries matched a clean build (`CleanFrame273`) from PBS 9260797.

### Final source check for the fifteenth build

We removed one trailing blank line in `_exchange_metric.py` after
the timed run. The compiled Python code objects compared equal and
the other 57 files were byte-identical. All 14 shared libraries matched
the same clean build. On PBS 9261700 the final archive (`Quay291`)
passed the core and additional suites again, plus 10/10 parity
comparisons and 12/12 enzyme workers. The repeated cold single-tile
evaluation took 33.92 s. The full node took 43.35 s wall
and 36.99 s on average. Run names begin with
`022mja9z00fj1d807lk638qf343zjl9449z3n46` and end with
`a_Quay291gate`, `b_Quay291single` and `c_Quay291cert`.
The archive SHA-256 is
`83b2e624c9496ce46442bdffbace3153321303ed209a97b23c60ce921937db49`.
The sorted manifest hash is
`e7c8b1e969bdba2c5dc70a70dd9c0481465277e0d47bdd0c5a66d931db3e8762`.

### Training panel results for the fifteenth build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6964 | 45.696 | 47.994 |
| Second neutral | 192/192 | 0.001812 | 1.7655 | 63.421 | 65.592 |
| Charged | 110/110 | 0.004052 | 3.3753 | 37.450 | 39.720 |

Each panel ran once with 12 workers on PBS 9261700. The suffixes
were `343zjl9449z3n450_Tide278`, `343zjl9449z3n451_Tide278` and `343zjl9449z3n452_Tide278`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

## Sixteenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
42.98 s and 48 consecutive evaluations in 146.73 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Fifteenth | Sixteenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 37.04 | 33.51 | 4.76× |
| Twelve cold workers, wall, s | 198.22 | 42.75 | 42.98 | 4.61× |
| Twelve cold workers, mean evaluation, s | 173.91 | 36.93 | 36.54 | 4.76× |
| Cold wall rate, frames per node-hour | 217.9 | 1010.4 | 1005.2 | 4.61× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1169.9 | 1182.3 | 4.76× |
| Sustained wall rate, frames per node-hour | — | 1201.7 | 1177.7 | — |

The single-tile time includes 26.64 s in SCF, 6.04 s in the QM
gradient and 0.05 s in the MM gradient. The single evaluation took 11 cycles.
The 12 cold workers took 11 cycles on 12 frames.
On the 48-frame run the counts were 11 cycles on 35 frames, 12 cycles on 13 frames.
Mean evaluation time on the 48-frame run was 35.67 s.
All twelve workers needed an extra cycle on the fourth frame. Sustained
throughput was lower than in the preceding run. The fifteenth column
uses the original reported run of that build. A second cold run of the
same algorithm took 33.92 s, so the main improvement here is in packing.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 19.34 s, with a range of
14.05 to 26.37 s. Including setup, they averaged 19.38 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the sixteenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Fifteenth per tile-hour | Sixteenth per tile-hour | Sixteenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 1800 / 2160 | 97.678 | 4,924.1 | 5,528.4 | 66,340 | 6.14× |
| 42 | 4 | 192 / 240 | 37.100 | 1,424.5 | 1,552.5 | 18,631 | 3.87× |
| 63 | 2 | 96 / 120 | 50.403 | 539.6 | 571.4 | 6,857 | 3.42× |
| 63 | 3 | 144 / 180 | 76.474 | 532.8 | 564.9 | 6,779 | 3.38× |

All 2,700 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001768 meV/atom
and 2.200 meV/Å.

The 21-atom row pools five complete runs. Each used 72 workers and timed
five frames per worker after one warmup. The measured wall rates ranged
from 5,498.4 to 5,548.0 frames per tile-hour. The other
rows each cover a single run. Throughput on a stream of different
geometries also depends on basis sizes, spin and SCF convergence.

### Changes in the sixteenth build

* A new PVC implementation in C++ uses explicit SIMD to project the
  semilocal potential onto the occupied orbitals of small restricted
  systems. It splits the grid reduction into panels and accumulates
  in FP64. Unsupported dimensions use the existing matrix product.
* The exchange gradient now schedules nonempty shell pairs by angular
  momentum and contraction length. It preserves each pair and its
  auxiliary range. The original evaluation remains available for
  unsupported layouts.
* Under six workers per tile an earlier build failed once on the
  21-atom system. Two selections using a common occupation mask
  returned different lengths. The SYCL path now reads the occupations
  once and uses one index set for the coefficients and weights.
  A separate check with 72 workers compared 72,000 results to NumPy
  with zero differences. We excluded the failed build from all rates.

### Numerical checks for the sixteenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 119, with 28 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1656 | — |
| Iodomethane | 0.057115 | 0.7839 | — |
| Hexaaquamagnesium | 0.008617 | 0.2441 | — |
| Zinc complex | 0.017076 | 0.3525 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.000638 | 0.9928 | — |
| Enzyme, twelve cold workers | 0.000888 | 1.1012 | — |
| Enzyme, sustained | 0.001835 | 2.6704 | 0.2312 |
| Enzyme, 24 displaced geometries | 0.006352 | 2.3074 | 0.4825 |
| Native and changed charges | 0.007541 | 3.4731 | 0.4173 |
| Small systems, 60 evaluations | 0.057115 | 0.8441 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42277 |
| i16 | 20/20 | 0.056665 | 0.84848 |
| f32 | 20/20 | 0.001984 | 0.81405 |

### Component times for the sixteenth build

Instrumented wall times in seconds use the same categories as the
fifteenth build. On the sixteenth build all 24 profiles passed and the
largest unassigned interval was below 59 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient. The profiler now records scheduled
exchange derivatives with the other Rys kernels.

| Work | 21 original | 21 sixteenth | 42 original | 42 sixteenth | 63 original | 63 sixteenth | 136 original | 136 sixteenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.203 | 0.823 | 0.446 | 1.662 | 1.105 | 40.020 | 8.375 |
| Coulomb builds and solves | 0.560 | 0.310 | 0.943 | 0.692 | 2.631 | 1.098 | 23.321 | 2.892 |
| Density-fitting construction | 0.799 | 0.429 | 0.975 | 0.861 | 1.489 | 0.935 | 18.822 | 6.281 |
| Integral setup | 1.131 | 0.104 | 1.157 | 0.128 | 1.252 | 0.147 | 8.013 | 0.548 |
| Semilocal potential and grid setup | 2.532 | 0.358 | 2.391 | 0.781 | 5.038 | 1.667 | 17.793 | 7.723 |
| VV10 potential and gradient | 0.216 | 0.123 | 0.579 | 0.360 | 0.919 | 0.912 | 5.157 | 3.307 |
| Overlap and orbital solves | 0.718 | 0.180 | 1.166 | 0.275 | 1.930 | 0.481 | 14.915 | 1.506 |
| SCF updates and initial density | 0.285 | 0.323 | 0.307 | 0.345 | 0.439 | 1.345 | 1.013 | 1.623 |
| Core Hamiltonian and embedding | 0.177 | 0.034 | 0.172 | 0.047 | 0.236 | 0.078 | 1.759 | 0.252 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.003 | 4.405 | 0.004 |
| Occupied fitting for forces | 0.083 | 0.049 | 0.147 | 0.016 | 0.513 | 0.039 | 8.429 | 0.873 |
| Rys derivatives including embedding | 0.162 | 0.035 | 0.451 | 0.092 | 1.057 | 0.211 | 13.723 | 1.542 |
| Other Coulomb and exchange forces | 0.473 | 0.242 | 0.630 | 0.318 | 0.985 | 0.849 | 9.859 | 2.288 |
| Other gradient and evaluation | 0.385 | 0.417 | 0.465 | 0.460 | 0.390 | 0.428 | 0.590 | 0.102 |
| Total | 8.619 | 2.809 | 10.752 | 4.825 | 19.454 | 9.299 | 167.818 | 37.315 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 13.000 | 14.500 | 11.000 |

PBS 9261700 ran these checks on one node. The run prefix was
`022mja9z00fj1d807lk638qf343zjl9449z3n83ht`. The gate, cold and
full-node runs used `a`, `b` and `c`. Packing used `d`, `dqd`, `etd`,
`ftd`, `hud`, `e`, `f` and `ga`. The coefficient check was `am`.
The counterfactual, sustained and small-system checks used `g`, `h`
and `i`. The CPU comparison used `l`, displacements used `m0` and
`m1`, and the two updated profiles used `nmj` and `nmk`. A background
build used some CPU resources during the sustained test.
The earlier failure was `343zjl9449z3n83d_Harbor311P21`.

The `Pivot323` archive has SHA-256
`b8914daf32e8e88d8dc5ea6c1df8676184785067493b04a38163c6c3af776bce`.
The 60 implementation and test files matched the local checkout.
The sorted manifest hash was
`4e908bc90723435508824cad17b63df5952c483cae30b0a3ad695f611f2175be`.
All 14 libraries matched `CleanHarbor311`. The fix after that build
changed Python code and tests only.

### Training panel results for the sixteenth build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6974 | 43.449 | 45.793 |
| Second neutral | 192/192 | 0.001812 | 1.7658 | 61.242 | 63.727 |
| Charged | 110/110 | 0.004052 | 3.3752 | 36.447 | 38.784 |

Each panel ran once with 12 workers on PBS 9261700. The suffixes
were `343zjl9449z3n83htn0_Pivot323`, `343zjl9449z3n83htn1_Pivot323` and `343zjl9449z3n83htn2_Pivot323`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

## Seventeenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
40.83 s and 48 consecutive evaluations in 132.43 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Sixteenth | Seventeenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 33.51 | 32.07 | 4.97× |
| Twelve cold workers, wall, s | 198.22 | 42.98 | 40.83 | 4.85× |
| Twelve cold workers, mean evaluation, s | 173.91 | 36.54 | 34.39 | 5.06× |
| Cold wall rate, frames per node-hour | 217.9 | 1005.2 | 1058.0 | 4.85× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1182.3 | 1256.3 | 5.06× |
| Sustained wall rate, frames per node-hour | — | 1177.7 | 1304.9 | — |

The single-tile time includes 25.20 s in SCF, 6.05 s in the QM
gradient and 0.05 s in the MM gradient. The single evaluation took 11 cycles.
The 12 cold workers took 11 cycles on 12 frames.
On the 48-frame run the counts were 11 cycles on 48 frames.
Mean evaluation time on the 48-frame run was 32.55 s.
The full-node measurement uses the same 0.5 s interval between worker
starts as the original certification. The first and last workers start
about 5.5 s apart. The single-tile measurement excludes interpreter startup.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 18.82 s, with a range of
13.83 to 25.58 s. Including setup, they averaged 18.86 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the seventeenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Sixteenth per tile-hour | Seventeenth per tile-hour | Seventeenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 19.592 | 5,528.4 | 5,512.5 | 66,150 | 6.12× |
| 42 | 4 | 192 / 240 | 36.996 | 1,552.5 | 1,556.9 | 18,683 | 3.88× |
| 63 | 2 | 96 / 120 | 50.048 | 571.4 | 575.4 | 6,905 | 3.44× |
| 63 | 3 | 144 / 180 | 76.387 | 564.9 | 565.5 | 6,787 | 3.38× |

All 972 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001768 meV/atom
and 2.263 meV/Å.

Each row covers one run with one warmup per worker. The 21-atom
comparison in the preceding column pooled five runs. The 21- and
42-atom rates changed by less than 1%. The difference between two and
three workers per tile on 63 atoms still favors two workers.

### Changes in the seventeenth build

* A C++ spatial partition groups nearby quadrature points into panels
  for large restricted calculations. It permutes the existing points
  and weights together, including those for VV10.
* The sparse exchange projection on PVC uses matrix instructions
  directly. It keeps independent accumulators for the leading term and
  scaled residuals. The optional unrounded projection feeds the gradient.
* Two Python reference cycles could keep earlier SCF and density-fitting
  allocations alive. The DIIS class now releases its inputs at the end
  of the calculation. Exchange retries run after the previous contraction
  has released its buffers.

In a separate diagnostic with cyclic collection disabled, the 63-atom
calculation retained 18.06 GB until collection. With both fixes the free
HBM reading stayed unchanged to 0.001 GB across collection on 42, 63 and
136 atoms. All five monitored objects per calculation had expired. A
96-run diagnostic on earlier builds found 12 evaluations with insufficient
memory for the charge preconditioner. Each took 12 cycles. Three of the
remaining 84 also took 12 cycles. These checks used the original memory
reserve and do not assume every frame will take 11 cycles.

### Numerical checks for the seventeenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 122, with 28 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1737 | — |
| Iodomethane | 0.057115 | 0.7832 | — |
| Hexaaquamagnesium | 0.008617 | 0.2271 | — |
| Zinc complex | 0.017076 | 0.3568 | — |
| Iron quintet | 0.001793 | 0.0685 | — |
| Enzyme, one cold evaluation | 0.002313 | 0.8865 | — |
| Enzyme, twelve cold workers | 0.002723 | 0.9272 | — |
| Enzyme, sustained | 0.003014 | 1.0575 | 0.2147 |
| Enzyme, 24 displaced geometries | 0.007342 | 2.1843 | 0.4372 |
| Native and changed charges | 0.007468 | 3.4970 | 0.4168 |
| Small systems, 60 evaluations | 0.057115 | 0.8395 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42224 |
| i16 | 20/20 | 0.056665 | 0.84574 |
| f32 | 20/20 | 0.001984 | 0.83362 |

### Component times for the seventeenth build

Instrumented wall times in seconds use the same categories as the
sixteenth build. On the seventeenth build all 24 profiles passed and the
largest unassigned interval was below 59 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient. Scheduled exchange derivatives contribute
to the Rys row. A separate build ran on a subset of host cores during
some diagnostics after the sustained run. The cold, packed and sustained
measurements preceded it.

| Work | 21 original | 21 seventeenth | 42 original | 42 seventeenth | 63 original | 63 seventeenth | 136 original | 136 seventeenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.200 | 0.823 | 0.440 | 1.662 | 1.088 | 40.020 | 7.614 |
| Coulomb builds and solves | 0.560 | 0.320 | 0.943 | 0.711 | 2.631 | 1.163 | 23.321 | 2.950 |
| Density-fitting construction | 0.799 | 0.433 | 0.975 | 0.868 | 1.489 | 0.935 | 18.822 | 6.245 |
| Integral setup | 1.131 | 0.104 | 1.157 | 0.128 | 1.252 | 0.155 | 8.013 | 0.552 |
| Semilocal potential and grid setup | 2.532 | 0.350 | 2.391 | 0.802 | 5.038 | 1.758 | 17.793 | 6.770 |
| VV10 potential and gradient | 0.216 | 0.121 | 0.579 | 0.378 | 0.919 | 0.921 | 5.157 | 3.205 |
| Overlap and orbital solves | 0.718 | 0.173 | 1.166 | 0.288 | 1.930 | 0.538 | 14.915 | 1.579 |
| SCF updates and initial density | 0.285 | 0.318 | 0.307 | 0.373 | 0.439 | 1.482 | 1.013 | 1.096 |
| Core Hamiltonian and embedding | 0.177 | 0.034 | 0.172 | 0.051 | 0.236 | 0.079 | 1.759 | 0.265 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.003 | 4.405 | 0.005 |
| Occupied fitting for forces | 0.083 | 0.051 | 0.147 | 0.016 | 0.513 | 0.039 | 8.429 | 0.848 |
| Rys derivatives including embedding | 0.162 | 0.035 | 0.451 | 0.091 | 1.057 | 0.211 | 13.723 | 1.577 |
| Other Coulomb and exchange forces | 0.473 | 0.237 | 0.630 | 0.353 | 0.985 | 0.866 | 9.859 | 2.333 |
| Other gradient and evaluation | 0.385 | 0.418 | 0.465 | 0.457 | 0.390 | 0.452 | 0.590 | 0.110 |
| Total | 8.619 | 2.796 | 10.752 | 4.959 | 19.454 | 9.691 | 167.818 | 35.148 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 13.000 | 14.500 | 11.000 |

PBS 9261700 ran these checks on one node. The run prefix was
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfa`. The gate, cold and
full-node runs used `a`, `b` and `c`. Packing used `d`, `e`, `f` and
`ga`. The counterfactual, sustained and small-system checks used
`g`, `h` and `i`. The two profiles used `j` and `k`. The CPU comparison
used `l` and displacements used `m0` and `m1`. The memory diagnostics
used suffixes `343zjl9449z3n83htzaz0_Watch336` and
`343zjl9449z3n83htzec0_Trace342`.

The `Release342` archive has SHA-256
`166f722007176c51e47c0529c350a3a693f7e4fde2016f25729d8ad46fb6592c`.
All 63 implementation and test files matched the local checkout.
The sorted manifest hash was
`c742699eef9ebb22e8b0d95b096e9a6c0c52ed74b85db4d6914d4d4741bc3e42`.
All 14 libraries matched `CleanPilot334`. Only Python code and tests
changed between that build and this checkpoint.

### Training panel results for the seventeenth build

We also ran 446 distinct structures from the three additional panels in the
[label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels).
Only geometry, charge and spin inputs were available to the workers.
All passed against independent FP64 controls. Only 2 met both limits
against the published labels. The training split supplied the inputs.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6984 | 42.772 | 44.975 |
| Second neutral | 192/192 | 0.001812 | 1.8662 | 60.118 | 62.407 |
| Charged | 110/110 | 0.004052 | 3.3752 | 36.804 | 39.133 |

Each panel ran once with 12 workers on PBS 9261700. The suffixes
were `343zjl9449z3n83htzfb0_Release342`, `343zjl9449z3n83htzfb1_Release342`
and `343zjl9449z3n83htzfb2_Release342`. These runs used
one worker per tile. The timings include the imbalance in work
among tiles and are separate from the packed throughput measurements.

### Effect of launch timing

We repeated the cold test on the same node using the unmodified
`cert_12tile_worker.py`. Each row shows an entire launch, including
startup. The first row repeats the result from the comparison above.
All 60 worker results below passed in 11 cycles apiece.

| Delay between launches, s | First to last start, s | Mean evaluation, s | Wall, s | Frames per node-hour |
|---:|---:|---:|---:|---:|
| 0.50 | 5.525 | 34.39 | 40.83 | 1058.0 |
| 0.00 | 0.004 | 35.46 | 37.46 | 1153.1 |
| 0.04 | 0.466 | 35.02 | 36.97 | 1168.7 |
| 0.50 | 5.529 | 34.47 | 40.85 | 1057.6 |
| 0.00 | 0.004 | 35.29 | 37.12 | 1163.7 |

With no deliberate delay, the two runs together reached
1158.4 frames per node-hour. Relative
to the two launches with the original 0.5 s spacing, the rate increased
by 9.5%.
The individual evaluations took longer with simultaneous starts.
The gain comes from reducing the time between launches. A separate
one-tile repeat took 32.16 s for the evaluation and 33.33 s
including startup. The five repeats used PBS 9261700 with prefix
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcc` and suffixes `0` through `4`.

## Eighteenth PVC checkpoint

On the enzyme the 12-tile node completed 12 cold evaluations in
39.80 s and 48 consecutive evaluations in 125.82 s. Each evaluation
starts from its own initial density. All comparisons here use the
project reference. The [independent label audit](COMPATIBILITY.md)
still rules out treating these calculations as interchangeable with
the published OMol25 labels.

| Measurement | Original | Seventeenth | Eighteenth | Speedup over original |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 32.07 | 30.34 | 5.25× |
| Twelve cold workers, wall, s | 198.22 | 40.83 | 39.80 | 4.98× |
| Twelve cold workers, mean evaluation, s | 173.91 | 34.39 | 33.18 | 5.24× |
| Cold wall rate, frames per node-hour | 217.9 | 1058.0 | 1085.3 | 4.98× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1256.3 | 1301.8 | 5.24× |
| Sustained wall rate, frames per node-hour | — | 1304.9 | 1373.3 | — |

The single-tile time includes 23.76 s in SCF, 5.75 s in the QM
gradient and 0.06 s in the MM gradient. All 61 enzyme evaluations took 11 cycles.
Mean evaluation time on the 48-frame run was 31.19 s.
The full-node measurement uses the same 0.5 s interval between worker
starts as the original certification. The first and last workers start
about 5.5 s apart. The single-tile measurement excludes interpreter startup.

For fixed geometry all 12 native fields and 60 charge changes passed.
On changed fields, SCF and gradients averaged 18.47 s, with a range of
13.50 to 24.96 s. Including setup, they averaged 18.51 s. Half charge,
vacuum, random, local and quadrupole changes needed 6, 7, 5, 4 and
2 cycles respectively on each tile.

### Packed throughput on the eighteenth build

| Atoms | Workers per tile | Timed / total | Wall, s | Seventeenth per tile-hour | Eighteenth per tile-hour | Eighteenth per node-hour | Speedup over original |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 19.376 | 5,512.5 | 5,573.9 | 66,887 | 6.19× |
| 42 | 4 | 192 / 240 | 36.340 | 1,556.9 | 1,585.0 | 19,021 | 3.95× |
| 63 | 2 | 96 / 120 | 49.287 | 575.4 | 584.3 | 7,012 | 3.49× |
| 63 | 3 | 144 / 180 | 74.883 | 565.5 | 576.9 | 6,923 | 3.45× |

All 972 packed evaluations passed, including warmups. No worker ran out
of HBM. The largest absolute differences were 0.001817 meV/atom
and 2.226 meV/Å.

Each row covers one run with one warmup per worker. The 21-atom
comparison in the preceding column pooled five runs. The 21- and
42-atom rates increased by 1.1% and 1.8% respectively. These small
differences should be interpreted cautiously given run-to-run variation. The difference between two and
three workers per tile on 63 atoms still favors two workers.

### Changes in the eighteenth build

* A blocked FP64 Cholesky factorization replaces the device POTRF for
  the fixed-geometry Coulomb and exchange metrics. Each factor must
  reconstruct every lower-triangular entry of the input within a scaled
  residual tolerance. A failed numerical check triggers a host factorization
  on the original matrix, followed by another check. A failed host pivot
  uses the existing linear-dependence threshold with a checked eigensolve.
* A tighter bound on the terms in the large exchange transform reduces
  work within the previous screening allowance. The projection stays in FP64.
* Nonlocal pair accumulation shares the weighted energy term across
  derivatives. The fixed-grid assembly weights spherical orbitals directly.
  When a four-plane cache does not fit, eligible large gradients can reuse
  two FP64 projections from the same density within the existing memory
  reserve. The two densities in SCF and gradient integration stay independent.
* Large restricted calculations use smaller panels of 4,096 points for
  the fine grid. Every integration point, weight and requested grid level
  is preserved.

A three-way crossover compared Rill387, its predecessor with the same
checked solver, and the seventeenth build once per tile. All 36 enzyme
runs passed in 11 cycles. Rill387 took 33.68 s on average compared with
34.16 s on the seventeenth build and was faster on 11 of 12 tiles.
Compared with the guarded predecessor it cut the three-center build from
4.51 s to 4.20 s on average. These profiles include instrumentation.

### Numerical checks for the eighteenth build

The two certification scripts passed 10/10 and 12/12. The core
SYCL suite passed 69 tests and the additional suite passed 129, with 44 subtests.
The table shows maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1907 | — |
| Iodomethane | 0.057115 | 0.7726 | — |
| Hexaaquamagnesium | 0.008617 | 0.2158 | — |
| Zinc complex | 0.017076 | 0.3591 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.002775 | 0.7665 | — |
| Enzyme, twelve cold workers | 0.002858 | 0.8718 | — |
| Enzyme, sustained | 0.003449 | 1.0421 | 0.2791 |
| Enzyme, 24 displaced geometries | 0.007988 | 2.1645 | 0.4777 |
| Native and changed charges | 0.007107 | 3.4811 | 0.4154 |
| Small systems, 60 evaluations | 0.057115 | 0.8441 | — |

An independent PySCF calculation on CPU compared the same 20
small-system geometries with fixed quadrature weights and full
auxiliary-basis response for each path.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42228 |
| i16 | 20/20 | 0.056665 | 0.86251 |
| f32 | 20/20 | 0.001984 | 0.82050 |

### Component times for the eighteenth build

Instrumented wall times in seconds use the same categories as the
seventeenth build. On the eighteenth build all 24 profiles passed and the
largest unassigned interval was below 62 microseconds. The original
63-atom profiles failed the force test. Their timings only describe
the original cost. See the [original profile details](#fourth-pvc-checkpoint)
for the evaluation boundaries. The semilocal potential includes the
fused portion of its gradient. Scheduled exchange derivatives contribute
to the Rys row. A standalone kernel build started as the two-worker
63-atom run ended and overlapped the three-worker experiment.

| Work | 21 original | 21 eighteenth | 42 original | 42 eighteenth | 63 original | 63 eighteenth | 136 original | 136 eighteenth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exchange and predictors | 0.919 | 0.198 | 0.823 | 0.433 | 1.662 | 1.060 | 40.020 | 7.488 |
| Coulomb builds and solves | 0.560 | 0.218 | 0.943 | 0.713 | 2.631 | 1.157 | 23.321 | 3.179 |
| Density-fitting construction | 0.799 | 0.424 | 0.975 | 0.832 | 1.489 | 0.927 | 18.822 | 5.788 |
| Integral setup | 1.131 | 0.104 | 1.157 | 0.123 | 1.252 | 0.142 | 8.013 | 0.529 |
| Semilocal potential and grid setup | 2.532 | 0.349 | 2.391 | 0.769 | 5.038 | 1.675 | 17.793 | 6.273 |
| VV10 potential and gradient | 0.216 | 0.110 | 0.579 | 0.268 | 0.919 | 0.728 | 5.157 | 2.573 |
| Overlap and orbital solves | 0.718 | 0.177 | 1.166 | 0.258 | 1.930 | 0.466 | 14.915 | 1.562 |
| SCF updates and initial density | 0.285 | 0.360 | 0.307 | 0.357 | 0.439 | 1.338 | 1.013 | 1.058 |
| Core Hamiltonian and embedding | 0.177 | 0.034 | 0.172 | 0.048 | 0.236 | 0.077 | 1.759 | 0.239 |
| Semilocal gradient | 0.180 | 0.002 | 0.548 | 0.002 | 0.913 | 0.002 | 4.405 | 0.004 |
| Occupied fitting for forces | 0.083 | 0.051 | 0.147 | 0.016 | 0.513 | 0.039 | 8.429 | 0.841 |
| Rys derivatives including embedding | 0.162 | 0.035 | 0.451 | 0.090 | 1.057 | 0.210 | 13.723 | 1.554 |
| Other Coulomb and exchange forces | 0.473 | 0.237 | 0.630 | 0.320 | 0.985 | 0.772 | 9.859 | 2.274 |
| Other gradient and evaluation | 0.385 | 0.405 | 0.465 | 0.513 | 0.390 | 0.444 | 0.590 | 0.103 |
| Total | 8.619 | 2.705 | 10.752 | 4.742 | 19.454 | 9.037 | 167.818 | 33.466 |
| Mean cycles | 10.500 | 10.000 | 8.000 | 11.000 | 12.500 | 13.000 | 14.500 | 11.000 |

PBS 9263456 ran these checks on one node. The run prefix was
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfclzrcz`. The gate, cold and
full-node runs used `a`, `b` and `c`. Packing used `d`, `e`, `f` and
`ga`. The counterfactual, sustained and small-system checks used
`g`, `h` and `i`. The two profiles used `j` and `k`. The CPU comparison
used `l` and displacements used `m0` and `m1`.
The crossover used the same prefix with suffixes `czz20_Match393`,
`czz21_Match393` and `czz22_Match393`.

An earlier certification on PBS 9263213 stopped after two GPU read
faults at startup. The other ten workers stalled. An isolated kernel
trial immediately beforehand had failed a synthetic check. The cause
of the GPU faults is unresolved. Neither run contributed to the times
above. We repeated the full certification on a fresh allocation using
the same engine. The failed run ended in `zfclzrc_Rill387cert`.

The staged Rill387 source archive on Aurora has SHA-256
`01f2c219428df4a32ae407063a123747adcd0f9bb06e8b0372a2f93537a3af4a`.
The sorted manifest of all 65 implementation and test files has SHA-256
`5c507232c234b9c4997324f06faaf4f3366b51f727ba6e470ed2a040fad6131c`.
All files matched the checkout. All 14 libraries matched the clean
ahead-of-time build.

### Training panel results for the eighteenth build

The 446 distinct structures in the three additional training panels
from the [label audit](COMPATIBILITY.md#expanded-comparison-with-published-labels)
all passed against independent FP64 calculations. Only 2 of those
same predictions met both limits against the published labels.

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6952 | 41.981 | 44.169 |
| Second neutral | 192/192 | 0.001812 | 1.8977 | 58.635 | 60.872 |
| Charged | 110/110 | 0.004052 | 3.3750 | 35.026 | 37.180 |

One worker ran per tile on PBS 9263456. Each received only geometry,
charge and spin inputs. These panel times include differences in work
among tiles. The run suffixes were `343zjl9449z3n83htzfclzs0_Rill387`,
`343zjl9449z3n83htzfclzs1_Rill387` and `343zjl9449z3n83htzfclzs2_Rill387`.

### Repeated metric checks for the eighteenth build

We repeated the 42-atom case in 576 fresh processes with four workers
per tile. All 1,152 Coulomb and exchange factors passed reconstruction
on the device. The input and factor digests were identical across all
576 repetitions for each metric. No host retry was needed. Maximum
errors were 0.000866 meV/atom and 0.4144 meV/Å.

An earlier experimental build had produced an erroneous converged frame
at this concurrency. Separate repeats found intermittent incorrect
factors from the device POTRF on identical inputs. The original frame
did not record the factors, so its cause remains uncertain. We retained
both reconstruction checks on every run. These 576 instrumented checks
used PBS 9263456 with suffixes `343zjl9449z3n83htzfclzt0_Safe395`
and `343zjl9449z3n83htzfclzt1_Safe395`.

## Nineteenth PVC checkpoint

Pane420 completed 48 consecutive enzyme evaluations in 124.93 s
on one Aurora node. That gives **1,383.1 frames per node-hour**.
All 61 cold and sustained evaluations took 11 SCF cycles. The six-system
reference is the project's FP64 calculation. The
[comparison with published labels](COMPATIBILITY.md) remains a separate
test of dataset compatibility.

| 136-atom QM/MM | Starting build | Eighteenth | Nineteenth | Speedup from start |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 30.34 | 30.10 | 5.30× |
| Twelve cold workers, wall, s | 198.22 | 39.80 | 39.45 | 5.02× |
| Twelve cold workers, mean evaluation, s | 173.91 | 33.18 | 32.81 | 5.30× |
| Cold wall rate, frames per node-hour | 217.9 | 1,085.3 | 1,095.0 | 5.02× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1,301.8 | 1,316.6 | 5.30× |
| Sustained wall rate, frames per node-hour | — | 1,373.3 | 1,383.1 | — |

The single evaluation used 23.58 s for SCF and 5.70 s and
0.06 s for the QM and MM gradients. The measured single-process
wall was 31.39 s. The 12-worker wall includes the original staggered
launches. Mean evaluation time across the sustained run was
30.94 s. Each evaluation used the default settings.

The fixed-geometry test passed 72/72. On the 60 changed fields, SCF and
gradients averaged 18.40 s, with a range of 13.47 to 24.71 s.
Including setup, the incremental mean was 18.44 s.

### Changes in the nineteenth build

* The restricted fixed-grid VV10 calculation can store two FP64 planes per
  occupied orbital in place of four. It keeps the orbital value and a
  weighted derivative for reuse within a single density. The original
  memory checks still apply. An optional cache allocation failure
  triggers recomputation. If optional pair scratch is unavailable, the
  ordered FP64 pair calculation runs instead.
* The large exchange update covers the lower triangle with three
  rectangles. Aligning the first two widths to 256 reduces unused work
  above the diagonal. The exchange fit, screened products, quadrature
  and SCF acceptance tests are unchanged.

The two builds ran once on each of the 12 tiles with order reversed
on alternate tiles. All 24 instrumented calculations passed. Pane420
was faster on 11 tiles. The paired median reduction was
0.298 s overall, 0.179 s for exchange and 0.098 s for
nonlocal integration excluding pair accumulation. These medians
describe individual phases and need not sum to the overall reduction.

### Packed throughput on the nineteenth build

| Atoms | Workers per tile | Timed / all | Wall, s | Eighteenth per tile-hour | Per tile-hour | Per node-hour | Speedup from start |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 19.357 | 5,573.9 | 5,579.3 | 66,951 | 6.20× |
| 42 | 4 | 192 / 240 | 36.459 | 1,585.0 | 1,579.9 | 18,958 | 3.94× |
| 63 | 2 | 96 / 120 | 49.477 | 584.3 | 582.1 | 6,985 | 3.48× |
| 63 | 3 | 144 / 180 | 75.323 | 576.9 | 573.5 | 6,882 | 3.43× |

All 972 evaluations passed including warmups, with no device memory
failures. The largest differences from FP64 were
0.001827 meV/atom and 2.2436 meV/Å. Each rate changed by less than
1% from the previous build. Two workers per tile remained faster than
three on the 63-atom molecule.

### Numerical checks for the nineteenth build

The certification scripts passed 10/10 and 12/12. The core SYCL suite
passed 69 tests. The additional suite passed 131 tests and 44 subtests.
The table lists maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1691 | — |
| Iodomethane | 0.057115 | 0.7741 | — |
| Hexaaquamagnesium | 0.008617 | 0.2433 | — |
| Zinc complex | 0.017076 | 0.3595 | — |
| Iron quintet | 0.001793 | 0.0687 | — |
| Enzyme, one cold evaluation | 0.002149 | 0.8447 | — |
| Enzyme, twelve cold workers | 0.002443 | 0.8872 | — |
| Enzyme, sustained | 0.002652 | 1.0651 | 0.2080 |
| Enzyme, 24 displaced geometries | 0.007420 | 2.1395 | 0.4245 |
| Native and changed charges | 0.006637 | 3.5059 | 0.4410 |
| Small systems, 60 evaluations | 0.057115 | 0.8525 | — |

The independent CPU comparison used 20 geometries from the five small
systems and included auxiliary-basis response.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42249 |
| i16 | 20/20 | 0.056665 | 0.86225 |
| f32 | 20/20 | 0.001984 | 0.83075 |

### Component times for the nineteenth build

Mean exclusive seconds per frame from synchronized profiles. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 54 microseconds per frame.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.200 | 0.434 | 1.054 | 7.388 |
| Coulomb builds and solves | 0.229 | 0.718 | 1.154 | 3.182 |
| Density-fitting construction | 0.426 | 0.831 | 0.929 | 5.770 |
| Integral setup | 0.102 | 0.123 | 0.143 | 0.532 |
| Semilocal potential and grid setup | 0.350 | 0.763 | 1.676 | 6.265 |
| VV10 potential and gradient | 0.105 | 0.258 | 0.715 | 2.485 |
| Overlap and orbital solves | 0.175 | 0.284 | 0.466 | 1.386 |
| SCF updates and initial density | 0.358 | 0.355 | 1.352 | 1.067 |
| Core Hamiltonian and embedding | 0.034 | 0.047 | 0.074 | 0.244 |
| Semilocal gradient | 0.002 | 0.002 | 0.002 | 0.004 |
| Occupied fitting for forces | 0.050 | 0.016 | 0.040 | 0.842 |
| Rys derivatives including embedding | 0.035 | 0.089 | 0.209 | 1.532 |
| Other Coulomb and exchange forces | 0.239 | 0.300 | 0.782 | 2.321 |
| Other gradient and evaluation | 0.415 | 0.494 | 0.432 | 0.102 |
| Total | 2.720 | 4.712 | 9.029 | 33.120 |
| Mean cycles | 10.000 | 11.000 | 13.000 | 11.000 |

### Training panel results for the nineteenth build

All 446 distinct geometries passed against independent FP64 controls.
Only 2 met both limits against their published labels. The inputs
contained geometry, charge and spin only. These are the three
additional training panels in the [label audit](COMPATIBILITY.md).

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6954 | 41.965 | 44.128 |
| Second neutral | 192/192 | 0.001812 | 1.9140 | 58.879 | 61.073 |
| Charged | 110/110 | 0.004052 | 3.3750 | 35.126 | 37.289 |

### Reproducing the nineteenth build

All runs used one node under PBS 9263456. The run prefix for the
certification was `022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm0ezw`. The gate,
single and full-node tests used `a`, `b` and `c`. Packing used `d`, `e`,
`f` and `ga`. Changed fields used `g`, sustained throughput `h`, small
systems `i`, profiles `j` and `k`, CPU comparisons `l` and displacements
`m0` and `m1`. Two standalone compiles on separate cores overlapped
the small-system and CPU comparisons. The throughput runs were isolated.
Training used one worker per tile with the last prefix character
changed from `w` to `x`, followed by `0_Pane420`, `1_Pane420` or
`2_Pane420`. The paired profiles ended in `343zjl9449z3n83htzfcm0dzzze0_Compare420`
and `343zjl9449z3n83htzfcm0dzzze1_Compare420`.

The staged source archive had SHA-256
`f1e0fefd8e49528ae5d51ffa66042a6e648f24ef08f32724e9b75f003de341b7`.
All 65 implementation and test files matched the checkout, with
sorted manifest SHA-256
`3c97286104adb2a90a5e225405e5c125810f7b5d4df2cf9896273faec5641bed`.
All 14 libraries matched the clean ahead-of-time build.

## Twentieth PVC checkpoint

Cairn486 completed 48 consecutive enzyme evaluations in 119.85 s
on one Aurora node. That gives **1,441.8 frames per node-hour**.
All 61 cold and sustained evaluations took 11 SCF cycles. The six-system
reference is the project's FP64 calculation. The
[comparison with published labels](COMPATIBILITY.md) remains a separate
test of dataset compatibility.

| 136-atom QM/MM | Starting build | Nineteenth | Twentieth | Speedup from start |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 30.10 | 29.02 | 5.49× |
| Twelve cold workers, wall, s | 198.22 | 39.45 | 37.86 | 5.24× |
| Twelve cold workers, mean evaluation, s | 173.91 | 32.81 | 31.28 | 5.56× |
| Cold wall rate, frames per node-hour | 217.9 | 1,095.0 | 1,141.0 | 5.24× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1,316.6 | 1,381.1 | 5.56× |
| Sustained wall rate, frames per node-hour | — | 1,383.1 | 1,441.8 | — |

The single evaluation used 22.51 s for SCF and 5.68 s and
0.05 s for the QM and MM gradients. The measured single-process
wall was 30.24 s. The 12-worker wall includes the original staggered
launches. Mean evaluation time across the sustained run was
29.51 s. Each evaluation used the default settings.

The fixed-geometry test passed 72/72. On the 60 changed fields, SCF and
gradients averaged 18.47 s, with a range of 13.42 to 25.14 s.
Including setup, the incremental mean was 18.51 s.

### Changes in the twentieth build

* The SYCL integration kernels project the four AO components together
  for large occupied spaces. Short projections use a separate FP64
  kernel when the grid and orbital dimensions fit. Large full matrix
  builds group nine products into four calls, retaining all residual terms.
  Density accumulation uses fewer barriers and preserves the order of
  the FP64 reduction. VV10 processes more rows per stripe as the remaining
  pair count falls, using the same scratch space.
* The exchange gradient contracts the fitted density in FP64 and writes
  active AO pairs directly in Rys order. Smaller eligible fits can use the existing single
  precision path. The large rotated fit uses a wider gather.
* The integral fill clears only ranges that require accumulation. A
  CPU worker prepares radial data for the large rotated fit. A checked
  change of coordinates reduces work in the triangular product. If the
  transformation is ill-conditioned the original coordinates stay in use.
* The coarse exchange preconditioner for the rotated fit uses leading
  products on a suffix covering at most 40% of rows and 2% of the sum of
  squared scales. This weight is a selection heuristic. Fine-grid
  prediction uses the standard four-step schedule. Convergence still
  requires consecutive full builds.
* The restricted solver checks how far the density has moved since it
  formed the VV10 potential. When needed it refreshes the potential
  before accepting convergence. After a refresh, the acceptance check
  uses a tighter density threshold. This reduced the maximum force
  error on a triply charged test molecule from 5.495 to 2.404 meV/Å
  across 12 replays. The functional, basis and grids are unchanged.

The two builds ran once on each of the 12 tiles with order reversed
on alternate tiles. All 24 instrumented calculations passed. Cairn486
was faster on 12 tiles. The paired median reduction was
1.685 s overall, 0.185 s for exchange and 1.117 s for
semilocal integration. These medians
describe individual phases and need not sum to the overall reduction.

### Packed throughput on the twentieth build

| Atoms | Workers per tile | Timed / all | Wall, s | Nineteenth per tile-hour | Per tile-hour | Per node-hour | Speedup from start |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 19.153 | 5,579.3 | 5,638.9 | 67,667 | 6.26× |
| 42 | 4 | 192 / 240 | 35.166 | 1,579.9 | 1,638.0 | 19,655 | 4.08× |
| 63 | 2 | 96 / 120 | 48.173 | 582.1 | 597.8 | 7,174 | 3.58× |
| 63 | 3 | 144 / 180 | 74.413 | 573.5 | 580.5 | 6,967 | 3.47× |

All 972 evaluations passed including warmups, with no device memory
failures. The largest differences from FP64 were
0.001780 meV/atom and 2.4092 meV/Å. Two workers per tile were faster than three on the 63-atom molecule.

The packed rates omit one warmup per worker. The following estimates
include worker startup, warmup and shutdown. Timestamps have one-second
resolution. Only frames after warmup count toward useful throughput.
Longer jobs can amortize startup over more frames.

| Atoms | Workers per tile | Timed frames | Driver wall, s | Useful frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 | 37 | 35,027 |
| 42 | 4 | 192 | 53 | 13,042 |
| 63 | 2 | 96 | 67 | 5,158 |
| 63 | 3 | 144 | 102 | 5,082 |

### Numerical checks for the twentieth build

The certification scripts passed 10/10 and 12/12. The core SYCL suite
passed 69 tests. The additional suite passed 143 tests and 60 subtests.
The table lists maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1677 | — |
| Iodomethane | 0.057115 | 0.7869 | — |
| Hexaaquamagnesium | 0.008617 | 0.2433 | — |
| Zinc complex | 0.017076 | 0.3665 | — |
| Iron quintet | 0.001793 | 0.0687 | — |
| Enzyme, one cold evaluation | 0.002883 | 0.9944 | — |
| Enzyme, twelve cold workers | 0.003802 | 1.0176 | — |
| Enzyme, sustained | 0.004096 | 1.1385 | 0.2255 |
| Enzyme, 24 displaced geometries | 0.009092 | 2.4719 | 0.4242 |
| Native and changed charges | 0.006911 | 3.5337 | 0.4409 |
| Small systems, 60 evaluations | 0.057115 | 0.8701 | — |

The independent CPU comparison used 20 geometries from the five small
systems and included auxiliary-basis response.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42214 |
| i16 | 20/20 | 0.056665 | 0.85625 |
| f32 | 20/20 | 0.001984 | 0.82048 |

### Component times for the twentieth build

Mean exclusive seconds per frame from synchronized profiles. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 58 microseconds per frame.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.207 | 0.434 | 1.050 | 7.139 |
| Coulomb builds and solves | 0.233 | 0.742 | 1.206 | 3.223 |
| Density-fitting construction | 0.432 | 0.842 | 0.916 | 5.213 |
| Integral setup | 0.107 | 0.126 | 0.146 | 0.544 |
| Semilocal potential and grid setup | 0.352 | 0.670 | 1.816 | 5.298 |
| VV10 potential and gradient | 0.109 | 0.258 | 0.703 | 2.475 |
| Overlap and orbital solves | 0.184 | 0.290 | 0.494 | 1.426 |
| SCF updates and initial density | 0.376 | 0.379 | 1.448 | 1.113 |
| Core Hamiltonian and embedding | 0.035 | 0.051 | 0.076 | 0.249 |
| Semilocal gradient | 0.002 | 0.002 | 0.002 | 0.004 |
| Occupied fitting for forces | 0.050 | 0.015 | 0.040 | 0.871 |
| Rys derivatives including embedding | 0.036 | 0.090 | 0.210 | 1.544 |
| Other Coulomb and exchange forces | 0.133 | 0.224 | 0.392 | 2.330 |
| Other gradient and evaluation | 0.406 | 0.487 | 0.449 | 0.107 |
| Total | 2.663 | 4.611 | 8.947 | 31.536 |
| Mean cycles | 10.000 | 11.000 | 13.500 | 11.000 |

### Training panel results for the twentieth build

All 446 distinct geometries passed against independent FP64 controls.
Only 2 met both limits against their published labels. The inputs
contained geometry, charge and spin only. These are the three
additional training panels in the [label audit](COMPATIBILITY.md).

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6952 | 40.456 | 42.593 |
| Second neutral | 192/192 | 0.001812 | 1.8850 | 56.502 | 58.642 |
| Charged | 110/110 | 0.004052 | 2.9887 | 34.478 | 36.639 |

The additional [768-singlet panel](COMPATIBILITY.md#fixed-grid-check-on-768-new-singlets)
passed 768/768 against FP64. Maximum errors were
0.009473 meV/atom and 2.4203 meV/Å.
The previous 17.98 meV/Å outlier measured 1.310 meV/Å.
This is development evidence because that outlier informed the VV10
refresh criterion.

The experimental mixed-size pool assigned up to six workers per tile,
with 192 geometries at each memory limit. It took 210.009 s for
evaluation and 212.486 s including startup and shutdown. That is
13,012 verified frames per node-hour on this mix. The run ID was
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1ziar_Observe486` on PBS 9263550.
The pool and engine fingerprint was
`091dca633e42974c8455aa893e86bd0ebff7212d03c42e9f19dbb1fb31f0fa40`.

### Reproducing the twentieth build

Each run used one node. PBS 9263456 ran certification and training.
PBS 9263550 ran the additional timing and stress tests. The prefix for the
certification was `022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1zef`. The gate,
single and full-node tests used `a`, `b` and `c`. For the remaining
benchmarks the prefix was `022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1zfb`. Packing used `d`, `e`,
`f` and `ga`. Changed fields used `g`, sustained throughput `h`, small
systems `i`, profiles `j` and `k`, CPU comparisons `l` and displacements
`m0` and `m1`. The node ran only one GPU benchmark at a time.
Compilations on reserved CPU cores overlapped parts of the gate,
full-node, training and timing runs. Training used one worker per tile and prefix
`022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1zeg`, followed by `0_Cairn486`, `1_Cairn486` or
`2_Cairn486`. The paired profiles ended in `343zjl9449z3n83htzfcm1zfd0_Pair489`
and `343zjl9449z3n83htzfcm1zfd1_Pair489`.

The staged source archive had SHA-256
`801663aebcbe401f1dcda126a223d23586cf29853777f4b0e6a41d7d03ab3d48`.
All 66 implementation and test files matched the checkout, with
sorted manifest SHA-256
`a228f58f43a654d2e12f9942fc02975d8dd11437c997f76d380e58f28f7f4cd3`.
All 14 libraries matched the clean ahead-of-time build.

## Twenty-first PVC checkpoint

Isle564 completed 48 consecutive enzyme evaluations in 104.27 s
on one Aurora node. That gives **1,657.2 frames per node-hour**.
All 61 cold and sustained evaluations took 11 SCF cycles. The six-system
reference is the project's FP64 calculation. The
[comparison with published labels](COMPATIBILITY.md) remains a separate
test of dataset compatibility.

| 136-atom QM/MM | Starting build | Twentieth | Twenty-first | Speedup from start |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 29.02 | 25.30 | 6.30× |
| Twelve cold workers, wall, s | 198.22 | 37.86 | 34.86 | 5.69× |
| Twelve cold workers, mean evaluation, s | 173.91 | 31.28 | 27.70 | 6.28× |
| Cold wall rate, frames per node-hour | 217.9 | 1,141.0 | 1,239.4 | 5.69× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1,381.1 | 1,559.7 | 6.28× |
| Sustained wall rate, frames per node-hour | — | 1,441.8 | 1,657.2 | — |

The single evaluation used 20.50 s for SCF and 4.11 s and
0.05 s for the QM and MM gradients. The measured single-process
wall was 26.54 s. The 12-worker wall includes the original staggered
launches. Mean evaluation time across the sustained run was
25.71 s. Each evaluation used the default settings.

The fixed-geometry test passed 72/72. On the 60 changed fields, SCF and
gradients averaged 16.57 s, with a range of 11.65 to 23.34 s.
Including setup, the incremental mean was 16.61 s.

### Where the time went

Relative to the previous build, the sustained rate increased by
14.94%. The following changes contributed.

* The exchange calculation evaluates selected three-center integrals
  and their derivatives with contracted Boys recurrences. It retains
  the earlier integral code for unsupported shell classes. The fitting
  step applies a triangular transform to the symmetric occupied pairs
  before expanding back into the Cartesian basis for forces.
* The exchange gradient groups requested rows into short runs. The
  installed projection matched the earlier calculation bit for bit on
  188,660,704,860 projected values from 1,572 blocks. The final solve
  still uses the original split-precision terms and summation order.
* The semilocal gradient evaluates directional second derivatives.
  Each block stores four AO planes and three partial sums per sixteen
  points instead of ten AO planes. Sorting large grids by nearby nuclear
  centers changes which points share a block. It preserves coordinates,
  weight signs, owners and the screening threshold.
* The first concurrent Fock diagonalization pads projected dimensions
  from 3,072 through 4,096 to a multiple of 256 to reduce numerical
  retries. Every result still has to pass the eigenvector and residual
  checks. The precise cause of the earlier device failures is unknown.

To isolate the final force changes, we compared Isle564 with the
intermediate Surf557 build on each tile, alternating which build ran
first. All 24 calculations passed. Isle564 was faster on
12/12 tiles. The median paired savings were
0.200 s overall and 0.196 s for the QM gradient.
Mean SCF times differed by 0.003 s.

### Packed throughput on the twenty-first build

| Atoms | Workers per tile | Timed / all | Wall, s | Twentieth per tile-hour | Per tile-hour | Per node-hour | Speedup from start |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 18.307 | 5,638.9 | 5,899.5 | 70,794 | 6.55× |
| 42 | 4 | 192 / 240 | 31.888 | 1,638.0 | 1,806.3 | 21,676 | 4.50× |
| 63 | 2 | 96 / 120 | 44.061 | 597.8 | 653.6 | 7,844 | 3.91× |
| 63 | 3 | 144 / 180 | 70.157 | 580.5 | 615.8 | 7,389 | 3.68× |

All 972 evaluations passed including warmups, with no device memory
failures. The largest differences from FP64 were
0.001833 meV/atom and 2.5169 meV/Å. Two workers per tile were faster than three on the 63-atom molecule.

The packed rates omit one warmup per worker. The following estimates
include worker startup, warmup and shutdown. Timestamps have one-second
resolution. Only frames after warmup count toward useful throughput.
Longer jobs can amortize startup over more frames.

| Atoms | Workers per tile | Timed frames | Driver wall, s | Useful frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 | 35 | 37,029 |
| 42 | 4 | 192 | 50 | 13,824 |
| 63 | 2 | 96 | 63 | 5,486 |
| 63 | 3 | 144 | 96 | 5,400 |

### Numerical checks for the twenty-first build

The certification scripts passed 10/10 and 12/12. The core SYCL suite
passed 69 tests. The additional suite passed 156 tests and 60 subtests.
The table lists maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1910 | — |
| Iodomethane | 0.057115 | 0.7208 | — |
| Hexaaquamagnesium | 0.008617 | 0.2238 | — |
| Zinc complex | 0.017076 | 0.3659 | — |
| Iron quintet | 0.001793 | 0.0686 | — |
| Enzyme, one cold evaluation | 0.007850 | 1.0491 | — |
| Enzyme, twelve cold workers | 0.008303 | 1.0963 | — |
| Enzyme, sustained | 0.008421 | 1.2547 | 0.2140 |
| Enzyme, 24 displaced geometries | 0.011066 | 2.4292 | 0.4139 |
| Native and changed charges | 0.006516 | 3.5133 | 0.4450 |
| Small systems, 60 evaluations | 0.057115 | 0.8555 | — |

The independent CPU comparison used 20 geometries from the five small
systems and included auxiliary-basis response.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42262 |
| i16 | 20/20 | 0.056665 | 0.87074 |
| f32 | 20/20 | 0.001984 | 0.82906 |

### Component times for the twenty-first build

Mean exclusive seconds per frame from synchronized profiles. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 63 microseconds per frame.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.209 | 0.410 | 0.996 | 6.709 |
| Coulomb builds and solves | 0.228 | 0.733 | 1.163 | 3.285 |
| Density-fitting construction | 0.428 | 0.855 | 0.917 | 4.398 |
| Integral setup | 0.100 | 0.120 | 0.140 | 0.532 |
| Semilocal potential and grid setup | 0.342 | 0.605 | 1.523 | 5.175 |
| VV10 potential and gradient | 0.111 | 0.255 | 0.698 | 2.415 |
| Overlap and orbital solves | 0.188 | 0.269 | 0.482 | 0.999 |
| SCF updates and initial density | 0.359 | 0.362 | 1.458 | 1.097 |
| Core Hamiltonian and embedding | 0.036 | 0.049 | 0.073 | 0.247 |
| Semilocal gradient | 0.002 | 0.002 | 0.002 | 0.003 |
| Occupied fitting for forces | 0.052 | 0.017 | 0.040 | 0.600 |
| Rys derivatives including embedding | 0.008 | 0.011 | 0.016 | 0.090 |
| Other Coulomb and exchange forces | 0.183 | 0.291 | 0.528 | 2.349 |
| Other gradient and evaluation | 0.398 | 0.498 | 0.445 | 0.107 |
| Total | 2.644 | 4.477 | 8.481 | 28.006 |
| Mean cycles | 10.000 | 11.000 | 13.000 | 11.000 |

### Training panel results for the twenty-first build

All 446 distinct geometries passed against independent FP64 controls.
Only 2 met both limits against their published labels. The inputs
contained geometry, charge and spin only. These are the three
additional training panels in the [label audit](COMPATIBILITY.md).

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6952 | 39.077 | 41.371 |
| Second neutral | 192/192 | 0.001812 | 1.7634 | 54.325 | 56.613 |
| Charged | 110/110 | 0.004052 | 3.0103 | 33.789 | 36.046 |

### Mixed throughput on the twenty-first build

Each job used all 12 tiles. The scheduler assigned up to six workers
per tile according to memory demand. Each worker evaluated independent
inputs. The first row repeats the three training panels above as one
batch. The other rows use the disjoint sets described in the
[label audit](COMPATIBILITY.md). These runs check the current code on
known inputs. The first 768-frame set informed solver development.

The wall clock starts before the program copies the inputs and verifies
their checksums. It ends after worker shutdown and process exit. It
excludes queue time, package staging and compilation. All rows passed
identity, checkpoint, occupancy, finite-output and FP64 checks.
Energy and force columns show the largest absolute differences.

| Inputs | FP64 passes | meV/atom | meV/Å | Evaluation, s | Pool, s | Full wall, s | Frames per node-hour |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed training | 446/446 | 0.004052 | 2.9994 | 100.53 | 103.24 | 103.53 | 15,509 |
| First 768 | 768/768 | 0.009473 | 2.4234 | 196.57 | 199.14 | 199.31 | 13,872 |
| Second 768 | 768/768 | 0.004447 | 4.2102 | 199.82 | 202.45 | 202.63 | 13,645 |
| Neutral pairs | 384/384 | 0.001949 | 1.6926 | 66.24 | 69.06 | 69.27 | 19,956 |

The neutral set comprises 192 same-composition pairs. Their relative
energy ordering agreed with FP64 in 192/192 cases. The mean absolute
gap error was 0.003592 meV per pair and the maximum was
0.029070 meV. The smallest absolute reference gap was
1.18342 meV. On the 64 pairs with matching inferred bonding
graphs the mean and maximum were 0.001720 and
0.011225 meV. The other pairs can include different
connectivities. These figures do not establish interchangeability with
published OMol25 labels.

### Validation record for the twenty-first build

PBS 9264314 used prefix `022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1zjhz`.
The following suffixes identify the measurements.

| Suffix family | Measurement |
|---|---|
| `sa`, `sb`, `sc`, `sh` | Tests and parity, single worker, twelve workers and sustained |
| `sd0` | Installed force projection check |
| `td`, `te`, `tf`, `tga` | Packed systems including the three-worker trial |
| `tg`, `ti`, `tj`, `tk`, `tl` | Changed MM fields, displaced coordinates, enzyme and gas profiles, CPU check |
| `tm0`, `tm1`, `u0`, `u1` | Small systems and paired force comparison |
| `v0` to `v2` | Three training panels |
| `w0` to `w3` | Mixed batches with checkpoint verification |

The isolated build took 742 s. It used source archive SHA-256
`19328e93bfa92c2076d161989a2a0cdc999433ec2843b20d0134268c5831ae58`.
The 72 source and test files matched the checkout. The sorted manifest
SHA-256 was
`32b1d7e276015caca5dda104bc5cd7c19a15fb2fc98f41710cc9397a425442ec`.
All 14 libraries matched the clean build.
The generated integral and derivative headers matched the Aurora
compiler inputs byte for byte in two separate local runs. All 85 local
benchmark, audit and recovery tests passed. The four mixed runs shared
engine identifier
`1dfb2dbd82176a85d93158a96b13e0eab27e39ab309c3e18da37996e8a9494f2`.

A 63-atom experimental crossover before integration timed out on
one of twelve tiles. Its cause remains unresolved. A monitored rerun
passed all 144 evaluations. The packed numbers above come from new
runs of the installed build. A separate experimental change to
quadrature accumulation produced a failed SCF in one test. We could not reproduce the failure or
attribute it to a specific cause. This build excludes that experiment.

## Twenty-second PVC checkpoint

Pine600 completed 48 consecutive enzyme evaluations in 102.05 s
on one Aurora node. That gives **1,693.3 frames per node-hour**.
All 48 sustained frames took 11 SCF cycles. One of the twelve cold
workers needed 12 cycles, which increased the cold wall time even
though mean evaluation time fell. The single cold run took 11 cycles. The six-system
reference is the project's FP64 calculation. The
[comparison with published labels](COMPATIBILITY.md) remains a separate
test of dataset compatibility.

| 136-atom QM/MM | Starting build | Twenty-first | Twenty-second | Speedup from start |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 25.30 | 24.81 | 6.42× |
| Twelve cold workers, wall, s | 198.22 | 34.86 | 36.30 | 5.46× |
| Twelve cold workers, mean evaluation, s | 173.91 | 27.70 | 27.43 | 6.34× |
| Cold wall rate, frames per node-hour | 217.9 | 1,239.4 | 1,190.2 | 5.46× |
| Mean evaluation rate, frames per node-hour | 248.4 | 1,559.7 | 1,575.1 | 6.34× |
| Sustained wall rate, frames per node-hour | — | 1,657.2 | 1,693.3 | — |

The single evaluation used 20.27 s for SCF, 3.86 s for the QM
gradient and 0.05 s for the MM gradient. The single-process
wall was 26.08 s. The 12-worker wall includes the original staggered
launches. Mean evaluation time across the sustained run was
25.18 s. Each evaluation used the default settings.

The fixed-geometry test passed 72/72. On the 60 changed fields, SCF and
gradients averaged 15.38 s, with a range of 10.53 to 22.05 s.
Including setup, the incremental mean was 15.42 s.

### What changed in the twenty-second build

* The fixed-grid VV10 calculation combines two pointwise response
  fields to recover the integrated pair energy by homogeneity. It
  preserves the original local energy density for callers that need it.
  The native preparation retains signed weights and point order.
* Coulomb and exchange gradients now evaluate the auxiliary metric
  derivative directly. They share a kernel but retain distinct
  operators. The Coulomb call reads a vector. The exchange call reads
  the symmetric occupied Gram matrix. On the enzyme this avoids moving
  a 529 MB matrix. Unsupported inputs use the earlier implementation.
* The exchange fit groups similar auxiliary functions within each
  32-row panel before applying the existing absolute screening bound.
  The Coulomb calculation reorders density contractions to reduce
  memory traffic. Both keep the reference arithmetic for unsupported
  layouts.
* The fixed-geometry evaluator can reuse the semilocal gradient from
  the last fine integration when the occupied factors still match.
  A new geometry or density requires a fresh calculation.

The sustained rate increased by 2.18% over Isle564. A second
comparison alternated the two builds on each tile. All 24 calculations
passed. Pine600 was faster on 12/12 tiles. The median paired savings
were 0.347 s overall and 0.072 s for the QM gradient.
Mean SCF time changed by -0.277 s. Cycle counts matched on
12/12 tiles.

### Packed throughput on the twenty-second build

| Atoms | Workers per tile | Timed / all | Wall, s | Twenty-first per tile-hour | Per tile-hour | Per node-hour | Speedup from start |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 17.976 | 5,899.5 | 6,007.9 | 72,094 | 6.67× |
| 42 | 4 | 192 / 240 | 31.392 | 1,806.3 | 1,834.9 | 22,019 | 4.57× |
| 63 | 2 | 96 / 120 | 43.471 | 653.6 | 662.5 | 7,950 | 3.96× |
| 63 | 3 | 144 / 180 | 68.803 | 615.8 | 627.9 | 7,535 | 3.76× |

All 972 evaluations passed including warmups, with no device memory
failures. The largest differences from FP64 were
0.001845 meV/atom and 2.2555 meV/Å. Two workers per tile were faster than three on the 63-atom molecule.

The packed rates omit one warmup per worker. The following estimates
include worker startup, warmup and shutdown. Timestamps have one-second
resolution. Only frames after warmup count toward useful throughput.
Longer jobs can amortize startup over more frames.

| Atoms | Workers per tile | Timed frames | Driver wall, s | Useful frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 | 34 | 38,118 |
| 42 | 4 | 192 | 49 | 14,106 |
| 63 | 2 | 96 | 62 | 5,574 |
| 63 | 3 | 144 | 95 | 5,457 |

### Numerical checks for the twenty-second build

The certification scripts passed 10/10 and 12/12. The core SYCL suite
passed 69 tests. The additional suite passed 162 tests and 60 subtests.
The table lists maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1862 | — |
| Iodomethane | 0.057115 | 0.7806 | — |
| Hexaaquamagnesium | 0.008617 | 0.2425 | — |
| Zinc complex | 0.017076 | 0.3660 | — |
| Iron quintet | 0.001793 | 0.0679 | — |
| Enzyme, one cold evaluation | 0.008116 | 1.0250 | — |
| Enzyme, twelve cold workers | 0.008625 | 1.1230 | — |
| Enzyme, sustained | 0.008954 | 1.2363 | 0.1892 |
| Enzyme, 24 displaced geometries | 0.011976 | 2.4509 | 0.4113 |
| Native and changed charges | 0.006259 | 3.5169 | 0.4424 |
| Small systems, 60 evaluations | 0.057115 | 0.8604 | — |

The independent CPU comparison used 20 geometries from the five small
systems and included auxiliary-basis response.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42224 |
| i16 | 20/20 | 0.056665 | 0.84124 |
| f32 | 20/20 | 0.001984 | 0.84574 |

### Component times for the twenty-second build

Each cell compares mean exclusive seconds from the original build
and Pine600, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 74 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.207 | 0.823 → 0.413 | 1.662 → 0.999 | 40.020 → 6.740 |
| Coulomb builds and solves | 0.560 → 0.233 | 0.943 → 0.744 | 2.631 → 1.199 | 23.321 → 3.081 |
| Density-fitting construction | 0.799 → 0.429 | 0.975 → 0.858 | 1.489 → 0.918 | 18.822 → 4.293 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.122 | 1.252 → 0.143 | 8.013 → 0.536 |
| Semilocal potential and grid setup | 2.532 → 0.346 | 2.391 → 0.613 | 5.038 → 1.560 | 17.793 → 5.161 |
| VV10 potential and gradient | 0.216 → 0.083 | 0.579 → 0.221 | 0.919 → 0.646 | 5.157 → 2.293 |
| Overlap and orbital solves | 0.718 → 0.184 | 1.166 → 0.281 | 1.930 → 0.495 | 14.915 → 0.999 |
| SCF updates and initial density | 0.285 → 0.375 | 0.307 → 0.366 | 0.439 → 1.476 | 1.013 → 1.157 |
| Core Hamiltonian and embedding | 0.177 → 0.046 | 0.172 → 0.051 | 0.236 → 0.076 | 1.759 → 0.248 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.003 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.057 | 0.147 → 0.017 | 0.513 → 0.040 | 8.429 → 0.607 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.013 | 1.057 → 0.016 | 13.723 → 0.089 |
| Other Coulomb and exchange forces | 0.473 → 0.185 | 0.630 → 0.293 | 0.985 → 0.452 | 9.859 → 2.148 |
| Other gradient and evaluation | 0.385 → 0.410 | 0.465 → 0.504 | 0.390 → 0.448 | 0.590 → 0.105 |
| Total | 8.619 → 2.665 | 10.752 → 4.499 | 19.454 → 8.472 | 167.818 → 27.461 |
| Mean cycles | 10.500 → 10.000 | 8.000 → 11.000 | 12.500 → 13.000 | 14.500 → 11.000 |

### Training panel results for the twenty-second build

All 446 distinct geometries passed against independent FP64 controls.
Only 2 met both limits against their published labels. The inputs
contained geometry, charge and spin only. These are the three
additional training panels in the [label audit](COMPATIBILITY.md).

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6952 | 38.808 | 41.063 |
| Second neutral | 192/192 | 0.001812 | 1.7634 | 54.116 | 56.388 |
| Charged | 110/110 | 0.004052 | 3.0134 | 33.558 | 35.817 |

### Mixed throughput on the twenty-second build

Each job used all 12 tiles. The scheduler assigned up to six workers
per tile according to memory demand. Each worker evaluated independent
inputs. The first row repeats the three training panels above as one
batch. The other rows use the disjoint sets described in the
[label audit](COMPATIBILITY.md). These runs check the current code on
known inputs. The first 768-frame set informed solver development.

The wall clock starts before the program copies the inputs and verifies
their checksums. It ends after worker shutdown and process exit. It
excludes queue time, package staging and compilation. All rows passed
identity, checkpoint, occupancy, finite-output and FP64 checks.
Energy and force columns show the largest absolute differences.

| Inputs | FP64 passes | meV/atom | meV/Å | Evaluation, s | Pool, s | Full wall, s | Frames per node-hour |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed training | 446/446 | 0.004052 | 2.9877 | 99.31 | 102.01 | 102.28 | 15,698 |
| First 768 | 768/768 | 0.009473 | 2.4226 | 194.83 | 197.43 | 197.60 | 13,992 |
| Second 768 | 768/768 | 0.004447 | 4.2102 | 197.36 | 200.06 | 200.26 | 13,806 |
| Neutral pairs | 384/384 | 0.001949 | 1.6928 | 65.29 | 68.21 | 68.44 | 20,199 |

The neutral set comprises 192 same-composition pairs. Their relative
energy ordering agreed with FP64 in 192/192 cases. The mean absolute
gap error was 0.003608 meV per pair and the maximum was
0.029153 meV. The smallest absolute reference gap was
1.18342 meV. On the 64 pairs with matching inferred bonding
graphs the mean and maximum were 0.001717 and
0.011315 meV. The other pairs can include different
connectivities. These figures do not establish interchangeability with
published OMol25 labels.

### Validation record for the twenty-second build

PBS 9264314 used prefix `022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1zji`.

| Suffix family | Measurement |
|---|---|
| `600a`, `600b`, `600c`, `600h` | Tests and parity, one and twelve cold workers, sustained |
| `600d`, `600e`, `600f`, `600ga` | Packed systems including the three-worker trial |
| `600g`, `600i` | Changed MM fields and repeated small-system checks |
| `600j`, `600k`, `600l` | Enzyme and gas profiles, CPU comparisons |
| `600m0`, `600m1` | Displaced enzyme geometries |
| `600zz0`, `600zz1` | Paired comparison with Isle564 |
| `6040` to `6042` | Three training panels |
| `6060` to `6063` | Mixed batches with checkpoint verification |

The fresh build took 732 s. Its source archive SHA-256 was
`b56bc91770f5a507f664dfc7bcb69593c7ea93ac3ba06d0af41bf43c27a5477e`.
The 74 source and test files matched the checkout. The sorted manifest
SHA-256 was
`93aeef009be295498879959c2219f3f693aacbc0bf1a0c52cb65c82e2ea50cd7`.
All 14 libraries and the Libxc dependency matched the clean build.
The four mixed runs shared engine identifier
`61ebda9f6e8bf9ca7ffd175bc2d26638073f3b40dc9f97f0c61b783e70b34f7f`.

An earlier VV10 trial raised TypeError during a simulated allocation
failure. The backend already exposed a tuple of exception classes. Pine600
uses that tuple directly. The corrected version passed the allocation
tests before integration. The results above use the corrected code.

## Twenty-third PVC checkpoint

Cliff621 ran on two separate one-node allocations. Both used the same
74 source files, 14 compiled libraries and Libxc. Each cold run launched
new workers. The sustained test starts one process per tile and runs four
independent enzyme evaluations in each. The baseline has no equivalent
48-frame measurement. The reference is the project's FP64 calculation.
The [published-label audit](COMPATIBILITY.md) remains a separate check.

| 136-atom QM/MM | Starting build | Pine600 | Cliff621, first node | Cliff621, repeat |
|---|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 24.81 | 24.44 | 24.29 |
| Twelve cold workers, wall, s | 198.22 | 36.30 | 33.94 | 34.00 |
| Twelve cold workers, mean evaluation, s | 173.91 | 27.43 | 26.62 | 26.91 |
| Cold wall rate per node-hour | 217.9 | 1,190.2 | 1,272.8 | 1,270.7 |
| Mean evaluation rate per node-hour | 248.4 | 1,575.1 | 1,622.9 | 1,605.3 |
| Sustained wall for 48 frames, s | — | 102.05 | 100.19 | 101.49 |
| Sustained rate per node-hour | — | 1,693.3 | 1,724.7 | 1,702.6 |
| Cold workers × SCF cycles | 13–19 cycles | 11 × 11, 1 × 12 | 12 × 11 | 12 × 11 |
| Sustained frames × SCF cycles | — | 48 × 11 | 48 × 11 | 48 × 11 |

On the repeat, single-tile SCF took 19.61 s, the QM gradient
3.89 s and the MM gradient 0.05 s. Wall time for that
process was 25.54 s. The cold 12-worker wall includes the original
staggered launches. Mean evaluation time across the sustained run was
25.12 s. The repeat was 6.56× faster than the
starting build on one tile and 5.83× faster by cold full-node wall.

On the second allocation, a profiled comparison switched the two
builds between tiles and reversed the order on the next run. All 24
evaluations passed. Cliff621 finished sooner on
12/12 tiles, with median paired savings of
0.760 s overall. Mean savings in the two orders were
0.826 and 0.659 s.
SCF saved a median 0.939 s. Computing the QM gradient
took 0.177 s longer. Cycle counts matched on
12/12 tiles.
The sustained rates differed by 1.3%
between nodes. Small rate differences need further repeats.

The fixed-geometry test passed 72/72. On the 60 changed fields, SCF and
gradients averaged 15.647 s, with a range of 10.709 to 22.366 s.
Including setup, the incremental mean was 15.689 s.

### Changes in Cliff621

* The first semilocal potential uses the FP64 atomic guess directly
  when the grid and workspace permit it. Grid construction can run
  while the independent overlap eigensolve is pending. Failure paths
  still join the solve and preserve the eigenpair checks.
* Shell screening checks radial bounds for each block. Ambiguous cases
  use the original pointwise test at the same threshold. On four sizes
  the old and new routines agreed on every entry in 144 real and 84
  synthetic masks, including exact cutoff ties.
* Selected small density fits use the existing contracted Cartesian
  integrals. The FP64 case can assemble the spherical rows and apply
  the inverse factor once. This reduced the raw buffer from 75,682 to
  17,145 rows on the 21-atom fixture.
* The large exchange fit can retain a matched rotation of both
  occupied indices for the force calculation. Incompatible consumers
  rebuild in their requested basis.
* Compact exchange batches combine adjacent stores and add the previous
  occupied projection during the contraction. Across 24 live 42- and
  63-atom solves, all 224,815,398,912 packed entries and 22,575,062,016
  updated values matched the original calculations bit for bit.

### Packed throughput on the twenty-third build

Each rate uses all 12 tiles. Each worker completed one checked warmup
before its timed frames. The wall and speedup columns use the repeat.

| Atoms | Workers per tile | Timed / all | Wall, s | Per tile-hour | First node-hour | Repeat node-hour | Speedup from start |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 17.672 | 6,111.5 | 73,293 | 73,338 | 6.79× |
| 42 | 4 | 192 / 240 | 30.236 | 1,905.0 | 22,828 | 22,860 | 4.75× |
| 63 | 2 | 96 / 120 | 42.522 | 677.3 | 8,276 | 8,128 | 4.05× |
| 63 | 3 | 144 / 180 | 68.262 | 632.9 | — | 7,594 | 3.79× |

All 792 packed calculations on the first allocation and all 972 on the
second passed, including warmups. Neither logged a device memory failure.
On the second allocation the largest differences from FP64 were
0.001867 meV/atom and 2.5409 meV/Å.

The following estimates include startup, warmup and shutdown on the
second node. Timestamps have one-second resolution. Only timed frames
contribute to useful throughput.

| Atoms | Workers per tile | Timed frames | Driver wall, s | Useful frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 | 34 | 38,118 |
| 42 | 4 | 192 | 48 | 14,400 |
| 63 | 2 | 96 | 61 | 5,666 |
| 63 | 3 | 144 | 95 | 5,457 |

### Numerical checks for the twenty-third build

The certification scripts passed 10/10 and 12/12. The core SYCL suite
passed 69 tests and 2 subtests. The additional suite passed 169 tests
and 73 subtests.
The table lists maximum absolute differences from FP64.

| System or run | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1635 | — |
| Iodomethane | 0.057115 | 0.8175 | — |
| Hexaaquamagnesium | 0.008617 | 0.2313 | — |
| Zinc complex | 0.017076 | 0.3657 | — |
| Iron quintet | 0.001793 | 0.0678 | — |
| Enzyme, one cold evaluation | 0.007993 | 0.9998 | — |
| Enzyme, twelve cold workers | 0.008620 | 1.0951 | — |
| Enzyme, sustained | 0.008679 | 1.1733 | 0.1871 |
| Enzyme, 24 displaced geometries | 0.012338 | 2.4051 | 0.3986 |
| Native and changed charges | 0.006198 | 3.5155 | 0.4432 |
| Small systems, 60 evaluations | 0.057115 | 0.8626 | — |

The independent CPU comparison used 20 geometries from the five small
systems and included auxiliary-basis response.

| Aurora result vs CPU | Passed | Max energy, meV/atom | Max force, meV/Å |
|---|---:|---:|---:|
| FP64 | 20/20 | 0.000458 | 0.01061 |
| Automatic | 20/20 | 0.001772 | 0.42250 |
| i16 | 20/20 | 0.056665 | 0.85513 |
| f32 | 20/20 | 0.001984 | 0.84450 |

### Component times for the twenty-third build

Each cell compares mean exclusive seconds from the original build
and Cliff621, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 63 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.208 | 0.823 → 0.388 | 1.662 → 1.014 | 40.020 → 6.718 |
| Coulomb builds and solves | 0.560 → 0.226 | 0.943 → 0.735 | 2.631 → 1.201 | 23.321 → 3.079 |
| Density-fitting construction | 0.799 → 0.466 | 0.975 → 0.851 | 1.489 → 0.863 | 18.822 → 4.407 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.120 | 1.252 → 0.143 | 8.013 → 0.511 |
| Semilocal potential and grid setup | 2.532 → 0.344 | 2.391 → 0.607 | 5.038 → 1.699 | 17.793 → 4.156 |
| VV10 potential and gradient | 0.216 → 0.082 | 0.579 → 0.229 | 0.919 → 0.645 | 5.157 → 2.354 |
| Overlap and orbital solves | 0.718 → 0.188 | 1.166 → 0.299 | 1.930 → 0.482 | 14.915 → 1.043 |
| SCF updates and initial density | 0.285 → 0.374 | 0.307 → 0.375 | 0.439 → 1.428 | 1.013 → 1.243 |
| Core Hamiltonian and embedding | 0.177 → 0.044 | 0.172 → 0.050 | 0.236 → 0.075 | 1.759 → 0.254 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.002 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.057 | 0.147 → 0.017 | 0.513 → 0.040 | 8.429 → 0.613 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.013 | 1.057 → 0.016 | 13.723 → 0.087 |
| Other Coulomb and exchange forces | 0.473 → 0.187 | 0.630 → 0.291 | 0.985 → 0.456 | 9.859 → 2.253 |
| Other gradient and evaluation | 0.385 → 0.422 | 0.465 → 0.510 | 0.390 → 0.437 | 0.590 → 0.529 |
| Total | 8.619 → 2.707 | 10.752 → 4.485 | 19.454 → 8.501 | 167.818 → 27.249 |
| Mean cycles | 10.500 → 10.000 | 8.000 → 11.000 | 12.500 → 13.500 | 14.500 → 11.000 |

### Training panel results for the twenty-third build

All 446 distinct geometries passed against independent FP64 controls.
Only 2 met both limits against their published labels. The inputs
contained geometry, charge and spin only. These are the three
additional training panels in the [label audit](COMPATIBILITY.md).

| Panel | FP64 passes | Max energy, meV/atom | Max force, meV/Å | Evaluation wall, s | End to end, s |
|---|---:|---:|---:|---:|---:|
| First neutral | 144/144 | 0.001571 | 1.6952 | 38.439 | 40.686 |
| Second neutral | 192/192 | 0.001812 | 1.7617 | 52.983 | 55.252 |
| Charged | 110/110 | 0.004052 | 3.0113 | 33.152 | 35.460 |

### Mixed throughput on the twenty-third build

Each job used all 12 tiles. The scheduler assigned up to six workers
per tile according to memory demand. Each worker evaluated independent
inputs. The first row repeats the three training panels above as one
batch. The other rows use the disjoint sets described in the
[label audit](COMPATIBILITY.md). These runs check the current code on
known inputs. The first 768-frame set informed solver development.

The wall clock starts before the program copies the inputs and verifies
their checksums. It ends after worker shutdown and process exit. It
excludes queue time, package staging and compilation. All rows passed
identity, checkpoint, occupancy, finite-output and FP64 checks.
Energy and force columns show the largest absolute differences.

| Inputs | FP64 passes | meV/atom | meV/Å | Evaluation, s | Pool, s | Full wall, s | Frames per node-hour |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed training | 446/446 | 0.004052 | 3.0032 | 98.40 | 101.11 | 101.35 | 15,843 |
| First 768 | 768/768 | 0.009473 | 2.4238 | 193.20 | 195.80 | 195.99 | 14,107 |
| Second 768 | 768/768 | 0.004447 | 4.2100 | 197.69 | 200.32 | 200.49 | 13,790 |
| Neutral pairs | 384/384 | 0.001949 | 1.6928 | 64.35 | 67.25 | 67.41 | 20,508 |

The neutral set comprises 192 same-composition pairs. Their relative
energy ordering agreed with FP64 in 192/192 cases. The mean absolute
gap error was 0.003593 meV per pair and the maximum was
0.028946 meV. The smallest absolute reference gap was
1.18342 meV. On the 64 pairs with matching inferred bonding
graphs the mean and maximum were 0.001715 and
0.011303 meV. The other pairs can include different
connectivities. These figures do not establish interchangeability with
published OMol25 labels.

### Validation record for the twenty-third build

Both allocations used log prefix `022mja9z00fj1d807lk638qf343zjl9449z3n83htzfcm1zji`.

| PBS job | Suffix family | Measurement |
|---|---|---|
| 9264314 | `6089a`, `6089b`, `6089c`, `6089h` | Tests and parity, cold evaluations and sustained |
| 9264314 | `6089zd`, `6089ze`, `6089zf` | Packed systems |
| 9264314 | `6089d00`, `6089d10` | Exchange updates and joined fit |
| 9265436 | `610a`, `610b`, `610c`, `610h` | Repeated tests and parity, cold evaluations and sustained |
| 9265436 | `610d`, `610e`, `610f`, `610ga` | Repeated packed systems and three-worker trial |
| 9265436 | `610g`, `610i` | Changed MM fields and repeated small systems |
| 9265436 | `610j`, `610k`, `610l` | Enzyme and gas profiles, CPU comparisons |
| 9265436 | `610m0`, `610m1` | Displaced enzyme geometries |
| 9265436 | `610zz0`, `610zz1` | Paired comparison with Pine600 |
| 9265436 | `6110` to `6112` | Three training panels |
| 9265436 | `6120` to `6123` | Mixed batches with checkpoint verification |

The clean build took 724 s. Its source archive SHA-256 was
`810cbf43094d45e469a9465b160a53e18b20d0128dfb8aa9a59c856aa90cc2c4`.
The 74 source and test files matched the checkout. The sorted manifest
SHA-256 was
`40ab07ab0ef5a6244f8b03b85f6b17494f99f66f4a430f3a35107b0e2884db28`.
Both nodes verified the same 14 libraries and Libxc dependency. The
four mixed runs shared engine identifier
`b7aaf7b484a2b1139652dd7b307fc464ba811926b8b1215be6b535e1aab5bb17`.

A failure injection exposed an invalid nested tuple of allocation
exceptions in the first-potential path in Dune616. Cliff621 handles the
backend's exception tuple directly and tests the fallback before kernel
submission. Unrelated exceptions propagate.

### Separate 63-atom diagnostic

An experimental direct spherical fill on Glen620 stalled during a
two-worker crossover on tile 6 of job 9264314 (`6081zz630`). The last
trace came from the control arm while the Python caller was waiting
after a Coulomb density contraction. The workers completed 138 of 144
evaluations. No memory exhaustion was reported. We excluded this
incomplete experiment from the rates.

On job 9265436 the first tracing script (`613a0`) rejected an extra
density transform used by the gradient. After correcting that trace
check, the repeat (`613cz0`) completed all 144 evaluations. All 2,174
Coulomb density calls returned, including 1,086 with an added queue
wait on half the tiles. The largest force error was 2.230 meV/Å
rounded up. The stall remains unexplained. Cliff621 uses the Cartesian
fill for this system. Its packed measurements above include only
completed runs.

## Twenty-fourth PVC checkpoint

Drift699 retains ωB97M-V, def2-TZVPD, the corresponding ECPs, the
def2-universal-jkfit auxiliary basis and grids at levels 3 and 1.
These runs test the default evaluator on one Aurora node. All error
limits below use the project’s FP64 references. The
[published-label audit](COMPATIBILITY.md) is still unresolved. Passing
the FP64 tests does not establish agreement with the published dataset.

### Enzyme timings

A cold measurement uses a fresh process on each active tile. The
12-tile wall clock includes the staggered launch. The sustained wall
clock covers four independent evaluations per worker, with one worker
on each of 12 tiles. The starting build lacks a matching 48-frame run.

| 136-atom QM/MM | Starting build | Cliff621 A | Cliff621 B | Drift699 A | Drift699 B |
|---|---:|---:|---:|---:|---:|
| One tile, cold evaluation, s | 159.40 | 24.44 | 24.29 | 23.47 | 23.43 |
| One tile, process wall, s | — | 25.74 | 25.54 | 24.79 | 24.71 |
| Twelve cold workers, wall, s | 198.22 | 33.94 | 34.00 | 32.77 | 32.90 |
| Twelve cold workers, mean evaluation, s | 173.91 | 26.62 | 26.91 | 25.91 | 25.80 |
| Cold wall rate per node-hour | 217.9 | 1,272.81 | 1,270.66 | 1,318.44 | 1,313.18 |
| Mean evaluation rate per node-hour | 248.4 | 1,622.94 | 1,605.25 | 1,667.58 | 1,674.09 |
| Sustained wall for 48 frames, s | — | 100.192 | 101.494 | 98.199 | 98.394 |
| Sustained rate per node-hour | — | 1,724.69 | 1,702.57 | 1,759.70 | 1,756.21 |
| Cold counts × cycles | 13–19 cycles | 12 × 11 | 12 × 11 | 12 × 11 | 12 × 11 |
| Sustained cycle range | — | 11 | 11 | 11 | 11 |

Single-tile SCF took 19.09 and 19.06 s. The QM gradient took 3.86 and
3.85 s, and the MM gradient 0.05 and 0.05 s. The two one-tile speedups
over the starting build were 6.79× and 6.80×. Cold wall speedups were
6.05× and 6.03×.

A separate comparison on the second node ran Cliff621, Drift699,
Drift699 and Cliff621 in sequence. The 48-frame runs took
101.262, 98.446, 98.373 and 101.399 s. Pooling the two runs for each
build gives 1,705.31 and 1,755.93 frames per node-hour, a gain of
2.97%. Drift699 was faster at all 96 matched worker and frame
positions. It saved 1.017 s on average for the first frame
and 0.663 s on subsequent frames. All 192 evaluations converged
in 11 cycles and passed the FP64 checks.

### Packed runs

The wall rate counts completed frames after one warmup per worker.
Each allocation includes 144 warmups and 648 timed frames. The
21-, 42- and 63-atom runs used 6, 4 and 2 independent workers per tile,
respectively. Every frame, including warmups, had to converge and
pass the energy and force limits.

| Packed wall rate | Starting build | Cliff621 A | Cliff621 B | Drift699 A | Drift699 B |
|---|---:|---:|---:|---:|---:|
| 21 atoms, per tile-hour | 900.6 | 6,107.74 | 6,111.50 | 6,204.31 | 6,234.55 |
| 21 atoms, per node-hour | 10,808 | 73,292.91 | 73,337.94 | 74,451.70 | 74,814.57 |
| 42 atoms, per tile-hour | 401.1 | 1,902.34 | 1,904.99 | 1,939.98 | 1,946.81 |
| 42 atoms, per node-hour | 4,814 | 22,828.10 | 22,859.86 | 23,279.76 | 23,361.77 |
| 63 atoms, per tile-hour | 167.2 | 689.65 | 677.30 | 672.42 | 687.74 |
| 63 atoms, per node-hour | 2,007 | 8,275.84 | 8,127.65 | 8,069.04 | 8,252.86 |

The two 63-atom comparisons went in opposite directions. We counted
27 and 19 fourteen-cycle evaluations out of 96 timed frames in
Drift699 A and B. A separate comparison in the same four-run order
as the enzyme test gave 8,209.41 and 8,305.36 frames per node-hour
(+1.17%). Of 192 frames per build, 34 and 28 needed a fourteenth
cycle. Among 142 pairs with equal cycle counts, Drift699 was faster in
88 and saved 0.063 s on average. All 480 evaluations including warmups
passed. The size of the gain is sensitive to the cycle distribution.

For short jobs, process launch and warmup account for a substantial
part of the cost. The following rates divide the same timed counts
by the entire job step, including warmup. The full durations use
one-second timestamps. Entries show Drift699 A and B in order.

| Atoms | Timed frames | Timed wall, s | Full step, s | Timed frames per node-hour with startup |
|---|---:|---:|---:|---:|
| 21 | 360 | 17.41 / 17.32 | 34 / 33 | 38,118 / 39,273 |
| 42 | 192 | 29.69 / 29.59 | 46 / 47 | 15,026 / 14,706 |
| 63 | 96 | 42.83 / 41.88 | 61 / 61 | 5,666 / 5,666 |

### Fixed geometry and changed MM charges

The first evaluation builds the spatial grids. Later members of the
same counterfactual call reuse their order, blocks and screening.
Independent calls share no state. Each allocation comprises 12 series
of six environments. The incremental measurements add SCF, QM gradient
and MM gradient times for the last five members of each series.

| Incremental seconds | Cliff621 B | Drift699 A | Drift699 B |
|---|---:|---:|---:|
| Mean | 15.6471 | 13.6838 | 13.5934 |
| Median | 14.8189 | 13.2341 | 13.1215 |
| Maximum | 22.3661 | 18.5896 | 18.5931 |

In a separate 72-evaluation test each environment served twice as the
initial donor. All 30 ordered transitions and all six positions were
covered. The largest absolute errors were 0.008499 meV/atom for energy,
4.711861 meV/Å for QM forces and 0.662874 meV/Å for MM forces.
Two approximations to the same endpoint from different donors differed
by as much as 6.630606 meV/Å. Each passed against the independent FP64
reference. This spread matters when interpreting small force differences.
We excluded a longer centered exchange prediction that exceeded 5 meV/Å
in two alternate orders.

### Changes in Drift699

* The initial overlap integral and the eigensolver share scratch space.
  The solver can start before the grid setup when the reserve permits.
  Native FP64 reductions check the same products for residuals and
  orthogonality. Marginal results go through the original checks.
* Level-1 nonlocal correlation uses 4,096-point blocks after a successful
  atom-centered ordering and keeps the original 16,384-point fallback.
  A native scatter adds the screened gradient rows. The directional
  semilocal derivative reuses the shell metadata already on device.
* Eligible smaller FP32-storage fits use an in-place FP64 triangular
  product. On the 42-atom run this freed 740,283,840 bytes per worker.
* Large split exchange projections pad the two operand strides by 32
  within the existing memory budget. A 48-evaluation crossover saved
  0.282 s per evaluation on average. The occupied capture keeps its
  dense layout.
* A four-value decoder shares scale reads and skips the low part only
  when the consumer already uses the leading part alone. The paired
  48-evaluation trial saved 0.236 s on average. Across 6,804 installed
  panels the comparison checked 2,687,035,244,544 half-precision words
  exactly, including holes and padding. The scalar fallback remains.

These timings come from distinct paired experiments and cannot be
added to predict the full-node gain.

### Numerical checks

Both allocations used the same source and binary manifests. Each
passed 69 core tests with 2 subtests, 176 extended tests with
82 subtests, ten parity cases across five molecules and twelve
enzyme workers. The packed maxima include warmups. Values are maximum absolute
errors in meV/atom and meV/Å. The displaced structures and the
additional small-system sweeps ran once.

| System or test | Energy | QM force | MM force |
|---|---:|---:|---:|
| Acetate, A | 0.005357 | 0.1820 | — |
| Iodomethane, A | 0.057115 | 0.7765 | — |
| Hexaaquamagnesium, A | 0.008617 | 0.2421 | — |
| Zinc complex, A | 0.017076 | 0.3636 | — |
| Iron quintet, A | 0.001793 | 0.0685 | — |
| Enzyme, one cold evaluation, A | 0.007673 | 0.9695 | — |
| Enzyme, twelve cold workers, A | 0.008532 | 1.0800 | — |
| Enzyme, sustained, A | 0.008549 | 1.2177 | 0.1884 |
| Native and changed charges, A | 0.008442 | 3.8625 | 0.4906 |
| 21 atoms, packed, A | 0.000761 | 0.8521 | — |
| 42 atoms, packed, A | 0.000866 | 0.4291 | — |
| 63 atoms, packed, A | 0.001870 | 2.2312 | — |
| Acetate, B | 0.005357 | 0.1983 | — |
| Iodomethane, B | 0.057115 | 0.7670 | — |
| Hexaaquamagnesium, B | 0.008617 | 0.2379 | — |
| Zinc complex, B | 0.017076 | 0.3565 | — |
| Iron quintet, B | 0.001793 | 0.0682 | — |
| Enzyme, one cold evaluation, B | 0.008332 | 1.0316 | — |
| Enzyme, twelve cold workers, B | 0.008690 | 1.0833 | — |
| Enzyme, sustained, B | 0.008837 | 1.2395 | 0.1913 |
| Native and changed charges, B | 0.008335 | 3.8250 | 0.4912 |
| 21 atoms, packed, B | 0.000761 | 0.8521 | — |
| 42 atoms, packed, B | 0.000865 | 0.4058 | — |
| 63 atoms, packed, B | 0.001859 | 2.4139 | — |
| Enzyme, 36 displaced geometries | 0.012072 | 2.356933 | 0.428927 |
| Small systems, 60 evaluations | 0.057115 | 0.8811 | — |

An independent CPU comparison covered 20 molecule and displacement
combinations. Against these CPU results, the maximum errors for the
FP64 control, automatic, signed 16-bit and FP32 storage calculations
were 0.000458/0.01061, 0.001772/0.42156, 0.056665/0.85484 and
0.001984/0.82847 in the same units.

### Component times for the twenty-fourth build

Each cell compares mean exclusive seconds from the original build
and Drift699, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 58 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.212 | 0.823 → 0.391 | 1.662 → 0.983 | 40.020 → 6.305 |
| Coulomb builds and solves | 0.560 → 0.219 | 0.943 → 0.734 | 2.631 → 1.174 | 23.321 → 3.051 |
| Density-fitting construction | 0.799 → 0.466 | 0.975 → 0.564 | 1.489 → 0.882 | 18.822 → 4.414 |
| Integral setup | 1.131 → 0.099 | 1.157 → 0.123 | 1.252 → 0.141 | 8.013 → 0.521 |
| Semilocal potential and grid setup | 2.532 → 0.349 | 2.391 → 0.715 | 5.038 → 1.580 | 17.793 → 4.129 |
| VV10 potential and gradient | 0.216 → 0.081 | 0.579 → 0.225 | 0.919 → 0.635 | 5.157 → 2.032 |
| Overlap and orbital solves | 0.718 → 0.180 | 1.166 → 0.306 | 1.930 → 0.483 | 14.915 → 1.040 |
| SCF updates and initial density | 0.285 → 0.332 | 0.307 → 0.415 | 0.439 → 1.454 | 1.013 → 1.269 |
| Core Hamiltonian and embedding | 0.177 → 0.046 | 0.172 → 0.049 | 0.236 → 0.070 | 1.759 → 0.259 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.003 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.058 | 0.147 → 0.017 | 0.513 → 0.041 | 8.429 → 0.608 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.011 | 1.057 → 0.016 | 13.723 → 0.085 |
| Other Coulomb and exchange forces | 0.473 → 0.184 | 0.630 → 0.286 | 0.985 → 0.451 | 9.859 → 2.238 |
| Other gradient and evaluation | 0.385 → 0.409 | 0.465 → 0.510 | 0.390 → 0.454 | 0.590 → 0.537 |
| Total | 8.619 → 2.644 | 10.752 → 4.347 | 19.454 → 8.367 | 167.818 → 26.491 |
| Mean cycles | 10.500 → 10.000 | 8.000 → 11.000 | 12.500 → 13.000 | 14.500 → 11.000 |

### Mixed training panel

The test feeds 2,366 distinct singlet inputs to one pool with twelve
tiles, up to six workers per tile, a 4,096-row window and checkpointing.
The four groups contain 446, 768, 768 and 384 frames. All runs below
used the scheduler in commit `6e3c2bd2`. The wall clock includes input
ingestion, process startup and exit. Each run read the same
frozen input file. The order and frame limits were independent of outcomes.

| Build and run | Passed | Wall, s | Frames per node-hour | Max energy error | Max force error |
|---|---:|---:|---:|---:|---:|
| Cliff621, Share712 | 2,366/2,366 | 526.350 | 16,182.37 | 0.009473 | 4.210258 |
| Cove654, CoveSet658 | 2,366/2,366 | 523.336 | 16,275.60 | 0.009473 | 4.210258 |
| Drift699, Batch703 | 2,366/2,366 | 521.250 | 16,340.73 | 0.009473 | 4.209942 |

The Drift699 pool alone took 521.076 s.
All 192 same-composition pairs retained their FP64 energy ordering.
The mean absolute error in the pair difference was 0.003597 meV
and the maximum was 0.029162 meV. These are comparisons with the same
Hamiltonian at the same geometries. Each build ran separately, so
the table includes node and convergence variation.

### Validation record for Drift699

The certified archive has SHA-256
`95411b60710087c4729b24b347f0fb3271d5ebcb0a7e60e048047aff9c496964`.
The 74-file source manifest has SHA-256
`38e8e84bfbaa2c127a3b1603e28b667fc79ce492f5a3703669b2cefc78b54196`.
The mixed run used engine
`45f64ec2c692e08fc5e8af9157880d9e53eabcef12d33f4dd3e13785329c63f9`. Its output
SHA-256 is `9e80695117ee0ed3fb5944a68bbcc96c21e77c91cd6693d4eed1e18d95f2c106`.

The first certification used suffixes `ji639a` through `ji639l`.
The geometry tests used `ji639m0` through `ji639m2` and the additional
charge orders used `ji639n0`. The repeat ran under `ji642b`.
The paired sustained and 63-atom runs used `ji642c` and `ji642d`.
The mixed runs used `ji6410`, `ji6320` and `ji6412` in table order.

## Twenty-fifth PVC checkpoint

Pike735 reduces the time spent on two parts of the density fit. On
the large radial Coulomb path, each work group handles up to 128
shell pairs and combines up to six neighboring auxiliary blocks of
like angular momentum for s, p and d. The grouping preserves complete
centers and the list of screened pairs. On the exchange path, adjacent
rows of the screening mask share loads of the same eight FP64 bounds,
then make independent decisions in the original reduction order.

A paired run on one node used four 48-frame batches in the order
Drift699, Pike735, Pike735, Drift699. Each batch ran four evaluations
per tile. All 192 frames converged in eleven cycles. Summing the two
batch walls per build gave **1,755.73 → 1,769.13 frames per node-hour**
(+0.76%). All 96 matched tile and frame comparisons favored Pike735.
Mean evaluation time fell by 191 ms on cold calls and 189 ms on later
calls. The paired tests reached maximum absolute errors of 0.008859
meV/atom, 1.230 meV/Å on QM atoms and 0.193 meV/Å on MM atoms.

The exchange checks compared 3,363,081,120 mask words from 1,512
panels on the intermediate Fir727 build. All were bitwise identical.
For the Coulomb change, 168 calls on Pike735 compared 584,632,766
entries. The maximum absolute difference from the previous grouping
was 1.17 × 10⁻¹⁰. The mean summed phase time fell from 0.962 to 0.764 s
across twelve workers. These comparisons ran separately from the
throughput measurements.

### Independent validation

All 69 core and 177 additional SYCL tests passed. All ten parity cases
passed with peak errors of 0.057116 meV/atom and 0.767 meV/Å. The
single cold 136-atom evaluation took 23.33 s. With all twelve workers,
the wall time was 32.889 s, the mean evaluation was 25.634 s and the
wall rate was 1,313.53 per node-hour. All twelve passed, with peak
errors of 0.008683 meV/atom and 1.124 meV/Å. A separate 48-frame run
took 97.662 s including startup, or 1,769.36 per node-hour.

| Atoms | Workers per tile | Timed / checked | Frames per tile-hour | Frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 6,189.69 | 74,276.26 |
| 42 | 4 | 192 / 240 | 1,932.87 | 23,194.50 |
| 63 | 2 | 96 / 120 | 680.54 | 8,166.49 |

All 792 packed evaluations passed without a device memory failure.
All 72 fixed-geometry charge evaluations passed. Across 60 incremental
calls, SCF and gradients took 13.579 s on average and at most 18.599 s.
Maximum errors over all 72 were 0.007929 meV/atom, 3.873 meV/Å on QM
atoms and 0.497 meV/Å on MM atoms. A separate set of 24 displaced
geometries passed, with peak errors of 0.012050 meV/atom, 2.419 meV/Å
and 0.405 meV/Å. Only the sustained enzyme comparison above measures
a paired throughput improvement. All comparisons here use internal
same-Hamiltonian references. See [label compatibility](COMPATIBILITY.md)
for the separate published-label assessment.

### Component times for the twenty-fifth build

Each cell compares mean exclusive seconds from the original build
and Pike735, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 63 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.205 | 0.823 → 0.387 | 1.662 → 1.034 | 40.020 → 6.216 |
| Coulomb builds and solves | 0.560 → 0.220 | 0.943 → 0.732 | 2.631 → 1.228 | 23.321 → 2.892 |
| Density-fitting construction | 0.799 → 0.465 | 0.975 → 0.558 | 1.489 → 0.872 | 18.822 → 4.312 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.120 | 1.252 → 0.142 | 8.013 → 0.512 |
| Semilocal potential and grid setup | 2.532 → 0.340 | 2.391 → 0.698 | 5.038 → 1.787 | 17.793 → 4.083 |
| VV10 potential and gradient | 0.216 → 0.079 | 0.579 → 0.222 | 0.919 → 0.630 | 5.157 → 2.017 |
| Overlap and orbital solves | 0.718 → 0.178 | 1.166 → 0.298 | 1.930 → 0.490 | 14.915 → 1.045 |
| SCF updates and initial density | 0.285 → 0.332 | 0.307 → 0.414 | 0.439 → 1.462 | 1.013 → 1.157 |
| Core Hamiltonian and embedding | 0.177 → 0.045 | 0.172 → 0.048 | 0.236 → 0.073 | 1.759 → 0.264 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.003 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.056 | 0.147 → 0.017 | 0.513 → 0.039 | 8.429 → 0.600 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.013 | 1.057 → 0.016 | 13.723 → 0.089 |
| Other Coulomb and exchange forces | 0.473 → 0.184 | 0.630 → 0.291 | 0.985 → 0.459 | 9.859 → 2.220 |
| Other gradient and evaluation | 0.385 → 0.417 | 0.465 → 0.503 | 0.390 → 0.440 | 0.590 → 0.522 |
| Total | 8.619 → 2.630 | 10.752 → 4.303 | 19.454 → 8.675 | 167.818 → 25.933 |
| Mean cycles | 10.500 → 10.000 | 8.000 → 11.000 | 12.500 → 14.000 | 14.500 → 11.000 |

The 74-file manifest has SHA-256
`a242c0a5e8510708a284e7becd42c577788694d5932f3add7ec04ed3cde7c6ed`.
The archive has SHA-256
`1b956c2bf97cb0678cb0d3a9cd401936bb2ff6c3c4ecc9bab4aec1dc36eb0b12`.
Run suffixes start with `ji644ag` for the gates, profiles and fixed
cases, `ji644f` for the matched enzyme batches, `ji644acz0` for the
exchange check and `ji644agcz0` for the Coulomb check.

## Twenty-sixth PVC checkpoint

Reed763 improved packed throughput for the 42-atom case by
**12.49%** over Pike735. An Aurora node ran four batches in the
order Pike, Reed, Reed, Pike. Both versions used four workers per
tile. After one warmup per worker, each batch timed 192 evaluations.

| Build | Batch wall times, s | Timed frames | Cycles per frame | Frames per node-hour |
|---|---:|---:|---:|---:|
| Pike735 | 29.606, 29.536 | 384 | 11 | 23,374.50 |
| Reed763 | 26.261, 26.314 | 384 | 9 | 26,293.56 |

All 960 evaluations passed, including warmups. Reed was faster on all
384 matched tile, worker and frame positions. The largest differences
from the FP64 reference were 0.000868 meV/atom and 0.615 meV/Å.

### What changed

For eligible neutral restricted molecules with 768–1,600 atomic
orbitals, the solver uses a damped charge response to precondition the
Fock matrices entering DIIS. The same operation applies to transferred
coarse history. An early orbital residual below 0.65 is required by step
four. The preconditioner uses the existing sparse density fit. Physical
energy, force and convergence checks still use the calculated potentials.

The private fine grid for eligible compact molecules in this size band
groups points around atoms, retaining the signed quadrature and 16,384
points per block. The existing ordering remains available on fallback.

A separate change addresses late energy noise in compact molecules with
fewer than 40 atoms. Screening density differences can leave an error
of several microhartrees in the accumulated Coulomb energy. On the
default isolated coarse-start path with 641–2,047 orbitals the solver
rebuilds the Coulomb matrix at a screening threshold of 1e−13 on entering
final precision. It retains this precision for subsequent increments.
The default iteration budget there rises from 40 to 64. Explicit
limits and the stopping criteria are unchanged. In a 128-geometry
comparison, 55 calculations used fewer steps and the rest tied. Both
arms passed all FP64 checks. The longest runs used 34 and 20 steps,
respectively, before and after tightening.

### Independent validation

All 69 core and 182 additional SYCL tests passed. All ten parity cases
passed, with peak errors of 0.057115 meV/atom and 0.763 meV/Å. One
cold enzyme evaluation took 23.26 s. All twelve cold workers passed
in 32.869 s wall time, averaging 25.653 s and eleven cycles per
evaluation. That gives 1,314.33 frames per node-hour. A separate
48-frame run took 97.775 s including startup, or 1,767.32 frames per
node-hour.

| Atoms | Workers per tile | Timed / checked | Frames per tile-hour | Frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 6,203.04 | 74,436.51 |
| 42 | 4 | 192 / 240 | 2,189.07 | 26,268.84 |
| 63 | 2 | 96 / 120 | 685.82 | 8,229.88 |

All 792 packed evaluations passed without exhausting device memory.
All 72 fixed-geometry charge evaluations passed, with peak errors
of 0.008544 meV/atom, 3.806 meV/Å for QM atoms and 0.496 meV/Å for
MM atoms. The 60 incremental SCF and gradient evaluations averaged
13.574 s and took at most 18.550 s. Another 24 displaced enzyme
structures passed, with maxima of 0.012772 meV/atom, 2.401 meV/Å
and 0.412 meV/Å.

The full mixed stream used 2,366 distinct restricted singlets with a
4,096-record window and up to six workers per tile. It finished in
479.826 s from ingestion through exit, or **17,751.42 frames per
node-hour**, with no retries. All 2,366 passed against same-geometry
FP64 controls. The largest errors were 0.009473 meV/atom and
4.211 meV/Å. All 192 designated energy gaps preserved their ordering
and differed by at most 0.02925 meV. These rates describe the tested
workloads. The [paired mixed comparison](#mixed-workloads-in-both-run-orders)
uses the intermediate Grove758 build as its control.

A separate Pike735 control stream stopped twice on invalid GPU
reads. Checkpoint recovery retained 1,462 and 172 rows and computed
the remaining 732 in a third attempt. The joined file contained each
ID once and passed all FP64 checks. No rate is assigned to it. Both
inputs in flight at the faults completed on replay. The cause of the
faults remains unresolved.

**The published-label check still fails.** Only 4 of these 2,366
calculations met both tolerances against the published labels. For
2,199 of the structures even the FP64 and published acceptance regions
are disjoint. The [compatibility analysis](COMPATIBILITY.md) explains
why these labels must be distinguished in a dataset extension.

### Mixed workloads in both run orders

We ran the same 2,366 training structures on two allocations, reversing
the order of the two builds for the second allocation. Grove758 includes
the grid ordering and late Coulomb rebuild. Reed763 adds the charge
preconditioner. Both used the same input order, pool and worker limits.
Each row includes ingestion, setup and shutdown.

| PBS job | Run suffix | Build | Total SCF cycles | Seconds | Frames/node-hour |
|---|---|---|---:|---:|---:|
| 9267916 | `ji6451_Mix762` | Grove758 | 27,778 | 501.854 | 16,972.27 |
| 9267916 | `ji6457_Mix766` | Reed763 | 26,171 | 479.826 | 17,751.42 |
| 9267934 | `ji646a_Mix795` | Reed763 | 26,172 | 481.733 | 17,681.18 |
| 9267934 | `ji646b_Mix796` | Grove758 | 27,780 | 503.442 | 16,918.73 |

Reed763 improved throughput by 4.59% and 4.51% on the two allocations.
Pooling elapsed time within each build gives **17,716.23** frames per
node-hour for Reed763 and **16,945.46** for Grove758, a 4.55%
increase. The same 2,366 inputs were used four times. The comparison
measures repeatability on this workload.

The panel contains 1,014 neutral structures with 768–1,600 atomic
orbitals eligible for the charge update. Across both allocations,
Reed763 took fewer cycles in 1,861 of their 2,028 paired evaluations,
the same number in 129, and more in 38. Total cycles on these
structures fell from 25,046 to 21,821. The pool records cycle counts.
It does not record whether an individual update was accepted.

All 9,464 results passed the numerical gates against fixed FP64 controls.
Errors stayed below 0.009473 meV/atom and 4.211 meV/Å. In each run,
all 192 designated energy differences preserved their ordering and
deviated by less than 0.02925 meV from FP64. These checks do not
resolve the differences from published labels.

### Component times for the twenty-sixth build

Each cell compares mean exclusive seconds from the original build
and Reed763, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 64 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.208 | 0.823 → 0.330 | 1.662 → 0.973 | 40.020 → 6.212 |
| Coulomb builds and solves | 0.560 → 0.227 | 0.943 → 0.675 | 2.631 → 1.177 | 23.321 → 2.932 |
| Density-fitting construction | 0.799 → 0.466 | 0.975 → 0.557 | 1.489 → 0.869 | 18.822 → 4.313 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.118 | 1.252 → 0.140 | 8.013 → 0.509 |
| Semilocal potential and grid setup | 2.532 → 0.344 | 2.391 → 1.124 | 5.038 → 1.540 | 17.793 → 4.059 |
| VV10 potential and gradient | 0.216 → 0.080 | 0.579 → 0.211 | 0.919 → 0.628 | 5.157 → 2.016 |
| Overlap and orbital solves | 0.718 → 0.180 | 1.166 → 0.277 | 1.930 → 0.475 | 14.915 → 1.044 |
| SCF updates and initial density | 0.285 → 0.325 | 0.307 → 0.549 | 0.439 → 1.412 | 1.013 → 1.204 |
| Core Hamiltonian and embedding | 0.177 → 0.047 | 0.172 → 0.046 | 0.236 → 0.071 | 1.759 → 0.254 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.003 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.057 | 0.147 → 0.013 | 0.513 → 0.040 | 8.429 → 0.596 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.010 | 1.057 → 0.016 | 13.723 → 0.093 |
| Other Coulomb and exchange forces | 0.473 → 0.193 | 0.630 → 0.278 | 0.985 → 0.444 | 9.859 → 2.237 |
| Other gradient and evaluation | 0.385 → 0.416 | 0.465 → 0.018 | 0.390 → 0.441 | 0.590 → 0.522 |
| Total | 8.619 → 2.653 | 10.752 → 4.210 | 19.454 → 8.228 | 167.818 → 25.995 |
| Mean cycles | 10.500 → 10.000 | 8.000 → 9.000 | 12.500 → 13.000 | 14.500 → 11.000 |

The 74-file source manifest has SHA-256
`9985fc035994b2bfa255fbadd78a81ae1550a3415fbad2ba8731ed905098a5f7`.
The archive has SHA-256
`f7956992067c5c9a94f2ed0c8fa61a36c0acb356674a4782e869b2e1de82b0f6`.
The log suffixes start with `ji6454` for the independent suite,
`ji6459` for the paired packed runs and `ji6457` for the mixed stream.

## Twenty-seventh PVC checkpoint

### Shorter transition to the fine grid

An eligible fresh enzyme solve now takes ten SCF cycles in the paired
test. The new solver preconditions the DIIS input with a quadratic in
the fitted charge response. It damps occupied-to-virtual rotations in
the first two fine steps and gives more weight to small orbital gaps
on step three. Exchange updates approximately 12% and 22% of the
fitted rows in the first two steps, then returns to complete builds.
The grid predictor ends after the third step. Two complete fine
steps and the original convergence tests remain mandatory. The
preconditioner changes the trial orbitals. The physical energy and
gradients still come from the original functional and grids.

The new path requires spatial grid support, eligibility for the
fitted charge response, external charges and the default 0/3/1
coarse, fine and nonlocal levels. In paired tests with six charge fields, all 30 non-vacuum
comparisons went from eleven to ten cycles. The six vacuum pairs
remained at twelve. All 72 results passed against their respective
FP64 references. The largest changes between versions were
0.002567 meV/atom, 1.020 meV/Å on QM atoms and 0.124 meV/Å on MM atoms.

### Matched enzyme throughput

Four 48-frame jobs ran on one node in Reed, Oak, Oak, Reed order.
The rates use the sum of the two full wall times for each version,
including startup. Oak was faster in all 96 matched worker and frame
comparisons. Mean evaluator savings were 0.719 s for the first frame
and 0.647 s thereafter. Across all 192 calculations the maximum
errors were 0.008698 meV/atom and 1.256 meV/Å against FP64.

| Version | Wall times for 48 frames, s | SCF cycles | Frames per node-hour |
|---|---:|---:|---:|
| Reed763 | 97.656, 97.741 | 11 | 1,768.70 |
| Oak783 | 95.186, 95.104 | 10 | 1,816.17 |

### Independent validation

All 69 core tests, 185 additional SYCL tests and ten parity cases
passed with default settings. A single cold enzyme calculation took
22.69 s. All twelve cold workers passed in 32.111 s wall time,
averaging 24.981 s per evaluator. That corresponds to
1,345.33 frames per node-hour. A separate 48-frame run took
95.107 s including startup, yielding 1,816.90 frames per node-hour.

| Atoms | Workers per tile | Timed / checked | Frames per tile-hour | Frames per node-hour |
|---|---:|---:|---:|---:|
| 21 | 6 | 360 / 432 | 6,195.05 | 74,340.64 |
| 42 | 4 | 192 / 240 | 2,190.18 | 26,282.18 |
| 63 | 2 | 96 / 120 | 661.87 | 7,942.42 |

All 792 packed evaluations passed without exhausting device memory.
These sizes use the existing compact solver. In the 63-atom run the
slowest tile took 43.51 s, compared with 41.99 s in the prior
checkpoint. This single suite does not establish a change in packed
throughput. All 72 fixed-geometry charge calculations passed. The
60 incremental SCF and gradient calculations averaged 13.559 s and
took at most 18.542 s.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1556 | — |
| Iodomethane | 0.057115 | 0.7785 | — |
| Hexaaquamagnesium | 0.008617 | 0.2568 | — |
| Zinc complex | 0.017076 | 0.3623 | — |
| Iron quintet | 0.001793 | 0.0682 | — |
| Enzyme, one cold evaluation | 0.007337 | 1.1717 | — |
| Enzyme, twelve cold workers | 0.007923 | 1.2120 | — |
| Enzyme, sustained | 0.007754 | 1.2207 | 0.1694 |
| Enzyme, 24 displaced geometries | 0.011467 | 1.5180 | 0.3959 |
| Native and changed charges | 0.008365 | 3.8349 | 0.4867 |
| Small systems, 60 evaluations | 0.057115 | 0.8611 | — |

### Repeated 63-atom comparison

To check the apparent slowdown in the single suite, we alternated
the two builds in Reed, Oak, Oak, Reed order on the same node. The
four jobs used two workers per tile. All 480 evaluations passed,
including 96 warmups. The maximum errors were 0.001859 meV/atom
and 2.251 meV/Å, rounded up.

| Build | Seconds for each 96-frame run | Timed frames taking 14 cycles | Frames per node-hour |
|---|---|---:|---:|
| Reed763 | 41.741, 42.065 | 27/192 | 8,247.54 |
| Oak783 | 41.441, 42.706 | 38/192 | 8,214.13 |

The remaining timed frames took 13 cycles. Oak finished sooner on
eight of twelve tiles in the first comparison and four in the
second. Its aggregate rate was 0.41% lower. These results show no
consistent change in 63-atom throughput. The log suffixes begin
with `ji645v` on PBS 9267916.

### Component times for the twenty-seventh build

Each cell compares mean exclusive seconds from the original build
and Oak783, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 57 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.206 | 0.823 → 0.334 | 1.662 → 0.979 | 40.020 → 5.794 |
| Coulomb builds and solves | 0.560 → 0.229 | 0.943 → 0.683 | 2.631 → 1.191 | 23.321 → 2.787 |
| Density-fitting construction | 0.799 → 0.467 | 0.975 → 0.558 | 1.489 → 0.861 | 18.822 → 4.298 |
| Integral setup | 1.131 → 0.101 | 1.157 → 0.121 | 1.252 → 0.142 | 8.013 → 0.509 |
| Semilocal potential and grid setup | 2.532 → 0.346 | 2.391 → 1.120 | 5.038 → 1.542 | 17.793 → 3.987 |
| VV10 potential and gradient | 0.216 → 0.079 | 0.579 → 0.215 | 0.919 → 0.630 | 5.157 → 2.019 |
| Overlap and orbital solves | 0.718 → 0.184 | 1.166 → 0.298 | 1.930 → 0.477 | 14.915 → 0.973 |
| SCF updates and initial density | 0.285 → 0.325 | 0.307 → 0.529 | 0.439 → 1.430 | 1.013 → 1.210 |
| Core Hamiltonian and embedding | 0.177 → 0.048 | 0.172 → 0.048 | 0.236 → 0.075 | 1.759 → 0.249 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.003 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.057 | 0.147 → 0.014 | 0.513 → 0.041 | 8.429 → 0.600 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.010 | 1.057 → 0.016 | 13.723 → 0.089 |
| Other Coulomb and exchange forces | 0.473 → 0.195 | 0.630 → 0.274 | 0.985 → 0.450 | 9.859 → 2.228 |
| Other gradient and evaluation | 0.385 → 0.408 | 0.465 → 0.019 | 0.390 → 0.442 | 0.590 → 0.515 |
| Total | 8.619 → 2.655 | 10.752 → 4.222 | 19.454 → 8.279 | 167.818 → 25.261 |
| Mean cycles | 10.500 → 10.000 | 8.000 → 9.000 | 12.500 → 13.000 | 14.500 → 10.000 |

The 74-file source manifest has SHA-256
`4f818306cc4e9043a7de59d23e2c29ee2c1eb46133c431bab8b3aec9be3db723`.
The archive has SHA-256
`b130e256a19f33826ff48d2f2964859d56ec6aeb377ff4584dd3f6afd78a4394`.
The log suffixes start with `ji645m` for the independent suite,
`ji645o` for the charge comparisons and `ji645p` for the paired
enzyme runs. The [published-label compatibility limits](COMPATIBILITY.md)
still apply.

## Twenty-eighth PVC checkpoint

### Charge response for small molecules and ions

Lime842 extends the trial Fock preconditioner to more fresh compact
restricted calculations. It builds a sparse model of the fitted charge
response and uses it to choose trial orbitals. The physical energy and
analytic forces retain the original functional, grids, density fit and
convergence tests. The new default path excludes external MM charges,
warm starts and explicit choices of fit precision or screening cutoff.

* At 256–767 atomic orbitals, the fine grid starts a new DIIS history.
  For double-precision fits up to 640 orbitals the model projects the
  fit in FP64 and rounds only the trial probes to FP32.
* At 768–1,600 orbitals, eligible ions now use the same transfer of
  up to two recent coarse steps as neutral systems. This path also
  changes the initial orbital level shift and incremental exchange.
  The timings measure the combined changes.

The solver constructs the model only through step four, when the
previous orbital gradient is below 0.65.
Small orbital gaps, unsuitable fit storage or insufficient memory can
prevent the response update. The solver then uses the original Fock
matrix. All model data belong to one evaluation.

The intermediate Mint806 build enabled the smaller neutral case through
640 orbitals. In four matched packed tests with 21 atoms, all 1,728
evaluations passed, including warmups. Every one of 720 matched timed
pairs took ten cycles on Oak783 and eight on Mint806. Throughput rose
from 73,451.11 to 78,588.11 frames per node-hour.
A separate three-way comparison on 132 charged geometries included all
six method orders and one repeated geometry for load balance. All 399
evaluations passed. Across the 132 geometries the cycle totals were
1,661 without the change, 1,437 with only the current trial update and
1,415 with history transfer. Two transfer trials needed additional cycles
relative to the original solver, including one that went from 25 to 31.

### Mixed workload on a single node

Each job ran all 2,366 training geometries with the same worker pool.
The rates include input processing, startup, evaluation and exit. We
pooled the two elapsed times per version. The six launches ran in order
Oak, Mint, Lime, Mint, Oak, Lime.

| Version | First wall, s | Second wall, s | SCF cycles, first / second | Frames per node-hour |
|---|---:|---:|---:|---:|
| Oak783 | 480.981 | 481.775 | 26,193 / 26,192 | 17,694.21 |
| Mint806 | 478.311 | 478.177 | 24,901 / 24,914 | 17,810.14 |
| Lime842 | 468.609 | 469.214 | 24,093 / 24,081 | 18,164.61 |

Lime gained 2.66% over Oak and 1.99% over Mint.
Of the 1,214 geometries newly eligible relative to Oak, 1,160 used
fewer cycles in the two runs combined, 41 were unchanged and 13 used
more. The median time saved per eligible geometry was 172 ms after
averaging the repeats. Compared with Mint the 448 additional geometries
saved 1,629 cycles over both repeats. Other cases also changed in time,
so these throughput comparisons include effects beyond the predictor.

All 14,196 results passed their own FP64 checks. Worst errors were
0.009473 meV/atom and 4.42721 meV/Å. In the original 192 neutral pairs,
all six runs preserved energy order, with maximum gap error below
0.02923 meV against FP64. The maximum force error in the mixed panel
increased from 4.21026 meV/Å on Oak to 4.42721 on Lime.

### Independent training geometries

Two more panels were reserved for validation. All 3,264 accelerated
results passed. The table gives one launch per version and panel,
so small differences include startup and runtime variation.

| Panel | Version | SCF cycles | Wall, s | Frames per node-hour | Max energy error, meV/atom | Max force error, meV/Å |
|---|---|---:|---:|---:|---:|---:|
| 988 neutral | Oak783 | 10,508 | 241.661 | 14,718.15 | 0.002266 | 2.6491 |
| 988 neutral | Mint806 | 10,275 | 240.845 | 14,767.99 | 0.002243 | 2.6183 |
| 988 neutral | Lime842 | 10,234 | 240.386 | 14,796.20 | 0.002243 | 2.6795 |
| 150 charged | Oak783 | 1,657 | 39.566 | 13,647.95 | 0.004015 | 1.5496 |
| 150 charged | Lime842 | 1,408 | 39.041 | 13,831.57 | 0.004015 | 2.4702 |

The references here are independent FP64 calculations. On these same
1,138 inputs, **zero** FP64 and zero Lime results met both published
OMol25 limits. See the [label comparison](COMPATIBILITY.md) before
combining records from different sources.

### Independent default suite

All 69 core tests, 187 additional SYCL tests, ten parity cases and
twelve full-node cold checks passed. The single cold evaluation took
22.61 s. The cold node run took 32.171 s and averaged 24.999 s per
worker. The sustained run completed 48 frames in 94.548 s. All 72
fixed-geometry counterfactuals passed, with the 60 incremental SCF and
gradient times averaging 13.561 s and reaching 18.540 s. These enzyme
tests use the same solver path as Oak783.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1897 | — |
| Iodomethane | 0.057115 | 0.7403 | — |
| Hexaaquamagnesium | 0.008617 | 0.2217 | — |
| Zinc complex | 0.017076 | 0.3546 | — |
| Iron quintet | 0.001793 | 0.0684 | — |
| Enzyme, one cold evaluation | 0.007303 | 1.2023 | — |
| Enzyme, twelve cold workers | 0.008117 | 1.2369 | — |
| Enzyme, sustained | 0.007943 | 1.2368 | 0.1680 |
| Enzyme, 24 displaced geometries | 0.011720 | 1.5138 | 0.4008 |
| Native and changed charges | 0.008297 | 3.8001 | 0.4847 |
| Small systems, 60 evaluations | 0.057115 | 0.8577 | — |

### Component times for the twenty-eighth build

Each cell compares mean exclusive seconds from the original build
and Lime842, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 57 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.196 | 0.823 → 0.336 | 1.662 → 0.973 | 40.020 → 5.800 |
| Coulomb builds and solves | 0.560 → 0.219 | 0.943 → 0.667 | 2.631 → 1.164 | 23.321 → 2.779 |
| Density-fitting construction | 0.799 → 0.462 | 0.975 → 0.559 | 1.489 → 0.868 | 18.822 → 4.315 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.118 | 1.252 → 0.136 | 8.013 → 0.506 |
| Semilocal potential and grid setup | 2.532 → 0.316 | 2.391 → 1.115 | 5.038 → 1.526 | 17.793 → 4.005 |
| VV10 potential and gradient | 0.216 → 0.079 | 0.579 → 0.219 | 0.919 → 0.639 | 5.157 → 2.022 |
| Overlap and orbital solves | 0.718 → 0.160 | 1.166 → 0.281 | 1.930 → 0.466 | 14.915 → 0.965 |
| SCF updates and initial density | 0.285 → 0.373 | 0.307 → 0.541 | 0.439 → 1.407 | 1.013 → 1.161 |
| Core Hamiltonian and embedding | 0.177 → 0.045 | 0.172 → 0.048 | 0.236 → 0.070 | 1.759 → 0.249 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.002 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.055 | 0.147 → 0.013 | 0.513 → 0.041 | 8.429 → 0.602 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.010 | 1.057 → 0.016 | 13.723 → 0.085 |
| Other Coulomb and exchange forces | 0.473 → 0.185 | 0.630 → 0.272 | 0.985 → 0.457 | 9.859 → 2.252 |
| Other gradient and evaluation | 0.385 → 0.413 | 0.465 → 0.019 | 0.390 → 0.430 | 0.590 → 0.522 |
| Total | 8.619 → 2.613 | 10.752 → 4.200 | 19.454 → 8.197 | 167.818 → 25.267 |
| Mean cycles | 10.500 → 8.000 | 8.000 → 9.000 | 12.500 → 13.000 | 14.500 → 10.000 |

The 74-file source manifest has SHA-256
`460bc73f8d60717d9347a8307ceabeb2f5506124fdf5578ff2993d6cdb1095e9`.
The archive has SHA-256
`dee5e8c3cc66bf3334281a12f586b680825569309877d9101a15cb87eb0d072d`.
The suite log suffixes start with `ji646l842`.

### Repeated measurements on a second node

Each comparison used the same node for four launches in order Oak,
Lime, Lime, Oak. The packed rates exclude one warmup per worker. The
136-atom runs include startup. Each rate divides the total frame count
by the two corresponding wall intervals. The last column counts faster
Lime evaluations at the same tile, worker and position in the batch.

| Atoms | Oak783 per node-hour | Lime842 per node-hour | Rate change | Faster paired evaluations |
|---|---:|---:|---:|---:|
| 21 | 74,156.94 | 79,593.64 | +7.33% | 711/720 |
| 42 | 26,276.06 | 26,219.74 | -0.21% | 178/384 |
| 63 | 8,259.86 | 8,262.39 | +0.03% | 103/192 |
| 136 | 1,820.10 | 1,822.61 | +0.14% | 47/96 |

All 3,168 packed evaluations, including warmups, and all 192 enzyme
evaluations passed the reference checks. The 21-atom runs again took
eight cycles instead of ten. The 42-atom runs took nine cycles in both
versions and the 63-atom runs took thirteen or fourteen. Both versions
took ten cycles on the enzyme. The latter three workloads use solver
paths already present in Oak783. Their timing differences do not
establish additional speedups. These logs use suffixes
`ji647b` through `ji647e`.

### Mixed training panel on the second node

The same four-launch design covered all 2,366 structures per run. Times
include ingestion, startup, evaluation and worker exit. The worker pool
and input order stayed fixed. The runs have log suffixes starting with
`ji647k`.

| Version | First wall, s | Second wall, s | SCF cycles, first / second | Frames per node-hour |
|---|---:|---:|---:|---:|
| Oak783 | 479.544 | 479.136 | 26,188 / 26,174 | 17,769.43 |
| Lime842 | 466.145 | 466.469 | 24,079 / 24,081 | 18,266.09 |

Lime improved throughput by 2.875% and 2.716% in the two orders, or
2.795% across both. The 1,214 newly eligible structures accounted for
4,190 of the 4,202 cycles saved. Their median saving was 173 ms per
structure after averaging both runs. Across the whole panel the median
was 95 ms. Some of the wall time gain came from work outside the newly
eligible cases.

All 9,464 results passed against FP64. Maximum errors were below
0.009473 meV/atom and 4.42723 meV/Å. All 252 same-composition energy
pairs retained their FP64 ordering in every run. The largest gap
error was below 0.02929 meV. The [compatibility audit](COMPATIBILITY.md)
separately assesses agreement with the published training labels.

## Twenty-ninth PVC checkpoint

### Reusing the Coulomb integrals on medium molecules

Fern904 computes a table of three-center integrals once per eligible
calculation. Each SCF iteration contracts the table with the current
density. Storing the auxiliary functions in their spherical basis
reduces storage, and batches unsupported by the contracted integral
kernel keep the regular evaluation. The long- and short-range
coefficients for this table are both one, giving the full Coulomb
interaction. Exchange keeps its own range separation.

The automatic path covers fresh compact restricted force calculations
with 641–1,023 atomic orbitals, default fitting and screening options,
and final energy refinement enabled. It excludes MM charges, external
workspaces and grid response. The table has to fit alongside the
largest actual integral batch, pair indices and solve buffers. Its
budget is the smaller of 8 GiB and half the free bytes above 16 GB.
The code checks again for at least 8 GB free after construction.
These samples cannot reserve memory against concurrent workers.
Insufficient space, unsupported layouts and allocation failures fall
back to the original calculation. The table is released before the
final direct refinement and gradients.

#### Precision check

On diffuse auxiliary bases the fitted coefficients can be sensitive
to small errors in the inverse factors even when the Coulomb matrix
passes its check. Each tabulated fit now forms the residual against
the original FP64 Cholesky factors and applies one correction before
either use of the fitted coefficients.

We tested clusters of one to twelve water molecules twice with three
densities per cluster. The test requested the table directly.
Forty-eight of the 72 comparisons used it, six of those inside the
automatic size range. The rest exercised fallback. All 72 passed
against direct fitting. The maximum absolute differences were below
1.38 × 10⁻⁷ for a fit coefficient, 1.27 × 10⁻¹⁰ for a Coulomb matrix
element and 3.42 × 10⁻¹¹ hartree for the Coulomb energy.

#### Repeated 42-atom benchmark

Four launches ran in the order Lime842, Fern904, Fern904, Lime842.
Each launch used four workers on each of twelve tiles. All 960
evaluations passed, including one warmup per worker. All took nine
SCF cycles. Warm wall throughput improved from 26,223.18 to
26,979.05 frames per node-hour, or +2.882%. The individual orders
gave +2.714% and +3.052%. Fern finished faster in 369 of 384
matched warm evaluations and all 24 paired tile intervals. The log
suffixes start with `ji649a`.

### Coulomb table on the mixed training workload

Each launch used the same ordered list of 2,366 structures and the
same worker limits on one node. Worker assignments can vary. The control
runs bracket the two candidate runs. Wall times include input,
worker startup, evaluation and exit.

| Version | First wall, s | Second wall, s | SCF cycles, first / second | Frames per node-hour |
|---|---:|---:|---:|
| Lime842 | 466.848 | 466.661 | 24,084 / 24,083 | 18,248.58 |
| Fern904 | 463.219 | 463.755 | 24,086 / 24,086 | 18,377.21 |

The paired rate changes were +0.783% and +0.626%, giving
+0.705% pooled. The static criteria cover 472 structures, including
188 assigned to four workers per tile and 284 to two. The timing runs
did not count actual table activations. In that cohort the median
saving was 231 ms per structure after averaging the two launches.
The aggregate cycle counts in this cohort were 9,698 and
9,700 for Lime and Fern respectively.

All 9,464 energies and force arrays passed against the independent
FP64 calculations. Maximum differences were 0.009473 meV/atom and
4.427224 meV/Å. All 252 within-composition energy comparisons
retained the FP64 ordering in each launch. The largest energy-gap
error was 0.029235 meV. The runs are Lime892, Fern893, Fern894
and Lime895. These tests compare implementations of the specified
Hamiltonian. The [compatibility analysis](COMPATIBILITY.md) covers
differences from the published dataset.

### Independent default suite

All 69 core tests, 189 additional SYCL tests, ten parity cases and
twelve cold worker checks passed. The enzyme took 22.64 s in isolation
and 32.125 s wall time for twelve workers, averaging 24.953 s per
worker. The sustained run completed 48 frames in 95.223 s. All
72 fixed-geometry counterfactuals passed. The 60 incremental SCF and
gradient times averaged 13.555 s and reached 18.598 s. The enzyme
is outside the new table range.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1705 | — |
| Iodomethane | 0.057115 | 0.7652 | — |
| Hexaaquamagnesium | 0.008617 | 0.2349 | — |
| Zinc complex | 0.017076 | 0.3575 | — |
| Iron quintet | 0.001793 | 0.0687 | — |
| Enzyme, one cold evaluation | 0.008189 | 1.1698 | — |
| Enzyme, twelve cold workers | 0.007546 | 1.2457 | — |
| Enzyme, sustained | 0.007931 | 1.2559 | 0.1689 |
| Enzyme, 24 displaced geometries | 0.011410 | 1.4837 | 0.4021 |
| Native and changed charges | 0.008298 | 3.8528 | 0.4869 |
| Small systems, 60 evaluations | 0.057115 | 0.8619 | — |

### Component times for the twenty-ninth build

Each cell compares mean exclusive seconds from the original build
and Fern904, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 86 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.201 | 0.823 → 0.335 | 1.662 → 0.977 | 40.020 → 5.792 |
| Coulomb builds and solves | 0.560 → 0.227 | 0.943 → 0.548 | 2.631 → 1.186 | 23.321 → 2.787 |
| Density-fitting construction | 0.799 → 0.474 | 0.975 → 0.527 | 1.489 → 0.870 | 18.822 → 4.313 |
| Integral setup | 1.131 → 0.101 | 1.157 → 0.122 | 1.252 → 0.140 | 8.013 → 0.514 |
| Semilocal potential and grid setup | 2.532 → 0.325 | 2.391 → 1.113 | 5.038 → 1.530 | 17.793 → 3.985 |
| VV10 potential and gradient | 0.216 → 0.080 | 0.579 → 0.215 | 0.919 → 0.637 | 5.157 → 2.013 |
| Overlap and orbital solves | 0.718 → 0.164 | 1.166 → 0.281 | 1.930 → 0.487 | 14.915 → 0.983 |
| SCF updates and initial density | 0.285 → 0.397 | 0.307 → 0.559 | 0.439 → 1.470 | 1.013 → 1.244 |
| Core Hamiltonian and embedding | 0.177 → 0.045 | 0.172 → 0.051 | 0.236 → 0.066 | 1.759 → 0.252 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.002 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.057 | 0.147 → 0.016 | 0.513 → 0.041 | 8.429 → 0.591 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.010 | 1.057 → 0.016 | 13.723 → 0.093 |
| Other Coulomb and exchange forces | 0.473 → 0.191 | 0.630 → 0.308 | 0.985 → 0.451 | 9.859 → 2.227 |
| Other gradient and evaluation | 0.385 → 0.419 | 0.465 → 0.019 | 0.390 → 0.443 | 0.590 → 0.533 |
| Total | 8.619 → 2.693 | 10.752 → 4.107 | 19.454 → 8.318 | 167.818 → 25.327 |
| Mean cycles | 10.500 → 8.000 | 8.000 → 9.000 | 12.500 → 13.000 | 14.500 → 10.000 |

The 74-file source manifest has SHA-256
`e8ba56031b55817f31702d52c3349bb6cb8bac0844b59469b33ab13f93e33c17`.
The archive has SHA-256
`c1f3776483ec17564d49fb1b398bd46824c13110cf705c8d023c48fb61483c7a`.
The suite log suffixes start with `ji648y`.

## Thirtieth PVC checkpoint

### Finer screening for occupied-orbital actions

A group of 16,384 quadrature points needs every basis function that
contributes anywhere in the group. A smaller region usually needs
fewer. Bud916 subdivides a group into sets of 256 points for the
occupied-orbital action and its gradient. It groups sets of similar
width for batched multiplication. The plan belongs to one evaluation
and reuses the existing orbital workspace. The initial construction
of the full potential still uses the original groups.

This keeps the physical grid, signed quadrature weights and shell
screening threshold. The ordering of points within each group, the
per-point support and the order of floating-point reductions can
change. The solver checks that the union of the smaller shell sets
matches the original set. A missing API, incompatible layout or
insufficient workspace can send a call to the existing implementation.
Errors after device submission propagate. The automatic path targets
fresh compact restricted force calculations on centered level-three
grids with 768–1,600 atomic orbitals and up to 160 occupied orbitals.

### Subpanels on the mixed training workload

Four launches on the same Aurora node evaluated the same 2,366
structures each, with the original worker limits. Times run from
input through worker exit. The assignment to particular tiles and
processes can vary. Each output was matched to its own FP64 result.

| Launch | Build | Wall, s | Frames per node-hour | SCF iterations |
|---|---|---:|---:|---:|
| 935 | Fern904 | 461.169 | 18,469.58 | 24,082 |
| 936 | Bud916 | 453.652 | 18,775.61 | 24,089 |
| 937 | Bud916 | 453.515 | 18,781.29 | 24,077 |
| 938 | Fern904 | 460.894 | 18,480.62 | 24,084 |

Throughput rose from 18,475.10 to 18,778.45 frames per node-hour,
**1.64%** over both orders (+1.66% and +1.63%).
Each build took 48,166 SCF iterations across its two runs. All 9,464
results passed, with maximum errors of 0.009473 meV/atom and
4.427236 meV/Å. Each run retained all 252 within-composition energy
orderings against FP64. The largest absolute error in a pair energy
difference was 0.029296 meV.
These comparisons use the project's fixed-grid FP64 controls.
The [published-label differences](COMPATIBILITY.md) still apply.

Of the 1,146 structures in the nominal size and mode
range, 842 were faster after averaging the two
times for each build. The median saving across all 1,146 was
115 ms. Eligibility comes from the input shapes and method.
The four runs did not log individual kernel calls. Structures with
one worker per tile saved a median 135 ms. Those with two saved
95 ms, and those with four took 61 ms longer.
Only 24 of the 60 four-worker structures ran faster.

### Direct check of the installed grid path

The 96-structure development panel ran in both orders on Bud916. One
arm deliberately requested the original parent-grid fallback. Both
arms measured molecular setup through the final device wait, with
verification outside the timed interval. The faster path handled
all 873 eligible visits in its 192 evaluations, including 290 gradient
visits. All 384 evaluations passed against FP64. The largest errors
were 0.001062 meV/atom and 2.23437 meV/Å. The 24 structures using the
Coulomb table on the same tile also exercised the smaller groups.

For each concurrent group we measured the interval from its first
start to its last finish. Comparing summed intervals, throughput
rose 1.00% at one worker per tile and 1.63% at two,
including first use. The first group on each tile took longer with
the new path. After those first groups the gains were 1.91%
and 2.37%, with 38 of 40 and 19 of 20 shorter intervals
respectively after balancing both orders.

### Packed 42-atom comparison

A second comparison targeted the four-worker setting where the
mixed workload had shown a slowdown. All 960 evaluations passed
including the first on each worker. During the 768 warmed evaluations
throughput went from 27,215.9 to 27,393.4 frames per node-hour
(+0.65%). The two run orders gave +0.98% and
+0.32%. Across the two comparisons, 24 of 24 tile
intervals were shorter with Bud916. Including the first evaluation
on every worker, the change in throughput from first start to last
finish was +0.11%. The mixed workload above includes many
different geometries and all worker startup and shutdown costs.

### One interrupted launch

A previous run on another node timed out after one worker went 120 s
without a reply. The two workers sharing its tile both stopped
returning results, while other tiles continued. The logs do not
identify a failing operation. The original run saved 1,129 complete
records. Running the remaining 1,237 inputs separately recovered all
2,366 results in input order and all passed the FP64 checks. The
interrupted run and recovery contribute no throughput measurements.

In the recovery the two inputs we inferred to be outstanding ran
on the same tile, starting 0.131 ms apart and overlapping for
11.883 s. Both converged. A separate replay put the two input
sequences together on each tile. Both
builds completed all 192 requests each with identical cycle counts
for corresponding inputs. The replays overlapped the last two
calculations but did not reproduce the exact start times or the
timeout. Its cause remains open. The four complete launches above
are a fresh comparison.

### Independent default suite

All 69 core tests, 191 additional SYCL tests, ten parity cases and
twelve cold worker checks passed. The enzyme took 22.79 s in isolation
and 32.136 s wall time for twelve workers, averaging 24.961 s per
worker. The sustained run completed 48 frames in 93.787 s. All
72 fixed-geometry counterfactuals passed. The 60 incremental SCF and
gradient times averaged 13.471 s and reached 18.312 s. The enzyme
is outside the subpanel range.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1811 | — |
| Iodomethane | 0.057115 | 0.7722 | — |
| Hexaaquamagnesium | 0.008617 | 0.2246 | — |
| Zinc complex | 0.017076 | 0.3593 | — |
| Iron quintet | 0.001793 | 0.0687 | — |
| Enzyme, one cold evaluation | 0.007465 | 1.1882 | — |
| Enzyme, twelve cold workers | 0.007841 | 1.2461 | — |
| Enzyme, sustained | 0.007847 | 1.2377 | 0.1689 |
| Enzyme, 24 displaced geometries | 0.011049 | 1.4328 | 0.4011 |
| Native and changed charges | 0.008660 | 3.8596 | 0.4888 |
| Small systems, 60 evaluations | 0.057115 | 0.8572 | — |

### Component times for the thirtieth build

Each cell compares mean exclusive seconds from the original build
and Bud916, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 56 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.194 | 0.823 → 0.320 | 1.662 → 0.956 | 40.020 → 5.768 |
| Coulomb builds and solves | 0.560 → 0.219 | 0.943 → 0.532 | 2.631 → 1.156 | 23.321 → 2.755 |
| Density-fitting construction | 0.799 → 0.466 | 0.975 → 0.524 | 1.489 → 0.865 | 18.822 → 4.275 |
| Integral setup | 1.131 → 0.099 | 1.157 → 0.120 | 1.252 → 0.139 | 8.013 → 0.509 |
| Semilocal potential and grid setup | 2.532 → 0.318 | 2.391 → 1.258 | 5.038 → 1.518 | 17.793 → 3.966 |
| VV10 potential and gradient | 0.216 → 0.079 | 0.579 → 0.325 | 0.919 → 0.634 | 5.157 → 2.004 |
| Overlap and orbital solves | 0.718 → 0.161 | 1.166 → 0.272 | 1.930 → 0.469 | 14.915 → 0.968 |
| SCF updates and initial density | 0.285 → 0.389 | 0.307 → 0.550 | 0.439 → 1.409 | 1.013 → 1.182 |
| Core Hamiltonian and embedding | 0.177 → 0.044 | 0.172 → 0.049 | 0.236 → 0.070 | 1.759 → 0.246 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.003 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.055 | 0.147 → 0.014 | 0.513 → 0.041 | 8.429 → 0.590 |
| Rys derivatives including embedding | 0.162 → 0.007 | 0.451 → 0.009 | 1.057 → 0.016 | 13.723 → 0.090 |
| Other Coulomb and exchange forces | 0.473 → 0.186 | 0.630 → 0.289 | 0.985 → 0.448 | 9.859 → 2.231 |
| Other gradient and evaluation | 0.385 → 0.426 | 0.465 → 0.018 | 0.390 → 0.435 | 0.590 → 0.525 |
| Total | 8.619 → 2.646 | 10.752 → 4.283 | 19.454 → 8.158 | 167.818 → 25.111 |
| Mean cycles | 10.500 → 8.000 | 8.000 → 9.000 | 12.500 → 13.000 | 14.500 → 10.000 |

The 75-file source manifest has SHA-256
`55ebe773910c82a82a144d503d3c2d330b4365278eaed91e42857da639e5b14a`.
The archive has SHA-256
`ef35aa5933ee6167effdd6bc7fe89b70a9899b79a5782342fac55d9811572bdf`.
The suite log suffixes start with `ji649g`.

## Thirty-first PVC checkpoint

### Balance the exchange projection

The screened triangular product for density fitting uses a different
number of terms in each 32-row block. A group with a few long dot
products can keep its neighbors waiting. Cedar945 counts the enabled
eight-term products in each band of output columns and schedules rows
of similar cost together. The sort covers at most 128 blocks at a time.
The original row number breaks ties. Temporary counts and indices fit
in the storage released by screening.

Each dot product uses its original mask, summation order and output
address. On all twelve tiles, a separate implementation reproduced
126,932,872,032 FP64 results bit for bit on the enzyme. The checks also
covered 336,385 order entries across the 126 different panels and
936 synthetic cases. This schedule leaves the grid method, convergence
tests and public interfaces unchanged.

### Sustained enzyme throughput

Two comparisons isolate this schedule. The first uses the previous
grid code. The second adds the same change to Bud916. Each comparison
uses four runs of 48 frames in baseline, trial, trial, baseline order.
Each run includes the first evaluation in each worker and three repeats.
The pooled rate divides 96 frames by the two measured wall intervals.
The last columns count faster paired evaluations and faster four-frame
spans on the same tile.

| Builds | Frames per node-hour | First order | Reverse order | Pooled | Frames faster | Spans faster |
|---|---:|---:|---:|---:|---:|---:|
| Fern904 → Alder926 | 1,841.52 → 1,850.37 | +0.448% | +0.514% | +0.481% | 89/96 | 23/24 |
| Bud916 → Cedar945 | 1,841.83 → 1,850.52 | +0.415% | +0.529% | +0.472% | 85/96 | 23/24 |

All 384 evaluations converged in ten cycles. For Bud916 and Cedar945
the mean paired evaluation saving was 87.1 ms. Maximum errors across
their comparison were 0.008154 meV/atom and 1.2438 and 0.1696 meV/Å
for QM and MM forces. The schedule applies to the large screened fit.
Use the earlier mixed workload comparison to assess compact throughput.
The order checks used log suffixes `ji650m` and `ji651c`. The installed
FP64 replay used `ji651b0_Check955`.

### Independent default suite

All 69 core tests, 191 additional SYCL tests, ten parity cases and
twelve cold worker checks passed. The enzyme took 22.62 s in isolation
and 32.003 s wall time for twelve workers, averaging 24.749 s per
worker. The sustained run completed 48 frames in 93.474 s. All
72 fixed-geometry counterfactuals passed. The 60 incremental SCF and
gradient times averaged 13.475 s and reached 18.323 s.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1890 | — |
| Iodomethane | 0.057115 | 0.7672 | — |
| Hexaaquamagnesium | 0.008617 | 0.2151 | — |
| Zinc complex | 0.017076 | 0.3584 | — |
| Iron quintet | 0.001793 | 0.0682 | — |
| Enzyme, one cold evaluation | 0.007321 | 1.1702 | — |
| Enzyme, twelve cold workers | 0.007545 | 1.2096 | — |
| Enzyme, sustained | 0.008075 | 1.2274 | 0.1691 |
| Enzyme, 24 displaced geometries | 0.011576 | 1.4940 | 0.3963 |
| Native and changed charges | 0.008645 | 3.8522 | 0.4909 |
| Small systems, 60 evaluations | 0.057115 | 0.8514 | — |

### Component times for the thirty-first build

Each cell compares mean exclusive seconds from the original build
and Cedar945, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 66 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.196 | 0.823 → 0.325 | 1.662 → 0.954 | 40.020 → 5.826 |
| Coulomb builds and solves | 0.560 → 0.224 | 0.943 → 0.538 | 2.631 → 1.161 | 23.321 → 2.754 |
| Density-fitting construction | 0.799 → 0.465 | 0.975 → 0.521 | 1.489 → 0.866 | 18.822 → 4.223 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.121 | 1.252 → 0.140 | 8.013 → 0.505 |
| Semilocal potential and grid setup | 2.532 → 0.318 | 2.391 → 1.248 | 5.038 → 1.518 | 17.793 → 3.963 |
| VV10 potential and gradient | 0.216 → 0.080 | 0.579 → 0.322 | 0.919 → 0.630 | 5.157 → 2.007 |
| Overlap and orbital solves | 0.718 → 0.168 | 1.166 → 0.274 | 1.930 → 0.456 | 14.915 → 0.967 |
| SCF updates and initial density | 0.285 → 0.393 | 0.307 → 0.534 | 0.439 → 1.399 | 1.013 → 1.229 |
| Core Hamiltonian and embedding | 0.177 → 0.045 | 0.172 → 0.048 | 0.236 → 0.068 | 1.759 → 0.249 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.002 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.056 | 0.147 → 0.014 | 0.513 → 0.040 | 8.429 → 0.597 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.009 | 1.057 → 0.016 | 13.723 → 0.089 |
| Other Coulomb and exchange forces | 0.473 → 0.187 | 0.630 → 0.302 | 0.985 → 0.451 | 9.859 → 2.227 |
| Other gradient and evaluation | 0.385 → 0.419 | 0.465 → 0.018 | 0.390 → 0.439 | 0.590 → 0.530 |
| Total | 8.619 → 2.661 | 10.752 → 4.277 | 19.454 → 8.142 | 167.818 → 25.169 |
| Mean cycles | 10.500 → 8.000 | 8.000 → 9.000 | 12.500 → 13.000 | 14.500 → 10.000 |

The 75-file source manifest has SHA-256
`21766f6b8dd300f486f9b3239a425a04c49ccecdafbafd92fc14485fb26a36bc`.
The archive has SHA-256
`c2a285fe4fbf2e34ec8648334eee601410a68b7b0be8073d5e24578e697c5990`.
The suite log suffixes start with `ji651a`.

## Thirty-second PVC checkpoint

### Repeated charges at one geometry

Pine1002 reuses the exchange factorization within a fixed-geometry
batch. For eligible large restricted calculations, each new density
still supplies its own occupied orbitals. Contracting the fitted
integrals with those orbitals gives the exchange action needed for
the occupied space. A symmetric update keeps the virtual block of
a reference from this geometry. The first environment supplies the
reference for subsequent fields. The call discards this state on exit.

The split FP16 calculation accumulates sixteen pieces of the leading
product in FP32, adds the two cross terms and reduces the partial sums
in FP64. A missing native operation, unsupported layout or insufficient
storage leaves the full exchange route available. A nonfinite action or
completed matrix triggers a fresh full calculation. A rejected final
exchange build in the first field disables fitted exchange for the
remaining fields. Native execution errors propagate.

Two changes free space during force evaluation. The gradient transform
uses two disjoint triangular views inside its unwritten output. The
Coulomb and exchange derivatives consume the occupied fit before VV10
starts, while the four force terms are added in the original order.
The first VV10 derivative and reference potential can then share the
same fresh density and signed weights. On the enzyme this halves the
orbital cache from 4.985 to 2.493 GB. The guard still budgets for the
larger cache. Later fields keep computing their own derivatives.

The orbital solver can also certify the virtual spectral bound with
up to three successive Gram products. An inconclusive bound goes to
the existing fallback. The grids, convergence tolerances and checks
against FP64 are unchanged.

### Matched six-field comparison

Twelve workers per run evaluated native, half, vacuum, randomly
perturbed, local and quadrupole fields in that order. Four launches
used Cedar945, Pine1002, Pine1002 and Cedar945. Each rate uses the
time from the first process start through the last exit, including
imports, setup and all six solves. The per-worker column times the
public call. Follow-up times count SCF and both gradients separately
from setup. All 288 evaluations passed.

| Run | Mean six-field call, s | First SCF and gradients, s | Mean follow-up, s | Full node wall, s |
|---|---:|---:|---:|---:|
| 1. Cedar945 | 102.434 | 33.948 | 13.483 | 105.030 |
| 2. Pine1002 | 90.084 | 26.533 | 12.496 | 92.615 |
| 3. Pine1002 | 90.107 | 26.510 | 12.504 | 92.578 |
| 4. Cedar945 | 102.259 | 33.879 | 13.462 | 104.728 |

The mean call fell from 102.347 to 90.095 s, with 24 of 24 matched calls faster.
The node delivered 2,471.42 and 2,799.24 fields per hour, respectively, a
13.26% increase (13.40% and 13.12% in the two orders). Mean follow-up
time fell from 13.472 to 12.500 s. The first field used one fewer
SCF cycle in all 24 comparisons. All 120 matched follow-ups ran faster
with unchanged cycle counts. The largest Pine1002 errors were
0.012538 meV/atom for energy, 3.3482 meV/Å for QM forces and
0.4136 meV/Å for MM forces. This comparison measures the combined changes. Each call used one geometry throughout.
Source and library hashes were read during the fourth launch. The
first pair also measured an improvement without that background read.

### Field order, failure recovery and displaced geometries

A separate instrumented run checked 72 evaluations. All twelve first
fields published a complete VV10 matrix. The remaining sixty used the
gradient path. All 326 fitted exchange actions finished their 108
blocks. In another 24 solves, the tests simulated a missing operation,
allocation failure, incomplete block order, and invalid results early
or late in the first or a later field. All passed. Reordering the fields
on twelve tiles covered all 30 directions from one starting environment
to another twice. All 72 uninstrumented solves passed, with maxima
0.012404 meV/atom, 4.2717 meV/Å on QM forces and 0.5500 meV/Å
on MM forces. The average follow-up in these varied orders took
13.482 s. Two series evaluating the same perturbed field could
still differ by 6.7025 meV/Å on a QM force component. For that
component the half-charge and vacuum starts gave errors of opposite
signs against FP64. Individual reference checks do not bound the
difference between two histories to 5 meV/Å.

A further check used twelve displaced geometries. For each, both field
orders used the same two independent FP64 controls. Cedar945 passed 47
of 48 solves. At displacement 11, vacuum followed by native charges
gave a peak QM force error of 5.03345 meV/Å. Eleven of twelve additional
repeats of that switch exceeded 5 meV/Å on the same Cartesian component.
The reverse direction passed all twelve times.

Pine1002 passed all 48 solves and all 48 evaluations in the repeats.
Its worst repeat was 4.91153 meV/Å. This leaves a margin of just
0.08847 meV/Å on this check. The public command also passed a separate
24-evaluation run. The [benchmark guide](README.md#fixed-geometry)
gives commands for both directions. A pass measures agreement with
the specified PySCF reference. The
[published-label discrepancy](COMPATIBILITY.md) remains open.

### Sensitivity to the starting field

On the same geometry, [field_order.py](README.md#check-sensitivity-to-the-starting-field)
repeated the six-field check in 12 orders on a second node. All 72
evaluations passed. The largest QM force difference at a fixed
target was 0.458 meV/Å among 36 pairs with the same starting field
and 6.843 meV/Å among 360 pairs with different starts. The latter
group had 47 differences of at least 5 meV/Å. Pairs share samples.

Four separate diagnostic launches tested how much of this difference
could be reduced. Each used the same 12 orders and the same starting
build. The extra iteration required another successful convergence
check on every follow-up. The VV10 change refreshed the potential once
on the new density for the 44 follow-ups that would otherwise retain
the initial value. The other 16 already refreshed it.

| Diagnostic | Mean follow-up, s | Worst QM error vs FP64, meV/Å | Largest QM spread, meV/Å | Pairs ≥5, out of 360 |
|---|---:|---:|---:|---:|
| Standard solver with logging | 13.472 | 4.254 | 6.873 | 50 |
| One extra iteration | 15.998 | 2.424 | 3.814 | 0 |
| Refresh VV10 | 14.233 | 4.350 | 6.511 | 44 |
| Both | 16.755 | 2.119 | 3.594 | 0 |

All 288 evaluations passed. With either VV10 schedule, one extra
iteration reduced the maximum QM error on every one of 60 follow-ups.
It cost about 2.53 s each. Refreshing VV10 alone left most of the
spread. These comparisons use the same geometry and six synthetic
fields. They describe solver sensitivity on that test. Both interventions
remain outside the default path. The log prefixes were
`ji656a` through `ji656d` for the diagnostics and `ji656e` for the
standalone benchmark.

### Independent default suite

All 69 core tests, 198 additional SYCL tests, ten parity cases and
twelve cold worker checks passed. The enzyme took 22.55 s on
one tile and 32.091 s wall time on twelve tiles, averaging 24.801 s
per worker. The sustained run completed 48 frames in 93.514 s.
All 792 packed evaluations passed. The 60 additional fields in
the independent suite took 12.503 s on average and at most 17.408 s
for SCF and both gradients. Rates outside the matched six-field
comparison are separate measurements on the default suite. The
63-atom rate was about 1% lower than in the previous checkpoint.
The sustained 136-atom rate changed by less than 0.05%.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1899 | — |
| Iodomethane | 0.057115 | 0.7652 | — |
| Hexaaquamagnesium | 0.008617 | 0.2588 | — |
| Zinc complex | 0.017076 | 0.3644 | — |
| Iron quintet | 0.001793 | 0.0683 | — |
| Enzyme, one cold evaluation | 0.007515 | 1.1572 | — |
| Enzyme, twelve cold workers | 0.007954 | 1.2250 | — |
| Enzyme, sustained | 0.007808 | 1.2435 | 0.1684 |
| Enzyme, 24 displaced geometries | 0.011376 | 1.4879 | 0.4042 |
| Native and changed charges | 0.012455 | 3.2730 | 0.4110 |
| Small systems, 60 evaluations | 0.057115 | 0.8369 | — |

### Component times for the thirty-second build

Each cell compares mean exclusive seconds from the original build
and Pine1002, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 56 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.190 | 0.823 → 0.316 | 1.662 → 0.991 | 40.020 → 5.836 |
| Coulomb builds and solves | 0.560 → 0.218 | 0.943 → 0.532 | 2.631 → 1.201 | 23.321 → 2.746 |
| Density-fitting construction | 0.799 → 0.466 | 0.975 → 0.522 | 1.489 → 0.856 | 18.822 → 4.218 |
| Integral setup | 1.131 → 0.101 | 1.157 → 0.121 | 1.252 → 0.139 | 8.013 → 0.509 |
| Semilocal potential and grid setup | 2.532 → 0.318 | 2.391 → 1.213 | 5.038 → 1.637 | 17.793 → 3.973 |
| VV10 potential and gradient | 0.216 → 0.079 | 0.579 → 0.272 | 0.919 → 0.625 | 5.157 → 2.008 |
| Overlap and orbital solves | 0.718 → 0.166 | 1.166 → 0.275 | 1.930 → 0.476 | 14.915 → 0.962 |
| SCF updates and initial density | 0.285 → 0.385 | 0.307 → 0.546 | 0.439 → 1.425 | 1.013 → 1.263 |
| Core Hamiltonian and embedding | 0.177 → 0.045 | 0.172 → 0.049 | 0.236 → 0.072 | 1.759 → 0.247 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.159 | 0.913 → 0.002 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.055 | 0.147 → 0.029 | 0.513 → 0.039 | 8.429 → 0.605 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.009 | 1.057 → 0.016 | 13.723 → 0.088 |
| Other Coulomb and exchange forces | 0.473 → 0.191 | 0.630 → 0.292 | 0.985 → 0.448 | 9.859 → 2.230 |
| Other gradient and evaluation | 0.385 → 0.421 | 0.465 → 0.019 | 0.390 → 0.437 | 0.590 → 0.543 |
| Total | 8.619 → 2.643 | 10.752 → 4.354 | 19.454 → 8.364 | 167.818 → 25.230 |
| Mean cycles | 10.500 → 8.000 | 8.000 → 9.000 | 12.500 → 13.500 | 14.500 → 10.000 |

The 76-file source manifest has SHA-256
`be74b67b90b2351bd47f63a24bf20d276116efdc46661696c91c3caf9f09c038`.
The archive has SHA-256
`9640e03af921b97f8077aa1a380a67a0ef1db076bbb65caf26ecad2657ee66a1`.
The default suite used the `ji655a` log prefix. The matched field
runs used `ji655l`. The field order check used `ji655m`.

## Thirty-third PVC checkpoint

### Computing the change in the semilocal potential

Cypress1053 reduces the cost of changing the MM charges while keeping
the atoms fixed. In eligible large restricted calculations the first
environment supplies a full fine-grid matrix and five signed coefficients
per point. The enzyme uses 158.15 MB of host storage for this reference.
It lasts only for this call. Each full integration still computes the
density, energy and requested gradient at the current orbitals.

In later fields, the code subtracts the stored coefficients from the
current values. It applies this difference to the current occupied
orbitals. A symmetric matrix completion keeps the virtual block of
the reference. This approximation can change the SCF trajectory.
The force calculation uses the current coefficients, including negative
weights, with the original grid, screening and acceptance checks.

The products use FP16 inputs scaled by powers of two and FP32
accumulation. The result and symmetric completion use FP64. The native
path works inside existing device buffers. An unsupported layout, missing
operation, insufficient space or FP16 input overflow returns control to
the ordinary full integration before publishing any trial outputs.
A native execution failure aborts the calculation.

### Six fields on the same enzyme

The comparison used the same node, one worker per tile and the same
sequence of native, half, vacuum, randomly perturbed, local and quadrupole
fields. The order of the two builds was reversed in the second pair.
Each node rate includes process startup, imports, setup and all 72
calculations through the final exit. The mean call measures the public
function. The first and follow-up columns measure SCF and both gradients.
All 288 calculations passed the reference checks.

| Run | Mean six-field call, s | First field, s | Mean follow-up, s | Node wall, s |
|---|---:|---:|---:|---:|
| 1. Pine1002 | 89.863 | 26.452 | 12.471 | 93.002 |
| 2. Cypress1053 | 87.687 | 26.568 | 12.010 | 91.022 |
| 3. Cypress1053 | 87.530 | 26.445 | 12.009 | 90.760 |
| 4. Pine1002 | 89.730 | 26.352 | 12.467 | 93.014 |

Pooled throughput increased from 2,786.86 to 2,851.76 fields per node-hour,
a gain of 2.33%. The two launch orders gave 2.18% and 2.48%.
The mean six-field call fell from 89.796 to 87.608 s, with 24 of 24
matched calls faster. Each follow-up averaged 12.469 s on Pine1002
and 12.009 s on Cypress1053. The new calculation was faster on
120 of 120 follow-ups. The two builds took equal numbers of SCF
cycles in 24 of 24 first fields and 120 of 120 follow-ups.
Preparing the first field took 0.104 s longer on average. Later fields
saved 0.459 s each, ranging from 0.287 to 0.787 s. An independent CPU
calculation on six reserved cores finished during the first Cypress run.
The reverse pair ran after that calculation ended.
The largest Cypress1053 errors were 0.012521 meV/atom for energy,
3.3433 meV/Å for QM forces and 0.4119 meV/Å for MM forces.

### Different starting fields and fallback checks

Changing the first environment can change the final forces for the
same target. On the enzyme, each of the six environments came first
twice. All 72 results passed against their own FP64 controls. The
peak errors were 0.012502 meV/atom for energy, 4.2466 meV/Å for QM forces
and 0.5602 meV/Å for MM forces. The mean follow-up took 12.969 s.

For identical starts, the largest change in a QM force component
at the same target was 0.306 meV/Å. Across different starts,
48 of 360 comparisons reached at least 5 meV/Å, with a peak of
6.7881 meV/Å. Two results can fall on opposite sides of their common
reference and individually pass the 5 meV/Å limit. Record the starting
environment when comparing runs. These tests do not establish order
independence.

The twelve previously fixed displacements passed all 48 evaluations
of their paired environments in both orders. The largest QM force error
was 4.88167 meV/Å. A separate 48-evaluation repeat of displacement 11
passed with a peak of 4.89934 meV/Å for vacuum followed by native
charges. That leaves 0.10066 meV/Å of margin on this test.

Two instrumented launches checked the routes separately. All twelve
reference captures and 172 later fine-grid applications succeeded in the
first. In the second, four simulated capture refusals disabled reuse for
those series. In the other series, 62 later applications used the full
fallback and 56 used the fast path. The 144 calculations passed. Neither
instrumented run contributed to the speed comparison.

### Default settings on twelve PVC tiles

All 69 core tests, 200 additional SYCL tests, ten parity cases and
twelve cold enzyme evaluations passed. Each cold enzyme evaluation
used ten SCF cycles. All 792 packed solves, 48 sustained solves and
72 fixed-geometry calculations passed. The 60 follow-ups in this
separate fixed-geometry run averaged 12.021 s and took at most
16.795 s for SCF and both gradients. The extra checks included
60 checks against the original GPU reference, 60 against the CPU
reference, twelve gas-phase and twelve protein profiles, and
24 displaced calculations. The table reports peak
absolute errors in the standard checks.

Compared with the previous independent suite, packed rates were 1.16%,
1.32% and 0.27% lower for 21, 42 and 63 atoms. Sustained enzyme throughput
was 0.72% lower. These workloads skip the new calculation. The paired
timings above measure only the six-field workload.

| Reference comparison | Energy, meV/atom | QM force, meV/Å | MM force, meV/Å |
|---|---:|---:|---:|
| Acetate | 0.005357 | 0.1688 | — |
| Iodomethane | 0.057115 | 0.7444 | — |
| Hexaaquamagnesium | 0.008617 | 0.2405 | — |
| Zinc complex | 0.017076 | 0.3610 | — |
| Iron quintet | 0.001793 | 0.0685 | — |
| Enzyme, one cold evaluation | 0.007206 | 1.1841 | — |
| Enzyme, twelve cold workers | 0.007975 | 1.2518 | — |
| Enzyme, sustained | 0.007966 | 1.2352 | 0.1671 |
| Enzyme, 24 displaced geometries | 0.011455 | 1.4852 | 0.4029 |
| Native and changed charges | 0.012426 | 3.3423 | 0.4120 |
| Small systems, 60 evaluations | 0.057115 | 0.8585 | — |

The second comparison used separate CPU calculations on the five small
systems at four geometries each. Coordinates matched exactly in bohr.
The CPU forces included the auxiliary-basis response.

| GPU calculation against CPU | Passed | Energy, meV/atom | Force, meV/Å |
|---|---:|---:|---:|
| Full precision | 20/20 | 0.0004571 | 0.010608 |
| Automatic | 20/20 | 0.0017717 | 0.421702 |
| 16-bit integers | 20/20 | 0.0566646 | 0.863298 |
| FP32 | 20/20 | 0.0019834 | 0.801455 |

### Component times for the thirty-third build

Each cell compares mean exclusive seconds from the original build
and Cypress1053, in that order. The synchronized profiles are independent
of the throughput runs. They include startup on each worker. Each
column uses two normal profiles for a small system or six for the
enzyme. A separate set of twelve profiles traced individual kernels.
All 24 passed. Unassigned time stayed below 62 microseconds per frame.
The final fine-grid calculation can produce both the potential and
the semilocal gradient. Its time is included with the potential.
The original runs used log suffixes `807jz1_Base` and `807jz2_Base`.

| Work | 21 atoms | 42 atoms | 63 atoms | 136 atoms |
|---|---:|---:|---:|---:|
| Exchange and predictors | 0.919 → 0.193 | 0.823 → 0.319 | 1.662 → 1.192 | 40.020 → 5.800 |
| Coulomb builds and solves | 0.560 → 0.220 | 0.943 → 0.533 | 2.631 → 1.193 | 23.321 → 2.754 |
| Density-fitting construction | 0.799 → 0.466 | 0.975 → 0.519 | 1.489 → 0.855 | 18.822 → 4.216 |
| Integral setup | 1.131 → 0.100 | 1.157 → 0.120 | 1.252 → 0.140 | 8.013 → 0.508 |
| Semilocal potential and grid setup | 2.532 → 0.316 | 2.391 → 1.234 | 5.038 → 1.650 | 17.793 → 3.952 |
| VV10 potential and gradient | 0.216 → 0.080 | 0.579 → 0.318 | 0.919 → 0.630 | 5.157 → 1.995 |
| Overlap and orbital solves | 0.718 → 0.162 | 1.166 → 0.280 | 1.930 → 0.480 | 14.915 → 0.962 |
| SCF updates and initial density | 0.285 → 0.385 | 0.307 → 0.537 | 0.439 → 1.427 | 1.013 → 1.249 |
| Core Hamiltonian and embedding | 0.177 → 0.044 | 0.172 → 0.050 | 0.236 → 0.069 | 1.759 → 0.247 |
| Semilocal gradient | 0.180 → 0.002 | 0.548 → 0.002 | 0.913 → 0.002 | 4.405 → 0.003 |
| Occupied fitting for forces | 0.083 → 0.055 | 0.147 → 0.014 | 0.513 → 0.041 | 8.429 → 0.602 |
| Rys derivatives including embedding | 0.162 → 0.008 | 0.451 → 0.009 | 1.057 → 0.016 | 13.723 → 0.087 |
| Other Coulomb and exchange forces | 0.473 → 0.195 | 0.630 → 0.293 | 0.985 → 0.452 | 9.859 → 2.235 |
| Other gradient and evaluation | 0.385 → 0.408 | 0.465 → 0.018 | 0.390 → 0.436 | 0.590 → 0.517 |
| Total | 8.619 → 2.634 | 10.752 → 4.248 | 19.454 → 8.584 | 167.818 → 25.126 |
| Mean cycles | 10.500 → 8.000 | 8.000 → 9.000 | 12.500 → 13.500 | 14.500 → 10.000 |

The 77-file source manifest has SHA-256
`7bb8d5642e2a60cd98805b6c69c39423b4babe2564cbd7aebd227d711acba2f6`.
The archive has SHA-256
`538c16ad35e5c1328531dc44969019a63e8ddbbf2f0a4c2f040d5f904f363260`.
The default suite used the `ji658a` prefix. The displacement, repeat,
field order, matched timing and instrumented runs used `ji658b` through
`ji658i`.

### Mixed training workload on Cypress1053

The same 2,366 development geometries used in the [mixed training
workload](#subpanels-on-the-mixed-training-workload) ran in 454.347 s from
input ingest to exit, or 18,746.92 structures per node-hour. All 2,366
passed their original FP64 checks. The largest errors were
0.009473 meV/atom in energy and 4.42718 meV/Å in force.
The 252 comparisons at matching composition, charge and multiplicity
retained their energy order, including the 192 designated pairs.
The largest gap error was 0.029151 meV.

The panel contained 365 ions. All inputs were singlets with 3–55 atoms.
This single run checks ordinary evaluation on varied molecules. Each
structure has its own geometry and gets no fixed-geometry reuse. The
throughput improvement above applies to changing fields. The
[comparison with published labels](COMPATIBILITY.md) remains a separate
requirement for extending OMol25.
