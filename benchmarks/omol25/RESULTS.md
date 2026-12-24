# Aurora PVC measurements

These results use one Aurora node with twelve PVC tiles. The [benchmark
guide](README.md) gives the fixtures, acceptance criteria and timing
boundaries. All times below are seconds. A tile rate multiplied by twelve
is a projection unless all twelve tiles were timed together.

## Starting point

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
All 10 external parity comparisons passed, covering each of the five
small systems in both int16 and float32 storage. All 12 enzyme tiles
passed the external worker. The largest errors were as follows.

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
