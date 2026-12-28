# OMol25 throughput on Aurora

Run these programs from the repository root on an allocated compute node.
They use the public evaluator with its default arguments. Each frame must
converge, have an absolute energy error below 0.15 meV per QM atom and
have every Cartesian gradient component within 5 meV/Å of the reference.
For QM/MM, both QM and MM gradients must pass.

**Dataset compatibility is unresolved.** A successful PVC certification
shows agreement with the specified FP64 engine. The [published-label
comparison](COMPATIBILITY.md) found conflicting energy tolerances on
real molecules. Score the raw outputs against independent OMol25 labels
before combining datasets.

## Environment

Use a fresh SYCL build for PVC as described in the [build instructions](../../README.md).
Activate the environment with PySCF, the GPU4PySCF build, dpnp and pytest.
The example assumes the in-tree libraries have been built. Set the runtime
and affinity before importing Python packages that initialize SYCL.

```bash
module load frameworks/2026.1.0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPU4PYSCF_BACKEND=sycl ZE_FLAT_DEVICE_HIERARCHY=FLAT
export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1 SYCL_CACHE_PERSISTENT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TBB_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export OCL_ICD_FILENAMES=$(printf '%s' "${OCL_ICD_FILENAMES:-}" | tr : '\n' | grep -v libintelocl | paste -sd: -)
bench=benchmarks/omol25
refs=$PWD/omol25-refs
mkdir -p "$refs"
```

Use a node-local SYCL cache when launching many processes. Check that
`GPU4PYSCF_BACKEND` is the only `GPU4PYSCF_*` setting. Record the revision,
device visibility, library versions and whether the cache was prepopulated.
All paths below must be visible on the compute node. Reference creation and
per-frame output use exclusive file creation to protect existing data.

## Independent molecules

The small fixtures are one, two and three copies of a neutral cluster of
acetate, ammonium and three water molecules. Compute independent FP64
references once. Keep them fixed when comparing builds.

```bash
for n in 21 42 63; do
    python "$bench/packing.py" "$n" "$refs/ref$n.npz" --make-reference
done
python "$bench/packing.py" 21 "$refs/ref21.npz" --tiles 12 --workers 6 --frames 5 --output p21.jsonl
python "$bench/packing.py" 42 "$refs/ref42.npz" --tiles 12 --workers 4 --frames 5 --output p42.jsonl
python "$bench/packing.py" 63 "$refs/ref63.npz" --tiles 12 --workers 2 --frames 5 --output p63.jsonl
```

Launch one parent per node. It spawns a process per worker and binds each
process to one PVC tile and the corresponding CPU cores. The packing limits
apply to these fixtures. The [fourteenth PVC checkpoint](RESULTS.md#fourteenth-pvc-checkpoint)
measured 540.5 frames per tile-hour on 63 atoms with two workers and
529.3 with three. Both passed all checks. Two workers leave more memory
free for inputs of varying sizes. Molecules with more basis functions
or a different spin may require fewer workers.

The default is one checked warmup per worker. Each evaluation reconstructs
the molecule and solves it from scratch. After a barrier, the measured wall
time spans the earliest timed frame start through the last worker's final
evaluation. This includes molecule construction, intervening comparisons
and stragglers. It excludes process startup and the final comparison.
Use `wall_rate_all_tiles` with 12 tiles for measured frames per node-hour.
`mean_rate_per_tile` uses the mean evaluator time and excludes imbalance.
Use an external timer around the command to measure total job cost.

## Enzyme QM/MM

Set `bundle` to an NPZ containing a single 136-atom closed-shell QM geometry.
It must contain `qm_elements` (strings), `qm_positions_nm` (136 × 3),
`charge` (integer QM charge), `mm_positions_nm` (M × 3) and
`mm_charges_e` (M). Coordinates are converted from nm to Å exactly once.
Reference NPZs store `e_tot` in Hartree and `g_qm` and `g_mm` in Hartree/Bohr.

```bash
ZE_AFFINITY_MASK=0,1,2,3 ONEAPI_DEVICE_SELECTOR=level_zero:0,1,2,3 \
    python "$bench/counterfactuals.py" "$bundle" "$refs" --cases native --make-reference
python "$bench/packing.py" 136 "$refs/fp64_native.npz" --bundle "$bundle" \
    --tiles 12 --workers 1 --warmup 0 --frames 3 --output sustained.jsonl
ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    python "$bench/anatomy.py" 136 "$refs/fp64_native.npz" --bundle "$bundle" --deep
```

The synchronized profile splits nested calls into inclusive and exclusive
times. Add only exclusive times and the residual to reproduce the profiled
wall clock. Profiling changes synchronization and timing. Use separate
unprofiled runs for throughput. The profile also accepts the small fixtures,
for example `anatomy.py 21 "$refs/ref21.npz"`.

## Fixed geometry

Build a separate FP64 reference for each remaining charge distribution.
These are synthetic variations for testing. The batch retains the same QM
coordinates, basis, charge and spin, with independent MM potentials.

```bash
ZE_AFFINITY_MASK=0,1,2,3 ONEAPI_DEVICE_SELECTOR=level_zero:0,1,2,3 \
    python "$bench/counterfactuals.py" "$bundle" "$refs" --cases half vac alt local quad --make-reference
ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    python "$bench/counterfactuals.py" "$bundle" "$refs"
```

```python
from gpu4pyscf.dft.omol25 import evaluate_omol25_counterfactuals

results = evaluate_omol25_counterfactuals(
    mol, [(xyz, charges), (xyz, 0.5 * charges), None], mm_unit="Ang")
```

The first environment pays setup costs. Report the SCF and gradient times
of the remaining environments separately. The evaluator can reuse integral
data and the first converged density within the batch. Its workspace is
discarded on return. A new QM geometry requires a new call.

On supported large restricted calculations, the solver keeps the first
field's fine-grid potential and five signed coefficients per grid point
in host memory. For the 136-atom example these arrays total about 158 MB.
Later solves apply the change in those coefficients to the current
occupied orbitals. Each full integration computes the density and energy
again, and each force uses the current field. If the reference or the
required scratch space is unavailable, the solver uses the ordinary
matrix calculation. There is no additional option to set.

Use `--displacement` to repeat the field sequence on any of the 36 enzyme
geometries in `perturbations.py`. Switching the starting field can change
the converged forces enough to matter near the acceptance limit. Use both
orders with the same two independent references. For example, geometry
11 tests the switch between vacuum and the native embedding.

```bash
ZE_AFFINITY_MASK=0,1,2,3 ONEAPI_DEVICE_SELECTOR=level_zero:0,1,2,3 \
    python "$bench/counterfactuals.py" "$bundle" "$refs" --displacement 11 --cases native vac --make-reference
ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    python "$bench/counterfactuals.py" "$bundle" "$refs" --displacement 11 --cases vac native
ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    python "$bench/counterfactuals.py" "$bundle" "$refs" --displacement 11 --cases native vac
```

If `perturbations.py` already wrote `fp64_d11.npz`, request only
`--cases vac --make-reference` to add `fp64_d11_vac.npz`. Reference
creation refuses to overwrite an existing file. Every field must converge
and meet the energy and both force limits independently.

### Check sensitivity to the starting field

A small error against FP64 on every field can coexist with a larger
difference between two evaluations of the same field. To measure this,
use all six independent references for the same geometry. Run the 12
slots in a fresh output directory for each build. Each slot uses a
separate process and a single call to the public evaluator.

```bash
out=$(mktemp -d)
build=$(git rev-parse HEAD)
for slot in {0..11}; do
    ZE_AFFINITY_MASK="$slot" ONEAPI_DEVICE_SELECTOR=level_zero:0 \
        python "$bench/field_order.py" sample "$out" "$bundle" "$refs" "$slot" --build "$build" &
done
wait
python "$bench/field_order.py" report "$out"
```

Each field appears twice at each position. Every directed pair of
distinct fields occurs twice as a start and target and twice as
consecutive entries. The CPU report compares signed energy and force
errors at the same target. It separates 36 pairs with the same start
from 360 pairs with different starts. The latter include evaluations
where the target itself was first. A force spread of 5 meV/Å flags a
sensitivity worth checking. The pass count and exit status use the
individual FP64 checks. Give each private build its own identifier.
The report checks these labels and input fingerprints. It does not
inspect the loaded libraries.

## Additional checks

`perturbations.py` supports `gas` and `wide` (indices 0–11), `contacts` (0–95),
and `enzyme` (indices 1–36, requires `--bundle`). Generate each reference
once with `--make-reference`, using multiple tiles for large FP64 working sets.
Run the same command on one tile without that option to check the result.
The displacement and rotation seeds are fixed. The `contacts` suite uses
the packed 63-atom fixture with small displacements, rotations,
translations and permutations. These synthetic structures can place
nuclei as close as 0.10 Å. Use them to stress convergence and forces,
and keep them out of any dataset intended for training.

```bash
ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 python -m pytest -q \
    gpu4pyscf/dft/tests/test_{omol25,omol25_batch,omol25_sycl,vv10}.py \
    gpu4pyscf/qmmm/tests/test_itrf.py gpu4pyscf/df/tests/test_{df_jk,range_separation_in_kernel}.py \
    gpu4pyscf/grad/tests/test_{rks,uks}_grad.py
```

For release validation also run the external five-system parity suite in
both storage modes and the 12-tile independent cold-start enzyme test.
Inspect every result against the cutoffs, including runs with zero exit status.

## Agreement with published OMol25 labels

The numerical tests above compare against a PySCF density-fitting calculation.
For a dataset extension, also test against stored ORCA labels. The
[FAIR-Chem recipe](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/calc.py)
uses RIJCOSX, def2/J and DEFGRID3. It also uses unrestricted broken-symmetry
starts for selected singlets. A common functional and orbital basis alone
do not establish agreement across these implementations.

Prepare one JSON object per line from a held-out sample. Each record needs a
unique string `id`, an array of atomic `numbers`, an N-by-3 array of nuclear
`positions_A` in Å, integer `charge` and `multiplicity`, total `energy_eV` and
an N-by-3 array of `forces_eV_A` in eV/Å. Use the original geometry, atom
order and electronic state from the labeled frame. Use physical forces,
which equal the negative gradient. Do not subtract atomic reference energies.

Include the optional boolean `unrestricted_singlet` when the reference
specifies how a singlet was prepared. Setting it to `true` selects UKS
with equal spin populations and a 20° rotation of the beta HOMO and LUMO
on the first SCF step. Both prediction paths use this input and its value
is included in the geometry fingerprint. For ordinary singlets the default
is RKS. The [OMol25 paper, section 2.7](https://arxiv.org/pdf/2505.08762#page=7)
describes which metal and bond-breaking systems used UKS. Use the reference
metadata when available. Neither multiplicity nor convergence identifies
the electronic state uniquely. The evaluation API accepts the same keyword
and preserves a caller-supplied initial density without rotating it.

```bash
python "$bench/labels.py" prepare targets.jsonl geometries.jsonl
# Only geometries.jsonl goes to the two independent prediction processes.
export ZE_AFFINITY_MASK=0 ONEAPI_DEVICE_SELECTOR=level_zero:0
python "$bench/labels.py" predict geometries.jsonl trial.jsonl
python "$bench/labels.py" predict geometries.jsonl control.jsonl --fp64
python "$bench/labels.py" score targets.jsonl trial.jsonl --control control.jsonl --details audit.jsonl
```

Use a clean reference build for the FP64 control. By default each process
evaluates the entire file on one tile. For multiple processes supply the
same `--parts N` and a distinct zero-based `--part I` and output path to
each. Bind each process to a tile as in the examples above. Pass all trial
shards together, then all control shards after `--control`. Keep each audit
small enough for the results to fit in host memory.

For a separate check of sensitivity to the electronic state, run two
independent FP64 starts on **every** geometry in the panel. Choose this
protocol before scoring any predictions. Use the same grid convention for
both controls and the trial. For moving grids add `--grid-response` to
each prediction, comparison and scoring command.

```bash
python "$bench/labels.py" predict geometries.jsonl minao.jsonl --fp64 --fp64-start minao
python "$bench/labels.py" predict geometries.jsonl atom.jsonl --fp64 --fp64-start atom
python "$bench/labels.py" controls geometries.jsonl lower.jsonl --minao minao.jsonl --atom atom.jsonl
python "$bench/labels.py" score targets.jsonl trial.jsonl --control lower.jsonl
```

Both runs allow 165 SCF cycles. MINAO uses eight DIIS vectors and zero
level shift. The atomic guess uses 18 vectors and a shift of 0.2 Ha.
The two starts use the same beta rotation for unrestricted singlets.
The `controls` command reads only geometries and FP64 results. It keeps
the lower-energy converged result and its own gradient together, choosing
MINAO for an exact tie. It retains double failures as unconverged rows.
The `start_difference` field gives the signed atomic-start energy minus
the MINAO energy per atom and the largest absolute force difference.
It is null unless both starts converged.

The command writes the comparison and returns a nonzero status if
either start failed or the two solutions exceed either numerical limit.
Inspect these disagreements even when the lower-energy solution agrees
with the trial. Preserve both individual runs and the original
single-start score. The lowest energy found by two SCF runs gives no
guarantee of a global minimum or a match to the published electronic state.

When a control is present, inspect `fp64_labels.disjoint_limits`. It
counts structures where the open tolerance intervals around the FP64
and published references do not overlap for energy, at least one force
component, or either quantity. The calculation converts the numerical
tolerance into the same units as the external comparison. For example,
if both use the same constants, a gap of 0.30 meV/atom rules out satisfying
both strict 0.15 meV/atom bounds. The count uses all converged controls,
including those whose trial failed. A zero count does not establish
agreement. Check the actual errors, convergence and pass counts separately.

### Energy ordering across label sources

Before combining new and published labels, check whether replacing just
one member of a pair changes its energy ordering.

```bash
python "$bench/mixed_labels.py" targets.jsonl trial.jsonl
python "$bench/mixed_labels.py" targets.jsonl control.jsonl --fp64
```

Use the same `--units` and `--grid-response` settings as for the label
comparison. You can supply several disjoint prediction files after the
target file. The check requires a converged result for each target with
matching geometry and method. It groups by elemental composition, charge,
multiplicity and unrestricted singlet flag. It counts each pair once in
`both_recalculated` and twice in `one_recalculated`, once with each member
replaced. Both use the original published gap as the reference and report
meV per pair. Strict reversals and ties found on only one side are counted
separately. No energy offsets are fitted. This diagnostic complements
the absolute energy, force and convergence tests above. See the
[measured example](COMPATIBILITY.md#what-happens-when-only-one-structure-has-a-new-label).

### Timing a mixed shard on a full node

For a throughput run with independent geometries, give each Aurora node
a separate prepared input file and a new output directory. Start a single
parent process per node. Each child selects its PVC tile before importing
the device runtime. The following example uses one worker per tile.

```bash
python "$bench/pool.py" geometries.jsonl node-run --tiles 12 --workers 1
python "$bench/labels.py" score targets.jsonl node-run/predictions.jsonl --control control.jsonl
```

Measure the worker cap on the intended distribution. Additional processes
can help with many small molecules and increase startup time and memory
use. The available caps are 1, 2, 3, 4 and 6. The scheduler limits the
number of concurrent calculations per tile using the input dimensions.

* For fixed-grid restricted calculations through Ar the limits are 6,
  4 and 2 for molecules within the 21, 42 and 63 atom fixture dimensions,
  respectively. Each limit also checks the orbital, auxiliary and
  electron counts.
* For fixed-grid unrestricted calculations the limit is 3 for small
  molecules. With `--grid-response` the limit is 2 for small molecules
  of either spin treatment. Both rules require at most 21 atoms, 428
  spherical orbital functions, 846 auxiliary functions, atomic numbers
  through Ni and at most 36 occupied orbitals per spin.
* Other records run alone on their tile. These bounds cannot guarantee
  that an arbitrary molecule fits in memory.

The parent orders each window of inputs by estimated cost within each
packing group. After assigning the last record, the parent can load
another window while calculations are still running. An idle worker can
take a new record from the same packing group immediately. Before a tile
changes groups, all of its active workers release their arrays. Each
process keeps its runtime but computes a new SCF and gradient for every
record. No worker reads target values.
For a shard within a single window, the parent estimates how many
tiles to assign to each group. It starts only the processes those tiles
need. Each tile can begin as soon as its own workers are ready. The
parent waits for surplus processes to exit before it assigns a heavier
group to a tile. For longer streams the workers remain available for
later windows.

The default window is 4,096 records. The input reader also keeps a set
of IDs for the whole shard to reject duplicates.

Predictions are written in completion order with the input ID and geometry
digest. `summary.json` gives rates for converged frames, measured both
from the first evaluation through the last and including process setup
and teardown. Only comparisons against reference data establish accuracy.
Nonconvergence produces a complete output with a nonzero exit status.
Treat a directory without a summary as incomplete. Keep the failed run
for diagnosis and use a fresh directory for a retry.

### Detecting a stalled worker

By default the dispatcher stops after an hour without a reply from
any worker. A single worker can stall while other tiles keep producing
results. Add `--request-timeout SECONDS` to `pool.py` to detect that
case earlier. Use a finite positive value that allows time for the
slowest expected calculation, including first-use compilation.

The parent measures elapsed time separately for each pending worker
startup acknowledgement, evaluation, memory release and retirement
during scheduling. It accepts an available reply when it polls, even
if input preparation or checking a previous result delayed that poll.
This limits how long the dispatcher waits for a missing reply.
Input reads, result verification and shutdown can take additional time.

On expiry the dispatcher saves completed valid replies from that poll,
stops assigning work and exits with an error. It reports the oldest
missing reply and a JSON list of all requests still awaiting a reply.
Each entry includes the tile, worker, elapsed seconds and input ID or
stage. This lets you reconstruct concurrent work on a stalled tile from
the original inputs. The run has no completion summary. Combine
this option with `--checkpoint` from the first attempt to recover
without repeating already verified calculations.

### Splitting and recovering large runs

Use the [sharding and recovery guide](SHARDS.md) to prepare independent
node inputs and verify a complete result set. For recoverable runs,
add `--checkpoint` to the original `pool.py` command. Preserve the
original ordered inputs and use the same implementation for retries.
Run recovery only after the failed attempt has stopped. An incomplete
last line has no credit, and the retry input includes any missing or
unconverged frame. Joined predictions preserve their source attempt.
Report the total allocation time spent on all attempts separately.
A recovered file has no standalone throughput measurement.

### Reading the comparison

The reader checks the geometry digest and rejects duplicate, missing or
unexpected IDs. Nonconvergence causes a nonzero exit and remains in the
denominator. If a prediction process reports nonconvergence, run the
scorer on the complete result files to see the affected records. The
scorer reports trial versus labels, trial versus FP64 and FP64 versus
labels separately. It exits nonzero if any requested comparison fails.
The medians and maxima use pairs of converged results. Different initial
guesses can lead to distinct SCF states, even for two converged runs.

Each comparison includes additional diagnostics. The force MAE and 99th
percentile pool the absolute errors of all Cartesian components. For relative
energies, the scorer groups structures by elemental composition, charge and
multiplicity, then compares all distinct pairs within each group. Each pair
counts once. Isomers may occur within a group. The reported pair count
includes unconverged cases, while the mean and maximum use converged pairs.
Groups of size one give no information about relative energies. These
statistics leave the individual absolute energy and maximum force checks
unchanged.

For isolated molecules, `net_force_meV_A` is the Euclidean norm of the
vector sum of all predicted forces. The corresponding sum for the published
forces is `label_net_force_meV_A`. The median and maximum in each comparison
cover the same converged structures on both sides. This tests invariance of
the energy to a uniform translation. The scorer leaves the original forces
intact. A small force sum can coexist with large errors on individual atoms.
For an embedded system, the QM forces alone need not sum to zero.

External comparisons use the [ASE ORCA reader](https://gitlab.com/ase/ase/-/blob/master/ase/io/orca.py)
and [ASE 2014 unit convention](https://gitlab.com/ase/ase/-/blob/master/ase/units.py)
for converting Hartree and Bohr. `--units cert` reproduces the constants in
the numerical benchmarks. Internal comparisons always use the certification
constants. Record the units used before comparing the absolute energies.

### Verify orbital and core-potential definitions

The [OMol25 calculation inputs](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/calc.py)
specify an external [def2-TZVPD basis file](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-data/fairchem-data-omol/src/fairchem/data/omol/orca/basis/def2-tzvpd.bas).
Given a local copy, compare the installed PySCF definitions for the
elements in a shard before running it. The following example checks H,
C, N, O, Fe and I. Omit `--elements` to check all 86 entries.

```bash
python benchmarks/omol25/basis_check.py def2-tzvpd.bas --elements 1 6 7 8 26 53
```

The audit verifies the original file digest and compares the spherical
orbital spaces by taking singular values of the orthonormalized cross
overlap. A change in the span can leave the number of orbitals unchanged.
The screen requires matching dimensions and a smallest singular value
within 1e-8 of unity. ECPs must agree in core size, channels and powers,
with parameter differences below 1e-7 to accommodate printed precision.
Missing or inconsistent entries cause a nonzero exit. No basis data is
installed or replaced. Passing this check alone makes no assertion about
auxiliary fits, SCF states, integration grids or the energy and forces.

### Isolate the Coulomb and exchange fits

For a small panel, evaluate the effect of the auxiliary basis and
exchange approximation on the CPU. Run the calculation with PySCF
and geometry-only inputs. Keep the stored targets on the scoring host.

```bash
cd benchmarks/omol25
python labels.py prepare targets.jsonl inputs.jsonl
python fit_diagnostic.py run inputs.jsonl fit.jsonl
python fit_diagnostic.py report targets.jsonl fit.jsonl
```

The first SCF uses ωB97M-V, def2-TZVPD, the corresponding ECPs,
def2-universal-jkfit, and grid levels 3 and 1. The initial guess is MINAO.
Pass `--start atom` to `run` for a separate attempt with an atomic guess.
Run each attempt to a fresh output path. Check the state independently
before comparing results. Never choose a state by its fit to the labels.

The diagnostic holds the converged orbitals fixed and recomputes J
with a different fitting set, then J and K directly with four-center
integrals. It includes both full-range and long-range exchange.
These can be expensive even for small molecules. The report uses the
ASE 2014 conversion from Hartree to eV and returns a failing status
when any original JK-fit energy misses the limit or any SCF fails.
It cannot check forces or certify an alternative Hamiltonian. The
diagnostic output has a separate method name and no gradient, so it
cannot serve as an FP64 control or a label file.

For a self-consistent comparison, add `--relax` to the CPU diagnostic.
Use a fresh file for this mode. It is considerably more expensive.

```bash
python fit_diagnostic.py run inputs.jsonl relaxation.jsonl --relax
python fit_diagnostic.py report targets.jsonl relaxation.jsonl
```

This repeats the frozen-density test, then checks the energy of the
new solver at those same orbitals. It uses def2-universal-jfit for J
and four-center exchange for both K terms. It reoptimizes the orbitals
at fixed geometry and computes analytical gradients for both fits,
with and without grid response. On atoms with effective core potentials
the CPU response calculation uses the same element radii as the energy
quadrature. Only private copies of the response grids see that change.

The report shows energy and joint energy/force counts separately for
each fit and force convention. Unconverged calculations remain in the
total. The report fails if any requested comparison misses either
strict limit. A successful diagnostic would still require a separate
check against the actual reference implementation. The alternate fit
is isolated from production. These records use a dedicated method name
and keep gradients in the nested `relaxation` field. See the
[16-structure comparison](COMPATIBILITY.md#relaxing-the-density-changes-the-force-comparison)
for the effect of changing the starting density on one difficult case.

### Relative energies and derivative consistency

The additional audit in `gate0.py` tests relative energies, Cartesian
force statistics and the derivative of the reported energy. It works with
the same geometry files as `labels.py`. Keep the target file off the
workers. For a small molecular panel the following commands generate a
geometry file, evaluate its probes on a compute node, then score the
predictions where the targets are stored.

```bash
cd benchmarks/omol25
python labels.py prepare targets.jsonl inputs.jsonl
python gate0.py prepare inputs.jsonl probes.jsonl
python pool.py probes.jsonl run --tiles 12 --workers 1
python gate0.py score targets.jsonl run/predictions.jsonl --details checks.jsonl
```

For each geometry the default check uses one deterministic, normalized
direction, with overall translation removed for multi-atom systems. Each
direction adds four independent calculations at ±0.0008 and ±0.0004 Bohr.
The central difference extrapolated to zero spacing must match **both**
independent evaluations of the analytical derivative at the center to
within 0.00001 Ha/Bohr. The details file includes the repeat energy
difference and the largest derivative error per input. A sampled direction
cannot establish a bound on every Cartesian component. For that check
add `--cartesian` to both `gate0.py` commands (12N + 2 calculations per
geometry for N atoms). Group inputs into manageable shards before use.

The relative check requires at least one same-composition pair, all
calculations converged, mean absolute relative energy error below
0.15 meV/atom and maximum below 0.5 meV/atom. The force component MAE
must be below 5 meV/Å with the 99th percentile below 15 meV/Å. These
checks and the requested derivatives determine `gate0_pass`. The separate
`absolute_pass` field uses the stricter per-record checks in `labels.py`.
The command exits with a failure status if either field is false. Use
`--fp64` on the score command for probes evaluated with
`labels.py predict --fp64`. This scores the same diagnostics on the
control. The engine certification and comparisons to independent FP64
controls remain separate requirements.

### Checking unrestricted electronic states

Use an input containing only the geometries of open shells and explicitly
tagged unrestricted singlets. Run the two CPU starts independently.

```sh
python stability.py unrestricted.jsonl atom.jsonl --start atom --forces
python stability.py unrestricted.jsonl minao.jsonl --start minao --forces
```

Each record reports every attempt, convergence, spin expectation value
and energies in hartree. The optional gradients include the auxiliary
basis response and hold the grid fixed. The initial level shift is
0.18 hartree and the restart uses 0.08 hartree. The shift is removed
after cycle index 16. Both starts use a DIIS space of 24.

The UKS internal stability test proposes a rotation. Its Hessian can
omit nonlocal correlation, so the script directly evaluates the full
functional along the proposed path. It also probes an occupied to
virtual rotation at the frontier for each spin. A restart requires an
energy drop exceeding 1e-8 hartree in both directions at two successive
radii along the rotation. If both 0.25 and 0.125 pass, the restart
uses the full proposed rotation. If only 0.125 passes, the diagnostic
also checks 0.0625. When this confirms descent, the restart uses the
lowest energy sampled at either of the two smaller radii. The report
gives the signed rotation fraction in `restart_step`.
By default at most one restart is attempted. Use `--restarts 0` to
inspect only the first stationary point.

An `internal_stable` result applies to the Hessian tested. A negative
probe can disprove local stability, but passing these checks cannot
establish a ground state. The program exits with failure if any SCF
attempt fails to converge. Review the recorded directions separately.
Keep these diagnostics separate from prediction files and parity scores.
See the [doublet example](COMPATIBILITY.md#an-unstable-doublet).

### Checking a second UKS solution on PVC

Use a geometry-only input of unrestricted singlets. The diagnostic
uses the full FP64 fit. Each command starts a new solve.

```sh
python spin_restart.py singlets.jsonl positive.jsonl --start minao --angle 0.2
python spin_restart.py singlets.jsonl negative.jsonl --start minao --angle -0.2
python spin_restart.py singlets.jsonl atomic.jsonl --start atom --angle 0.2
```

After the initial SCF, the script rotates the highest occupied and
lowest virtual orbitals in opposite directions for the two spins.
The angle is in radians. It then minimizes the energy for up to 65
steps. A trial more than 1e−8 hartree below the original energy
seeds an unshifted SCF. The output retains each attempt, including
unconverged attempts. Converged solutions include the spin expectation
and fixed-grid gradients with auxiliary-basis response. This check can
reveal an alternative solution without using stored labels to select it.
It cannot establish a global minimum.

### Testing analytical grid response

The default gradient holds the numerical quadrature fixed, as in the
six-system certification. A finite difference that rebuilds grids at
each displacement also differentiates the moving quadrature. To test
that derivative on molecules, pass `grid_response=True` to
`evaluate_omol25` or use the following commands on the same probes.
Keep response and fixed-grid controls in separate files.

```bash
python pool.py probes.jsonl moving-run --tiles 12 --workers 1 --grid-response
python gate0.py score targets.jsonl moving-run/predictions.jsonl --grid-response --details moving.jsonl
```

For independent controls add `--grid-response` to both
`labels.py predict --fp64` and `gate0.py score --fp64`. For comparisons at
the original geometries use `labels.py score --grid-response` with a
matching control. The scoring commands check the method tags. On SYCL,
automatic settings below 2048 orbital functions use FP64 integral
storage and tighter convergence thresholds for response calculations.
Allow more memory and time than for the default benchmark. The response
check measures consistency with the calculated energy. It cannot establish
agreement with external energy labels.

Run the offline checks with
`python -m unittest discover -s benchmarks/omol25 -p 'test_*.py'` from
the repository root.
