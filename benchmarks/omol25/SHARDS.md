# Preparing independent geometry shards for Aurora

Run the splitter once for a set of geometry-only JSONL records. The records have the format produced by the prepare command in labels.py. Keep experimental training inputs separate from any reserved test split.

    python shards.py split geometries.jsonl prepared --ranks 64 --window 4096 --workers 6 --distinct
    python shards.py verify prepared --inputs geometries.jsonl

Use a writable local temporary filesystem for the ID index. The optional --scratch argument selects its parent. Size it for one SQLite ID entry per record plus one 32-byte geometry digest and its index overhead per record when using --distinct. The permanent output needs the size of the normalized geometry records plus a small manifest. No labels, orbitals or SCF results enter the planner.

## Balancing the work

The splitter places at most one scheduling window in each shard. It distributes the input over as many waves as required and keeps the record counts within each wave within one of each other. It uses the shell-size estimate from pool.py plus a fixed cost of 300 million work units per record and gives the largest remaining records to the least loaded ranks. This cost is part of the version 1 manifest. This keeps each node independent, lets the pool specialize the number of worker processes on a tile, and leaves the memory limits and numerical path unchanged.

The two example options above choose 64 node ranks and a maximum of six concurrent workers on a tile. Use the same worker limit, window and grid response options in both programs. A rank can have several successive waves. The number of active ranks is reduced when there are fewer inputs than ranks.

When an entire shard fits in one window, pool.py knows the size of every memory class at startup. It adds 600 million work units per record to the shell-size estimate to account for setup, quadrature and force evaluation when choosing how many tiles to assign to each class. This estimate only affects the initial worker counts on a node. A tile can reduce its worker count as it moves to larger molecules. The per-geometry concurrency limits, rank assignment and manifest format stay the same.

## Running and validating

Start work only after manifest.jsonl exists and the verification succeeds. Its entries include the wave, rank, record count, file stem, SHA-256 digest, estimated cost and counts by concurrency limit. For example, give wave zero, rank zero on one node its own output directory.

    python pool.py prepared/w000000-r000000.jsonl results/w000000-r000000 --tiles 12 --window 4096 --workers 6

Use each subsequent entry's name for both paths. If preparation stops, repeat the split command with --resume and identical options. It checks the source digest and reuses only byte-identical completed files. Resume covers preparation. A failed calculation still needs a successful replacement or a separately verified recovery before joining the prediction set.

    python shards.py verify prepared --inputs geometries.jsonl --results results

Verification replays the assignment from the original source, checks every shard against the manifest and validates each expected NAME/predictions.jsonl in any result order. Each input ID must occur exactly once. Each result must match the geometry fingerprint, method, atom count and gradient dimensions, contain finite values and be converged. With --distinct, identical ordered coordinates, elements, charge and spin metadata under different IDs are also rejected. The check does not detect rigid motions or permutations of the atoms.

The result check establishes identity and completeness. Numerical parity with independent FP64 references and compatibility with published labels require their own comparisons. Keep the original source, plan, manifest and reported digests with the run records. Use elapsed allocation time including all launches and retries when reporting multi-node production throughput.

## Results after worker exits

A direct result directory must contain both predictions.jsonl and the completed summary.json. Verification checks every worker interval against the tile and worker limits, rejects overlapping uses of the same worker, and checks the counts, elapsed time and rates. The pool only writes its summary after all workers exit successfully. Keep results from other campaigns outside this tree.

For streams where a worker could hang while other tiles continue, use
the optional [per-request timeout](README.md#detecting-a-stalled-worker)
on `pool.py`. A timeout leaves the attempt incomplete. Preserve it for
recovery and stop all of its processes before starting another attempt.
Use the same code for the entire recovery chain. The checkpoint includes
a digest of the worker pool implementation, including changes to timeout
handling.

For restartable runs, add --checkpoint to pool.py on **every attempt**, keep the same installation and runtime, and retain every stopped attempt. Use the recovery instructions in README.md. For example, to recover a shard that still has work pending, move the stopped attempt to attempts/w000000-r000000/1 and run the following commands. The parent directories must already exist.

    name=w000000-r000000
    python recovery.py pending prepared/$name.jsonl retry.jsonl attempts/$name/1
    python pool.py retry.jsonl attempts/$name/2 --checkpoint --tiles 12 --window 4096 --workers 6
    mkdir results/$name
    python recovery.py join prepared/$name.jsonl results/$name/predictions.jsonl attempts/$name/1 attempts/$name/2
    python shards.py verify prepared --inputs geometries.jsonl --results results --recoveries attempts

Include only recovered shard names in the attempts directory. Number each shard's attempts consecutively from 1. If the pending count is zero, skip the second calculation and supply only the first directory to join. Verification rebuilds each join in temporary space and compares the result byte for byte. Size temporary space for one joined shard in addition to the ID index. All other shard directories still require a clean summary. No timing or throughput is assigned to a join.

When --recoveries is set, its directory must exist and every entry must be a planned shard directory containing numbered attempts. Keep retry input files and unrelated logs outside that directory. A shard without an entry there is checked as a direct result. In the results directory, every name matching `w*-r*` must be a canonical planned shard directory.

The verifier checks worker time intervals and per-geometry limits separately within each attempt, including calculations later retried. The same worker on a later attempt can start on a different clock. An attempt may lower its worker cap. Stopped attempts may have no prediction file or an incomplete final line. Keep any original pool summaries with their attempts.

Use --engine with the expected 64-character implementation SHA-256 from the trusted checkpoint to require one implementation across every shard, including retries. Without this option, plain pool results are accepted, and the verifier checks agreement between any available checkpoints. These digests detect mismatches and accidental damage. They do not authenticate an untrusted producer. Preserve the original files until verification and comparison against independent reference data are complete.

## Single-node scheduler check

On Aurora, four runs used the same 446 distinct restricted singlet geometries, one frozen solver build (Release342), 12 tiles and a 4,096-record scheduling window. The control used the earlier pool with at most four workers per tile. The trial specialized the tile pools with a limit of six. This was a test of the scheduler before checkpointing was added. Each run processed all 446 inputs. Across all 1,784 predictions the maximum errors against the same-method FP64 controls were 0.004052 meV/atom in energy and 3.375568 meV/Å in force components.

| Run in launch order | Evaluation (s) | Including worker startup and exit (s) |
| --- | ---: | ---: |
| Control | 106.183 | 110.127 |
| Trial | 106.344 | 108.319 |
| Trial | 106.488 | 108.420 |
| Control | 106.236 | 110.139 |

The 1.63% gain in overall rate came from worker startup and exit. The evaluation interval increased by 0.21 s on average. Of the 446 records, 34 allowed one worker, 156 allowed two and 256 allowed four under the control. The trial allowed six for 94 of those 256. Measure the entire allocation for other mixes and rank counts.

A separate restart check used a truncated prediction stream with 422 complete records and a torn line. The recovery tool selected exactly 24 records for the retry. The join reproduced all 446 IDs in input order with one prediction per ID. The joined file carries no fresh throughput measurement.

## Repeated mixed-shard test

Two Aurora allocations ran the same 2,366 distinct restricted singlets with Cliff621 and a 4,096-record window. Both runs on each node used all 12 tiles, a maximum of six workers per tile, and checkpointing. Each pair used the same solver, basis, inputs and memory limits. Only the estimate used to allocate workers changed. The second allocation reversed launch order.

Of these inputs, 418 allowed one worker, 674 allowed two, 560 allowed four and 714 allowed six. The earlier schedule assigned only two tiles to the classes allowing four or more workers. The revised schedule assigned three. The table uses elapsed time from input ingestion through process exit. End idle time is the mean interval between a tile's last result and the last result on the node.

| Run suffix | Worker allocation | Wall (s) | Frames per node-hour | End idle per tile (s) |
|---|---|---:|---:|---:|
| 6190 | Earlier | 582.966 | 14,610.8 | 60.76 |
| 6280 | Revised | 528.228 | 16,124.9 | 4.09 |
| 6410 | Revised | 526.350 | 16,182.4 | 4.22 |
| 6411 | Earlier | 569.682 | 14,951.5 | 51.73 |

The throughput gains were 10.36% and 8.23%. Dividing the total number of frames by the combined time for each schedule gives a 9.30% gain. These measurements describe this mix on a single node. The tests did not measure scaling across ranks.

All 9,464 evaluations converged. The largest absolute differences from the same-method FP64 controls were 0.009473 meV/atom in energy and 4.210259 meV/Å in force components. All 192 evaluated pairs preserved their FP64 energy ordering in every run. Scheduling can change the order of floating-point reductions and the number of SCF iterations. See the [published-label comparison](COMPATIBILITY.md) before using the results for training.

The input SHA-256 was `d2b0f69fbdb8a01b064285dec3aacce4e4f6a0b230f4202de131350baf82ccf3`. The allocations were 9265436 and 9267916.
