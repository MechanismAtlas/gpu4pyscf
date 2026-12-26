# Preparing independent geometry shards for Aurora

Run the splitter once for a set of geometry-only JSONL records. The records have the format produced by the prepare command in labels.py. Keep experimental training inputs separate from any reserved test split.

    python shards.py split geometries.jsonl prepared --ranks 64 --window 4096 --workers 6 --distinct
    python shards.py verify prepared --inputs geometries.jsonl

Use a writable local temporary filesystem for the ID index. The optional --scratch argument selects its parent. Size it for one SQLite ID entry per record plus one 32-byte geometry digest and its index overhead per record when using --distinct. The permanent output needs the size of the normalized geometry records plus a small manifest. No labels, orbitals or SCF results enter the planner.

## Balancing the work

The splitter places at most one scheduling window in each shard. It distributes the input over as many waves as required and keeps the record counts within each wave within one of each other. It orders batches by the shell-size cost estimate used by pool.py and gives the largest remaining records to the least loaded ranks. This keeps each node independent, lets the pool specialize the number of worker processes on a tile, and leaves the memory limits and numerical path unchanged.

The two example options above choose 64 node ranks and a maximum of six concurrent workers on a tile. Use the same worker limit, window and grid response options in both programs. A rank can have several successive waves. The number of active ranks is reduced when there are fewer inputs than ranks.

## Running and validating

Start work only after manifest.jsonl exists and the verification succeeds. Its entries include the wave, rank, record count, file stem, SHA-256 digest, estimated cost and counts by concurrency limit. For example, give wave zero, rank zero on one node its own output directory.

    python pool.py prepared/w000000-r000000.jsonl results/w000000-r000000 --tiles 12 --window 4096 --workers 6

Use each subsequent entry's name for both paths. If preparation stops, repeat the split command with --resume and identical options. It checks the source digest and reuses only byte-identical completed files. Resume covers preparation. A failed calculation still needs a successful replacement or a separately verified recovery before joining the prediction set.

    python shards.py verify prepared --inputs geometries.jsonl --results results

Verification replays the assignment from the original source, checks every shard against the manifest and validates each expected NAME/predictions.jsonl in any result order. Each input ID must occur exactly once. Each result must match the geometry fingerprint, method, atom count and gradient dimensions, contain finite values and be converged. With --distinct, identical ordered coordinates, elements, charge and spin metadata under different IDs are also rejected. The check does not detect rigid motions or permutations of the atoms.

The result check establishes identity and completeness. Numerical parity with independent FP64 references and compatibility with published labels require their own comparisons. Keep the original source, plan, manifest and reported digests with the run records. Use elapsed allocation time including all launches and retries when reporting multi-node production throughput.

## Results after worker exits

A direct result directory must contain both predictions.jsonl and the completed summary.json. Verification checks every worker interval against the tile and worker limits, rejects overlapping uses of the same worker, and checks the counts, elapsed time and rates. The pool only writes its summary after all workers exit successfully. Keep results from other campaigns outside this tree.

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
