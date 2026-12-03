# MetalROCS verification map

Complete [Launch and Doctor](../SKILL.md) in the same Bash process before driving a journey. Each recipe starts with `query.sdf`, `library.sdf`, and a prepared `library.mrocs` containing three conformers. The library starts with `cyclohexane`, then `matched-diol`, then `propane`. `matched-diol` is the displaced copy of the query.

| Feature | User entry points |
| --- | --- |
| [Prepare a library](prepare-library.md) | `metalrocs prepare` (`--shard-size`, `--group-by`, `--force-field`, `--gaussian`, `--shape-only`, `--workers`, `--skip-invalid`), SDF/CXSMILES/gzip inputs, `ShapeSet.from_sdf`, `iter_sdf`, `from_rdkit`, `iter_rdkit`, `from_arrays`, `concat`, `.mrocs` and `.npz` archives |
| [Rank library hits](rank-hits.md) | `metalrocs screen` (prepared `.mrocs`/`.npz`/`.sq` queries and auto-matched SDF/CXSMILES queries, `--by`, `--fusion`, `--rrf-k`, `--w-shape`/`--w-color`, `--starts`, `--clash-weight`, `--max-preiters`/`--max-postiters`, `--opt-param`, `--per-conformer`, `--no-mmap`), Python `screen`, `all_vs_all`, `knn` |
| [Overlay and score poses](overlay-poses.md) | Python `score`, `score_batch`, `overlay`, `overlay_batch`, `overlay_shards`, `opt_param`, `max_preiters`/`max_postiters`, `starts`, `initial_poses`, `Scores`/`MoleculeScores`, and `apply_transform` |
| [Customize queries, force fields, and electrostatics](custom-queries-and-scoring.md) | `ShapeQuery` (`from_consensus`, feature edits, `with_exclusions`, `with_receptor`, `clash_weight`, `clash_overlap`, `.sq` archives), `ColorForceField` (`mills_dean`, JSON `save`/`load`), `gaussian="exact"`, `shape_options`, `electrostatic_score`, and `electrostatic_score_rdkit` |
| [Query a library over HTTP](resident-http.md) | `metalrocs serve` (single-archive resident and multi-shard serving, repeatable `--source`, `--no-mmap`), `GET /health`, `POST /screen` (`sdf`, base64 `sq`, `exclusions`, Track B parameters, `aligned_sdf`, swap retry/503) |
| [Export and inspect aligned hits](aligned-hits.md) | CLI/HTTP/Python aligned SDF export (`write_aligned_sdf`, embedded `0x80000010` spans & fallback, CXSMILES/gzip/FIFO `--source`, grouped `record_index`/`source_id`, `clash_overlap`), PyMOL, ChimeraX, notebook |

For each affected entry point, retain the command and its result in `$MR_EVIDENCE` and run the matching readback check. When a prerequisite is missing, record the attempted journey and the concrete blocker. Use the screening guide and cookbook to add coverage as public entry points change. [Screening guide](../../../../docs/screening.md) · [Cookbook](../../../../docs/cookbook.md)
