# MetalROCS verification map

Complete [Launch and Doctor](../SKILL.md) in the same Bash process before driving a journey. Each recipe starts with `query.sdf`, `library.sdf`, and a prepared `library.mrocs` containing three conformers. The library starts with `cyclohexane`, then `matched-diol`, then `propane`. `matched-diol` is the displaced copy of the query.

| Feature | User entry points |
| --- | --- |
| [Prepare a library](prepare-library.md) | `metalrocs prepare`, `ShapeSet.from_sdf`, `ShapeSet.from_rdkit`, archive save and load |
| [Rank library hits](rank-hits.md) | `metalrocs screen`, Python `screen` on resident and archived libraries |
| [Overlay and score poses](overlay-poses.md) | Python `overlay`, `overlay_batch`, `score`, `score_batch`, and `apply_transform` |
| [Query a resident library over HTTP](resident-http.md) | `metalrocs serve`, `GET /health`, `POST /screen` |
| [Export and inspect aligned hits](aligned-hits.md) | CLI or Python SDF export, HTTP aligned SDF, PyMOL, ChimeraX, notebook |

For each affected entry point, retain the command and its result in `$MR_EVIDENCE` and run the matching readback check. When a prerequisite is missing, record the attempted journey and the concrete blocker. Use the screening guide and cookbook to add coverage as public entry points change. [Screening guide](../../../../docs/screening.md) · [Cookbook](../../../../docs/cookbook.md)
