# Comparison and FAQ

| Tool | Workflow |
| --- | --- |
| metal-rocs | Python API for sharded overlay, fixed-pose scoring (`score` / `score_batch`), and screening on Apple Silicon, plus the `metalrocs` CLI for archive preparation and screening and an HTTP server for screening existing archives. It uses RDKit-compatible default shape and color scoring. |
| [RDKit `rdShapeAlign`](https://www.rdkit.org/docs/source/rdkit.Chem.rdShapeAlign.html) | CPU alignment and fixed-pose scoring for molecular pairs. It provides the reference for metal-rocs score agreement. |
| [OpenEye FastROCS](https://docs.eyesopen.com/toolkits/python/fastrocstk/) | Commercial GPU toolkit with a shape database API on supported NVIDIA hardware. Check the toolkit's scoring and color force-field settings when comparing results. |
| [ROSHAMBO](https://github.com/molecularinformatics/roshambo) and [ROSHAMBO2](https://github.com/molecularinformatics/roshambo2) | GPU molecular shape-overlay tools for CUDA. ROSHAMBO2 uses the Grant–Pickup Gaussian shape model. |
| [Shape-It](https://github.com/rdkit/shape-it) | Open-source molecular shape alignment and screening. The linked implementation supports Open Babel or RDKit. |

## Which scores should match RDKit?

Compare the same 3D conformers at the same `opt_param` with the same default color settings (`color_gradient=False`). Shape and color scores should agree within normal floating-point and optimizer differences. Near a tie, a small numerical difference can select a different pose. See the [pairwise accuracy report](../benchmarks/results/2026-11-29-m4pro.md), [DUD-E enrichment report](../benchmarks/results/2026-11-29-track-d-dude-enrichment.md), and [external exact-Gaussian and ESP comparison](../benchmarks/results/2026-12-13-external-exact-comparison.md).

## Does metal-rocs run OpenEye workflows unchanged?

metal-rocs has its own Python API, `.mrocs`/`.sq` archive formats, CLI, and HTTP server. Its default color features follow RDKit's five feature families. The cookbook covers custom color force fields, consensus queries, receptor exclusions, and electrostatic rescoring; the screening guide covers CLI and server workflows. [Cookbook](cookbook.md) · [Screening guide](screening.md) · [Roadmap](roadmap.md)

## What if I have SMILES or 2D structures?

Generate 3D conformers before preparing a `ShapeSet`. The [getting started example](getting-started.md#overlay-two-molecules) uses RDKit for this step.

## What hardware and languages does it use?

The API runs from Python. Preparation and result handling use C++ where appropriate, and search runs through Metal on an Apple Silicon GPU. The [benchmark guide](../benchmarks/README.md) describes how to measure throughput on your Mac.
