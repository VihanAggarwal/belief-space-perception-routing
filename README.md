<p align="center">
  <a href="https://urtc.mit.edu/"><img src="assets/urtc-2026.png" alt="MIT IEEE URTC 2026" height="130"></a>
</p>

<h1 align="center">Belief-Space Perception Routing under Coupled Sensor Faults and Compute Contention</h1>

<p align="center">Sparsh Roy, Vihan Aggarwal and Davin Yin</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.00322">arXiv:2608.00322</a>,
  <a href="RESULTS.md">Full results</a>,
  <a href="RUNNING.md">Run guide</a><br>
  Accepted at <a href="https://urtc.mit.edu/">IEEE MIT URTC 2026</a>
</p>

A robot's detector can fail to keep up for two reasons: the camera image degrades, or other processes take the compute it
needs. Schedulers usually treat the two separately. This repository contains a router that keeps a running belief about
each one, models how they interact, and picks one of four YOLO11 configurations for every frame under a fixed deadline.

The central question is whether modeling the interaction helps beyond using the same two signals independently.

## Results

The tests use TartanDrive (off-road), RADIATE (adverse weather) and WoodScape (fisheye) recordings with five seeds. The
table shows how much the coupled router lowers the deadline-miss rate against the independent version.

| Track | Reduction in deadline misses (95% CI), points |
|---|---|
| RADIATE fog 6-0 | 9.40 [7.07, 11.73] |
| RADIATE night | 5.87 [2.87, 8.86] |
| TartanDrive, 309-frame segment | 3.00 [2.49, 3.51] |
| RADIATE snow | 2.80 [−0.58, 6.18] |
| WoodScape Soiling | 1.56 [1.01, 2.11] |
| RADIATE rain 4-0 | 1.13 [0.18, 2.09] |

- **Controls.** When faults and contention are not coupled, the difference is exactly 0.0 points on every track.
- **Simple rule.** A hard-threshold rule that combines the same two signals performs about as well as the coupled router
  ([RESULTS.md](RESULTS.md), section 7).
- **Persistence.** Belief tracking reduced switching between configurations significantly on only 2 of 11 tracks.
- **Cost.** Routing takes about 19 µs per frame.

[RESULTS.md](RESULTS.md) reports all 11 tracks, a learned baseline and the sensitivity sweeps.

## The coupling is imposed

The interaction between faults and contention in these experiments is part of the simulation design. We looked for it
without manipulation in eight RADIATE sequences with three measures of compute load, and none of 24 tests was significant
after Benjamini-Hochberg correction. The gains apply where such coupling exists, and the code can test for it on a given
robot.

Other limits:

- The benefit concentrates at tight deadlines.
- Accuracy means agreement with the largest model on the same frame. A check against real annotations shows that this
  ranks the configurations differently from ground truth.
- Latencies depend on the machine that measured them.

## Run

Requires Python 3.11. The models are pretrained YOLO11, and nothing is trained from scratch.

**Google Colab.** Open [`run_on_colab.ipynb`](run_on_colab.ipynb), choose a GPU runtime and run all cells.

**Local, Apple Silicon or CPU:**

```bash
git clone https://github.com/VihanAggarwal/belief-space-perception-routing.git
cd belief-space-perception-routing
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
python src/download_data.py                  # about 32 GB, resumable
python src/extract_frames.py
python src/run_pipeline.py --skip-extract
```

On Windows or Linux with an NVIDIA GPU, install PyTorch from `https://download.pytorch.org/whl/cu124`.
[RUNNING.md](RUNNING.md) covers contention tuning and troubleshooting, and [MAC_RUN_GUIDE.md](MAC_RUN_GUIDE.md) covers the
Mac setup in detail.

## Repository

```
config.yaml           all parameters
src/                  pipeline code
outputs/              result tables and figures for each track
paper/                manuscript source
RESULTS.md            results for every track, generated from outputs/
REPORT.md             development log with a verdict for each phase
run_on_colab.ipynb    GPU profiling and experiments
```

## Data

| Dataset | Used for |
|---|---|
| TartanDrive 2.0 | Off-road driving with natural blur, lighting change and occlusion |
| RADIATE | Fog, rain, snow and night |
| WoodScape Soiling | Fisheye camera with lens contamination |

The recordings are not redistributed here. Each dataset has its own license and access terms.

## Related work

*Thermal-Headroom Routing* ([arXiv:2610.35231](https://arxiv.org/abs/2610.35231),
[code](https://github.com/ImSpxrsh/thermal-headroom-routing)) builds on this codebase and adds chip temperature to the
routing decision.

## Citation

```bibtex
@misc{roy2026belief,
  title = {Belief-Space Perception Routing under Coupled Sensor Faults and Compute Contention},
  author = {Roy, Sparsh and Aggarwal, Vihan and Yin, Davin},
  year = {2026},
  eprint = {2608.00322},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  doi = {10.48550/arXiv.2608.00322},
  url = {https://arxiv.org/abs/2608.00322}
}
```

## License

Code is released under the [MIT License](LICENSE).
