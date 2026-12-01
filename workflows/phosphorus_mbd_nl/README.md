# `phosphorus_mbd_nl`

Two GAPs for turboGAP's `vdw_type = mbd-nl` in phosphorus: each atom's Vydrov-Van Voorhis
polarizability and C6 relative to the free atom (`mbd_nl_alpha_ratio`, `mbd_nl_c6_ratio`),
fitted with gap_fit as local properties on the soap_turbo descriptor of the frozen phosphorus
GAP of turboGAP's test data (`turbogap_tests/vdw_P/gap_files/phosphorus.xml`, which also carries
the Hirshfeld model used for TS and MBD). The labels are FHI-aims PBE+MBD-NL single points with
light species (`xml_file`).

```bash
bash data/copy_energy_gap.sh              # data/gap_files/: phosphorus.xml and sparse files
bash data/fetch_p4_dimer.sh               # data/p4_dimer.xyz: turboGAP's P4 pair rotation scan
python data/make_random_cells.py          # data/amorphous/start_*.xyz
bash data/quench_amorphous.sh             # GAP melt-quench on alt: liquid_*.xyz, quenched_*.xyz
python data/make_new_structures.py        # data/new_structures.xyz
python run.py --dry-run
python run.py --stub
python run.py --project autoplex          # on the runner
```

## Stages

| job | worker | does |
|---|---|---|
| load energy GAP, load new structures | `alto_worker` | read `data/` on the runner |
| aims new | `roihu_cpu_aims` | PBE+MBD-NL single point per cell (light, KSPACING 0.25); ratios = in-solid / tight free-atom VV values |
| prepare dataset | default | the labelled cells split 80/20 |
| fit N | `triton_gapfit` | gap_fit, one local-property GP per ratio, on the energy GAP's soap_turbo string |
| score N | `roihu_cpu_turbogap` | turboGAP predicts the ratios on train and test: RMSE per origin |
| sample 0, select 0, aims 0, merge 0 | turbogap, default, aims, default | GAP NVT MD 1200 -> 500 K from an a-P or liquid cell, FPS 12, label, add to training |
| export | `roihu_cpu_turbogap` | `gap_files/turbogap.gap`: the energy model with both ratio GPs in its soap_turbo block |

There is no seed (`dataset.initial: null`): no labelled phosphorus exists, so the first fit is
on the new structures alone.

## What has to be true

- **The ratio GPs use the energy model's descriptor** (`compress_mode=trivial`).
- **Light is enough.** Light black-P in-solid VV values are within 0.4 % of tight; the free
  atoms agree (`cp_aims-pbe-mbdnl_free-atom-vv_light-tight` on Roihu).

## Parameters worth changing

| where | what |
|---|---|
| `training.yaml: fit.zeta, delta, n_sparse, sigma` | the ratio GPs |
| `training.yaml: sampling.md` | the MD that proposes new frames |
| `data/make_new_structures.py: BLACK_P_LAYER_SCALES, P4_*` | which crystals and scans |
| `data/make_random_cells.py: DENSITIES`, `data/quench_amorphous.sh: T_MELT, QUENCH_STEPS` | the a-P cells |
