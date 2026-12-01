# `gst_mbd_nl`

Two GAPs for turboGAP's `vdw_type = mbd-nl` in Ge-Sb-Te: each atom's Vydrov-Van Voorhis
polarizability and C6 relative to the free atom (`mbd_nl_alpha_ratio`, `mbd_nl_c6_ratio`),
fitted with gap_fit as local properties on the soap_turbo descriptor of the frozen v8_3
energy GAP. The labels are FHI-aims PBE+MBD-NL single points (`xml_file`).

```bash
python data/make_seed.py                  # data/seed.xyz from the VV dataset
python data/make_new_structures.py        # data/new_structures.xyz (bash data/fetch_dense_amorphous.sh first)
bash data/copy_energy_gap.sh              # data/gap_files/: the energy GAP XML and sparse files
python run.py --dry-run
python run.py --stub
python run.py --project autoplex          # on the runner
```

## Stages

| job | worker | does |
|---|---|---|
| load seed, load energy GAP, load new structures | `alto_worker` | read `data/` on the runner |
| aims new | `roihu_cpu_aims` | PBE+MBD-NL single point per new structure (light, KSPACING 0.25, Gamma from 100 atoms); ratios = in-solid / tight free-atom VV values |
| prepare dataset | default | seed and new structures each split 85/15 |
| fit N | `triton_gapfit` | gap_fit, one local-property GP per ratio, on the energy GAP's own soap_turbo strings (zeta 4, delta 0.04, 1500 sparse/species, sigma 0.002) |
| score N | `roihu_cpu_turbogap` | turboGAP predicts the ratios on train and test: RMSE per species and per origin (seed / new / iteration) |
| sample N, select N, aims N, merge N | turbogap, default, aims, default | GAP NPT MD at 10 kbar from the seed's a-GST cells, FPS 12, label, add to training |
| export | `roihu_cpu_turbogap` | `gap_files/turbogap.gap`: the energy model with both ratio GPs in its soap_turbo blocks |

## What has to be true

- **gap_fit computes turboGAP's descriptor.** `setup/build_quip.sh` builds TiganyZ/QUIP
  `turbogap-soap-turbo`, whose soap_turbo is TiganyZ/soap_turbo at turboGAP's pin; the
  v8_3 descriptor uses `basis=poly3operator`, which libAtoms' soap_turbo lacks.
- **The ratio GPs use the energy model's descriptor.** Their descriptor strings are copied
  from the energy XML; `turbogap/potential.py:attach_local_properties` refuses any other.
- **The labels match the seed's.** Same species defaults (light), k-grid rule and free-atom
  reference (`aims.free_reference: gst_tight`) as the 856-frame seed.

## Parameters worth changing

| where | what |
|---|---|
| `training.yaml: fit.zeta, delta, n_sparse, sigma` | the ratio GPs |
| `training.yaml: dataset.test_fraction` | held-out share of seed and new structures |
| `training.yaml: sampling.md` | the MD that proposes new frames |
| `data/make_new_structures.py: SCALES, RATTLES_PER_SCALE` | which crystals, how strained |
