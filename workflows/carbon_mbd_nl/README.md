# `carbon_mbd_nl`

Two GAPs for turboGAP's `vdw_type = mbd-nl` in carbon: each atom's Vydrov-Van Voorhis
polarizability and C6 relative to the free atom (`mbd_nl_alpha_ratio`, `mbd_nl_c6_ratio`),
fitted with gap_fit as local properties on the soap_turbo descriptor of the frozen carbon GAP
of turboGAP's test data (`turbogap_tests/C/gap_files/carbon.xml`, which also carries the
Hirshfeld model used for TS and MBD). The labels are FHI-aims PBE+MBD-NL single points with
tight species (`xml_file`).

```bash
bash data/copy_energy_gap.sh              # data/gap_files/: carbon.xml, sparse files, compress.dat
python data/make_random_cells.py          # data/amorphous/start_*.xyz
bash data/quench_amorphous.sh             # GAP melt-quench on alt: liquid_*.xyz, quenched_*.xyz
python data/make_new_structures.py        # data/new_structures.xyz
python data/split_first_labels.py         # after a first run: data/seed.xyz, data/relabel.xyz
python run.py --dry-run
python run.py --stub
python run.py --project autoplex          # on the runner
```

## Stages

| job | worker | does |
|---|---|---|
| load energy GAP, load new structures | `alto_worker` | read `data/` on the runner |
| aims new | `roihu_cpu_aims` | PBE+MBD-NL single point per cell (tight, KSPACING 0.25, one k-point across vacuum); ratios = in-solid / tight free-atom VV values |
| prepare dataset | default | the labelled cells split 80/20 |
| fit N | `triton_gapfit` | gap_fit, one local-property GP per ratio, on the energy GAP's soap_turbo string (with its `compress.dat`) |
| score N | `roihu_cpu_turbogap` | turboGAP predicts the ratios on train and test: RMSE per origin |
| sample 0, select 0, aims 0, merge 0 | turbogap, default, aims, default | GAP NVT MD 3000 -> 1000 K from an a-C or liquid cell, FPS 12, label, add to training |
| export | `roihu_cpu_turbogap` | `gap_files/turbogap.gap`: the energy model with both ratio GPs in its soap_turbo block |

The seed (`data/seed.xyz`) is what a first submission labelled; `data/relabel.xyz` is what it did
not (1 h walltime, two k-points across a graphene layer's vacuum). From nothing: `dataset.initial: null`,
`new_structures: data/new_structures.xyz`.

## What has to be true

- **The ratio GPs use the energy model's descriptor**, `compress_file=compress.dat` included.
  `compress.dat` travels with the XML and sits in gap_fit's working directory.
- **Tight, not light.** Light C in-solid VV values are 1.5 % (alpha) and 2.3 % (C6) above tight;
  the free atoms agree (`cp_aims-pbe-mbdnl_free-atom-vv_light-tight` on Roihu).

## Parameters worth changing

| where | what |
|---|---|
| `training.yaml: fit.zeta, delta, n_sparse, sigma` | the ratio GPs |
| `training.yaml: sampling.md` | the MD that proposes new frames |
| `data/make_new_structures.py: *_SCALES, GRAPHITE_SPACINGS, C60_FCC_A` | which crystals and scans |
| `data/make_random_cells.py: DENSITIES`, `data/quench_amorphous.sh: T_MELT, QUENCH_STEPS` | the a-C cells |
