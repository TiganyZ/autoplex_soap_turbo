# `gst_vdw`

A PBE energy/force GAP for Ge-Sb-Te and, beside it, a GAP for each atom's
Hirshfeld volume ratio V_eff/V_free, so turboGAP can add Tkatchenko-Scheffler
(`vdw_type = ts`) or MBD (`mbd`) dispersion on top of PBE. PBE underbinds
amorphous GST (0.0287 against the experimental 0.031 atoms/A^3); the sampler
runs PBE+TS at 0 bar, so each round labels configurations at the density the
dispersion-corrected model actually adopts.

```bash
python workflows/gst_vdw/data/make_seed.py /path/to/GST_dataset.zip
python workflows/gst_vdw/data/extract_core_pot.py /path/to/soap_turbo_pot_v8_3.xml
python workflows/gst_vdw/run.py --dry-run
python workflows/gst_vdw/run.py --stub
python workflows/gst_vdw/run.py --project <project>
```

## Stages

| job | worker | does |
|---|---|---|
| load seed | `alto_worker` (the runner) | reads `data/seed.xyz` (6562 frames); passed by value it would exceed MongoDB's 16 MB |
| pick hirshfeld seed | `alto_worker` | `hirshfeld.seed_frames` per config type by FPS: 114 frames, 14.7k atoms (~5 min) |
| vasp seed | `roihu_cpu_vasp` | PBE statics of those frames, `IVDW = 20` with `VDW_RADIUS = 1.1`: RELVOL per atom, no TS pair in the labels |
| prepare dataset | default | volumes onto their seed frames; **stops** unless the new PBE energies and forces match the seed's (`max_relabel_*`) |
| fit N | `triton_gapfit` | energy GAP (v8_3 recipe, `poly3operator`) and the Hirshfeld GAP on the same soap_turbo descriptor, one sumo node |
| sample N | `roihu_cpu_turbogap` | turboGAP scores the test set (energy RMSE must match quip's) then runs a PBE+TS NPT quench, 1000 -> 300 K |
| select N | default | FPS, 12 frames |
| vasp N | `roihu_cpu_vasp` | PBE + RELVOL statics of those |
| export | `roihu_cpu_turbogap` | the last fit as `gap_files/turbogap.gap`, scored through turboGAP |

## What has to be true, and how it is checked

- **gap_fit and turboGAP compute the same descriptor.** `poly3operator` exists only in
  turboGAP's soap_turbo (TiganyZ/soap_turbo `412b301`), so gap_fit is a QUIP build linked
  against that commit (`triton_gapfit_soapturbo_config`) and the sampler runs turboGAP master
  `3053b2c`, which pins the same one. Every sampling job compares turboGAP's held-out energy
  RMSE with quip's (`turbogap/score.py`). On a 34-frame test fit they agree to 2e-4 meV/atom
  in energy and 1e-5 eV/A in force.
- **The Hirshfeld GP is evaluated on its own species' sparse set.** turboGAP's converter gives
  every block the first species' sparse file, and aborts on the label `hirshfeld_v`;
  `turbogap/potential.py:attach_local_property` pairs them by central index and refuses a
  descriptor that differs from the energy model's. On the test fit turboGAP reproduces the
  training volumes to 0.0013 (sigma 0.001) for all three species.
- **The energies stay PBE.** TS with a 1.1 A pair radius has no pairs (VASP refuses 1.0 or less); the settings digest
  treats it as no TS.
- **The repulsive core survives conversion.** `core_pot` blocks have no sparse set and
  autoplex's converter dropped them; `drop_empty_sparse_blocks` keeps them.

## VASP settings

`vasp.user_incar_settings` must reproduce the labels the seed was fitted to; the seed run's
own frames prove it or stop the run. Calibrated in
`roihu:/scratch/project_2003566/zarrout1/gst_vasp-pbe_settings-calib_ivdw20`
(its README; built by `~/claude/gst-hirshfeld-vdw/make_vasp_calibration_run.py`):

| on a 180-atom `relax` frame of the seed | dE (meV/atom) | force RMSE (eV/A) |
|---|---|---|
| PBE, plain PAW, 400 eV, KSPACING 0.25, Gaussian 0.1 | +0.08 | 0.0002 |
| the same at Gamma only | -8.2 | 0.049 |
| Ge_d instead of Ge (Ge2 cell) | -43.6 | |

The same run holds VASP's TS free-atom data (`VDW_C6AU`, `VDW_R0AU`, `VDW_ALPHA`), copied into
`sampling.md` in eV A^6, A and A^3 -- turboGAP's units, not the bohr ones its keyword list
states. With them and VASP's RELVOL a direct TS sum reproduces VASP's Edisp to 0.007 meV/atom,
and `VDW_RADIUS = 1.1` leaves energy, forces and stress identical to PBE (0 pairs, RELVOL
unchanged to 1e-8).

## Parameters worth changing

| where | what |
|---|---|
| `training.yaml: hirshfeld.seed_frames` | how many seed frames get volumes, per config type |
| `training.yaml: hirshfeld.zeta, n_sparse, sigma` | the Hirshfeld GP |
| `training.yaml: sampling.md.vdw_type` | `ts`, `mbd` or `ts+mbd` in the sampler |
| `training.yaml: sampling.md.t_beg, t_end, md_nsteps, p_beg` | the quench |
| `gap_hypers.yaml` | the energy model (v8_3's; `n_sparse: 0` so `config_type_n_sparse` applies) |
