# `water_aimd_dipole`

FHI-aims PBE+TS dynamics of 16 waters, then an FHI-aims DFPT dipole and
polarizability for each selected snapshot (`aims` section). The dynamics is
classical MD (`aimd` section, `training.yaml`) or TRPMD with i-PI driving one
FHI-aims client per bead (`pimd` section, `training_pimd.yaml`).

```bash
python workflows/water_aimd_dipole/run.py --dry-run
python workflows/water_aimd_dipole/run.py --config workflows/water_aimd_dipole/training_pimd.yaml --stub
python workflows/water_aimd_dipole/run.py
```

| job | runs | output |
|---|---|---|
| `aims md` | `aims/md.py:run_aims_md` | every MD step: positions, `REF_energy`, `REF_forces`, `md_step` |
| `aims pimd` | `aims/pimd.py:run_aims_pimd` | every saved step of every bead: positions, `md_step`, `bead`; i-PI thermo |
| `snapshots` | `flows/aimd_dipole.py:md_snapshots_to_clusters` | steps after `skip_fs` that are multiples of `stride`, all beads, molecules unwrapped whole into vacuum |
| `aims seed` | the shared FHI-aims DFPT stage | `mu`, `alpha` per snapshot |
| `dipole series` | `flows/aimd_dipole.py:dipole_time_series` | per step, bead-averaged: `md_step, time_fs, mu_x, mu_y, mu_z, abs(mu), alpha_iso, n_beads` |

A periodic cell has no defined total dipole, so the DFPT runs on the same
molecules isolated in vacuum at the MD geometry.
