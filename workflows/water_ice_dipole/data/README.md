# Seed data for the water ice dipole workflow

Neither file is checked in (`workflows/**/data/*.xyz` is ignored).

- `ice_clusters.xyz`: 120 unlabelled clusters carved from ten ice polymorphs built
  with GenIce2 (`config_type` `ice_Ih`, `ice_II`, ...; Roman numerals, because a bare
  `2` reads back from extxyz as an integer). FHI-aims labels them in the seed pass.
- `liquid_dfpt.xyz`: liquid snapshots from `workflows/water_aimd_dipole`, already
  labelled by FHI-aims PBE DFPT (`mu` in e*Angstrom, `alpha` in Angstrom^3). It goes
  in through `dataset.include`.
