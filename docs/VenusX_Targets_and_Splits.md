# VenusX Targets and Splits

- Supported targets for the BioBlobs VenusX integration:
  `Act`, `BindI`, `Evo`, `Motif`, `Dom`
- Out of scope for this path:
  `BindB`, `Epi`
- Supported split strategies:
  `MF50`, `MF70`, `MF90`
- Residue dataset repo pattern:
  `AI4Protein/VenusX_Res_<target>_<split_strategy>`
- AlphaFold2 PDB repo pattern:
  `AI4Protein/VenusX_<target>_AlphaFold2_PDB`
- Example v1 dataset pair:
  `AI4Protein/VenusX_Res_Act_MF50`
  `AI4Protein/VenusX_Act_AlphaFold2_PDB`
- In the residue tables, `seq_fragment`, `start`, and `end` may be pipe-delimited
  when one `(uid, interpro_id)` sample spans multiple disjoint fragments.
- The upstream `interpro_label` values are not guaranteed to be dense or zero-based.
  BioBlobs remaps them to dense class indices and preserves the original value as
  `source_interpro_label` in the prepared sample manifest.
