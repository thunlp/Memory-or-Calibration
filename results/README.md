# Results inventory

`tables/` contains compact JSONs used to render the paper/blog tables.
`per_sample/` contains the raw records from which those numbers are computed.
`reports/README.md` records protocol details and caveats per experiment. Run logs and pre-flight check
outputs are not shipped; the scripts under `calibrate/` regenerate them.

The authoritative crosswalk is `tables/table_manifest.json`.

Completeness rules:

- every NLL table cell names its per-sample source in the table JSON;
- every per-sample NLL record contains enough fields to reconstruct
  `Delta_total`, `Delta_calib`, and `Delta_content`;
- model weights, optimizer states and raw datasets are not included.
