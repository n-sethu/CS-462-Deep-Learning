# PaperOrchestra handoff

The nine source documents in `notes/` maintain the research brief and evidence. From the Final_Project directory run `python3 paper/build_materials.py` after editing notes. Run `python3 paper/build_materials.py --check` to check for stale outputs. The build requires only the Python standard library and reads the Markdown notes directly, so the generated files contain their evidence even without access to the experiment artifact paths.

`raw_materials/` contains the two input documents and a `figures/` directory with figure metadata and assets. `references/` contains source PDFs, evidence notes, and BibTeX keyed by arXiv ID. The verified bibliography is for audit and citation reconciliation. PaperOrchestra's literature agent builds its own citation map and bibliography during generation.

## Future generation command

From Final_Project, set `PAPER_ORCHESTRA_DIR` to the location of a configured checkout. Give each run a new name under `paper/output/` because the upstream writer recreates its LaTeX and PDF outputs on rerun.

```sh
python3 "$PAPER_ORCHESTRA_DIR/paper_writing_cli.py" \
  --raw_materials_dir "$PWD/paper/raw_materials" \
  --latex_template_dir "$PWD/paper/templates/icml" \
  --output_dir "$PWD/paper/output/run-001" \
  --use_plotting false
```

The checkout and external model credentials are separate from this handoff. Compatibility was checked against Google Research PaperOrchestra commit `290527df7be696e772d2adff1ee257cfe2224bc5`. Its CLI stages the raw-material directory, and the writer expects `template.tex`, `guidelines.md`, and figure metadata at `figures/info.json` with filename and caption entries.

The local ICML adaptation uses the official 2026 author style kit from `media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip`. The downloaded archive SHA-256 is `8b29290f5828e176debb57ea9cc00252502973d55ea561a2f18a7f0a326bfc6c`. Formatting guidance follows `icml.cc/Conferences/2026/AuthorInstructions`. The year identifies the style version.
