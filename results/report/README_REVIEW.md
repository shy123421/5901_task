# Review this initial LaTeX draft

- Edit configs/report.json for the title and 3-4 actual member names, IDs and contributions.
- Write English observations in analysis_notes.json; rebuild to place them in the draft.
- main.tex, sections/*.tex and references.tex are editable and are NEVER overwritten on rebuild.
- generated/*.tex and figures/ are regenerated. Keep your manual prose outside generated/.
- A source-only draft is allowed before training; -- means no measurement, never a zero.
- Synthetic smoke fixtures remain visibly labeled and cannot stand in for course results.
- Rebuild: python -m denoise_lab report
- Optional PDF: python -m denoise_lab report --compile
- Use --compiler C:\path\tectonic.exe if your TeX compiler is not on PATH.
- No TeX compiler is required for source generation. Overleaf can open the whole folder.
- Templates start with seven main-content pages plus references. After editing or changing
  result sizes, compile and inspect the page count; the required count is not guaranteed by text generation.
- Initial review markers and an unresolved contribution statement must be replaced before submission.
