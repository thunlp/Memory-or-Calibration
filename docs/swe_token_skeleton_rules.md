# SWE trajectories: skeleton vs content tokens (appendix token decomposition)

Summary of the internal analysis and the `audit_token_type_calib.py`
implementation; matches the skeleton/content tables in the paper appendix.

- **Skeleton**: XML tag names, angle brackets, attribute names, equals signs and
  quotes, `CDATA` delimiters, `<|im_end|>`, and whitespace that only separates
  markup.
- **Content**: argument values, command text, natural-language bodies. SWE tool
  trajectories use `<function>` / `<param>`, not `<tool_call>`.
- **Labelling**: character-level `skeleton_mask()`, then per-token majority vote
  (`TAG_RE` matches single-level tags only; text inside CDATA still counts as
  content).
- **Typical share**: about **39%** skeleton tokens on full-history SWE target
  windows.
- **Statistics**: per-sample means first, then 10,000 paired bootstrap draws
  (seed 42).

If a number differs slightly from the paper figure, the
`results/tables/supplements/template_calib/summary.json` file is authoritative.
