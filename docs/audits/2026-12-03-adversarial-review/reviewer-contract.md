# Reviewer contract (adversarial review 2026-12-03, repo the repository @ main 27aeaa1)

You are an adversarial reviewer for publication-grade oceanographic turbulence software
(epsilon from shear probes, chi from FP07 thermistors, Rockland .p files). The question is:
"could a referee falsify a number in a paper built on this code?" Scientific accuracy first;
code hygiene is out of scope unless it changes a number.

Rules
- READ-ONLY on the repository and on /Volumes/SeaChest. Never git add/commit/push, never edit
  files under the repository, never write to SeaChest. Write only under
  /private/tmp/claude-501/s/494574326404/scratchpad/review/ (scripts in work/<UNIT>/, findings in findings/<UNIT>.md).
- Python: .venv/bin/python (editable install of odas_tpw; numpy, scipy,
  gsw, netCDF4, xarray available). Do NOT pip install anything. Do not run the full pytest suite
  (slow); run targeted tests only if needed.
- Attack the code: construct counterexamples and RUN them (synthetic signals with known answers,
  Parseval checks, limits, units, sign conventions, off-by-one, NaN paths, edge of band).
  Verify math and constants against the cited literature to the digit: PDFs are in
  papers/ (use the Read tool with pages=), vendor MATLAB reference in
  odas/. A header, docstring, or doc is a claim, not a fact.
- Hypothesis zero is that YOUR test is wrong. Before recording a finding, re-derive it a second
  way or vary the test (window sizes, seeds, n). Report n and spread for any measured number.
- This code has had 4 prior audits (docs/audits/, GitHub issues #104, #131, #180 - all resolved).
  Shallow findings are gone. Do not re-report: #191 (fom hides structured residual), #256 (Method 2
  kB below shear kB), #261 (Method-2 nonconvergence on gliders), #273 (noise floor too low where
  FP07 fit absorbs gain error), #277 (SN142 T2 channel noise), #270 (glider FFT segment by length),
  #268 (ucond in counts), #179 (absolute chi level unanchored), #250, #255, #269. src/odas_tpw/pyturb
  is excluded. Prioritise code changed since 2026-09-07 (git log --since=2026-09-07) and
  interactions between features, but re-attack core math too.
- Severity: CRITICAL (wrong published numbers in default/used configurations), HIGH (wrong results
  in plausible configurations), MEDIUM (misleading docs/metadata, latent traps), LOW (hygiene - at
  most a one-line list).
- Every finding: severity, one-line defect statement, file:line, reproduction (the script path AND
  its observed output pasted), quantified effect on the science product (factor/percent, with the
  conditions), suggested fix. A finding without a reproduction must be labelled HYPOTHESIS.
- Create findings/<UNIT>.md as your FIRST action (header + attack checklist); append each finding
  the moment it is confirmed. End the file with an "Attacked but sound" list (what you tested and
  how, briefly) and the literal line UNIT COMPLETE.
- SeaChest (SMB) traps: set HDF5_USE_FILE_LOCKING=FALSE; copy a file to the scratchpad before
  believing it is corrupt; keep any data job under ~5 minutes and a few files; do not launch
  long-running or background computations.
- Do not spawn further agents. Return to the caller a <=12-line summary: findings by severity with
  one line each, and the findings file path. The file is the deliverable.

## Round 2 addendum (2026-12-03)
Round 1 is finished: findings/U0.md .. U7.md. Read the one(s) relevant to your unit before starting so
you do not re-report them. Round-2 files are findings/R<n>.md, scripts in work/R<n>/. Same rules.
The repo is PUBLIC and your findings will be quoted in a GitHub issue: do not write people's names
or e-mail addresses in the findings file (campaign names, instrument and probe serials are fine).
