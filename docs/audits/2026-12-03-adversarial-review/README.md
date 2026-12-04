# Adversarial review of main 27aeaa1 (2026-12-03)

Raw per-unit findings behind [issue #284](https://github.com/mousebrains/turbulence/issues/284),
run by the process in [`docs/adversarial_review_playbook.md`](../../adversarial_review_playbook.md).
The issue body (`issue-284-body.md`) is the verified summary; these files are the evidence.

| file | unit |
|---|---|
| `U0.md` | chi core (lead reviewer) |
| `U1.md` | `.p` I/O and conversions |
| `U2.md` | epsilon core |
| `U3.md` | FP07 in-situ calibration |
| `U4.md` | FP07 pair / slow / tau response |
| `U5.md` | mixing, Thorpe, combine, binning |
| `U6.md` | perturb pipeline, hotel, clocks |
| `U7.md` | documentation accuracy |
| `R1.md` | round 2: skip-cache and determinism, run end to end |
| `R2.md` | round 2: framing repair, config patching, `diff_gain`, record-locked removal, v1 translation |
| `R3.md` | round 2: top trim, bottom detection, QC gates, time binning, sections |
| `R4.md` | round 2: ERDDAP offline, `fp07-cal` stability, real calibration records |
| `R5.md` | round 2: remaining documentation and bibliography |
| `V1.md`, `V2.md` | independent verification of the round-1 findings |
| `reviewer-contract.md` | the instructions every reviewer worked under |

Read a unit file together with its verifier entry: `V1.md` and `V2.md` rescope nine round-1
findings, and the rescoped sizes are the ones in the issue. Round-2 findings had no verifier pass.

The files cite reproduction scripts under `work/<UNIT>/` in the run's scratch directory. Those
scripts (664 files, about 11 MB) and their data copies were NOT committed and the directory was
disposable, so the pasted outputs in these files are the record of each reproduction.
