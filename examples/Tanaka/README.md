# Tanaka: glider MicroRider recipes, 2015–2022

Recipes for the six MicroRider deployments in `/Volumes/SeaChest/Tanaka/`.
Two of them are the Slocum and SeaExplorer of Tanaka, Hasegawa, Okunishi,
Yasuda & Welch (2022), "In situ calibration of underwater glider flight model
using acoustic Doppler current profilers," *JTECH* **39**, 1331–1352,
[doi:10.1175/JTECH-D-21-0074.1](https://doi.org/10.1175/JTECH-D-21-0074.1).

These are copies of `gliders/<deployment>/analysis/` on SeaChest, without the
products. Each script resolves its inputs relative to its own location
(`../post-recovery/...`), so run it from the SeaChest copy. Each deployment's
`README.md` gives the order and the results.

| deployment | platform | microstructure | speed | notes |
|---|---|---|---|---|
| `20170724_unit095` | Slocum G2, Oyashio, to 1000 m | MR SN 247 + AEM1-G EM | dynamic flight model with the paper's lift and C_D1 | ε; χ from T1 in its three working files only (`perturb_chi_T1.yaml`): T2 never worked and T1 broke from DAT_026. The model's along-glider speed matches the paper's DVL on descents to a median ratio of 0.997 |
| `20170620_sea025` | SeaExplorer, Kuroshio, to 700 m | MR-SE SN 240, RSI JAC-CT, EM `U_EMC` | steady-state model with the paper's SeaExplorer coefficients | needs the `rsijac_t`/`rsijac_c` converters (in main since b1270b5, #213) |
| `20151113_unit211` | Slocum, 29.4 N 127.7 E | MR1000-LP SN 058 | flight model, default lift | **sh1 dead**, excluded; FP07 fitted per file in all 12 files |
| `20151119_unit211` | Slocum, 32.3 N 133.2 E | MR1000-LP SN 058 | flight model, default lift | **sh1 dead**, excluded; FP07 fitted per file in all 11 files |
| `20150308_unit211` | Slocum, Oyashio, 42.5 N 145.1 E, to 1000 m | MR1000-LP SN 058 (sh1 M881, alive) | flight model, default lift, **pumping masked on the oil volume moving** (the pump stalls at +242 of +260 cc) | both probes; FP07 fitted per file in 34 of 37 files, the rest inside a 15-h hole in the glider CTD record; CTD gated at -2.5 C (water to 0.18 C) |
| `20220224_unit211` | Slocum, 25.7 N 127.0 E, to 1000 m | MR1000-LP SN 156 | flight model, default lift | **raw `.P` files mis-framed**: `reframe_p.py` writes the copies perturb reads; sh1/sh2 disagree 2.5x (unresolved); T2 the slower bead |

The first four were reprocessed on main 98b4206 on 2026-10-17; each README's
"What changed" section gives the differences from the 2026-10-13 products.
`20150308_unit211` and `20220224_unit211` arrived on 2026-10-18 and were
processed on 2026-10-19 on the same code. `20151113_unit211` was rerun then:
the glider had written exact-zero positions at one surfacing, which put a
profile 1,798 km off, and its `dinkum-flight.yaml` now floors positions at
1 degree.

All seven were reprocessed on main 8748b90 on 2026-11-05 (ε bit-identical
everywhere). `20170620_sea025`, `20170724_unit095` (both trees) and
`20220224_unit211` were rebuilt on main 92938ae on 2026-11-08 for #278 (the
per-profile files now store the fast FP07 channels as float64): ε identical
in every window, and N², dT/dz and K_ρ wherever χ is computed; per-window χ
5–95% within 0.9947–1.0035; combined `chiMean` medians ×1.000. The same four
trees were rebuilt on main 98108a0 on 2026-12-04 for #284 and its follow-ups
(#286–#296), with the same configs; they carry that set, and their READMEs
give what changed. Every product changes, by design: per-window ε ×1.077 to
×1.165 (median), mostly the high-pass correction of the shear spectra, which
grows as the speed and ε fall; combined `chiMean` medians ×0.951
(`20170620_sea025`) and ×0.953 (`20220224_unit211`), and ×0.403 on
`20170724_unit095`'s six-profile T1 set, where Method 2 χ near the noise floor
no longer reads high; K_T, Γ and K_ρ lose 68.0–88.7% of their windows, which
now need a gradient of 3 standard errors, and on `20170620_sea025` all of
them (its JAC_T gives no standard error; see its README).
**The three 2015 unit211 deployments stay on their 98b4206 set as the product
of record** and were not rebuilt on 92938ae or 98108a0. Since #245, χ's noise model
uses the in-situ fitted FP07 coefficients. On SN 058 that puts the model
floor below the floor actually observed over 60–100 Hz (×1.19–1.41 of the
new model, ×1.00–1.15 of the old). The 8748b90 sets are held beside them on
SeaChest as
`Processed_new_20261105_held/`; see each README and #273.

The steps are the same as for the CASPER and Taiwan gliders: decode the glider
(`dinkum-hotel`, or `make_nav.py` for the SeaExplorer), solve the MicroRider
clock against glider pressure (`mr_clock.py`), compute a flight-model speed on
the MR clock (`make_flight_speed.py`, a `uv run` script that pins its
dependencies, including gliderflight 1.2.1), then run `perturb`.

One change here goes beyond the CASPER copies. `mr_clock.py` now **refuses a
file that holds a single leg**. On a near-monotonic pressure ramp the fitted
offset absorbs any time shift, so the lag is unconstrained even when the cost
minimum looks sharp. On unit211 (2015-11-13) two such files returned −9.0
and −6.25 s against +1.75 to +4.25 s from the full yos.

A review of the paper's own analysis, and what a re-analysis could improve, is
in `/Volumes/SeaChest/Tanaka/paper_TanakaEtAl_2022_JTECH/review_2026-10/REVIEW.md`.
