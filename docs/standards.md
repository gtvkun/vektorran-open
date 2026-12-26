# Standards used

This page lists every standard and 3GPP contribution that VektorRAN's calibration, its IMT-2020
evaluation and its models rely on: the exact version, the sections and tables used, what the
document is for in VektorRAN in one plain sentence, and where to download it from the official
site. The numbers that the code checks against are in small CSV files with their source in
[`validation/reference/`](https://github.com/gtvkun/vektorran-open/tree/main/validation/reference).
The item-by-item check of the values is on the [Standards check](standards_check.md) page.

To download the documents into a local, git-ignored `standards_cache/` folder:

```bash
python scripts/fetch_standards.py --list      # what is in the manifest
python scripts/fetch_standards.py --dry-run   # what would be fetched (no network)
python scripts/fetch_standards.py             # fetch everything that has a direct official URL
python scripts/fetch_standards.py --only tr38901-v17.0.0
```

The script uses HTTPS and the official 3GPP archive only, does not unpack or open the files, and
checks the SHA-256 (a known value where one is in the manifest, otherwise the value seen on the
first download, kept in `standards_cache/manifest.lock.json`). For the ITU-R reports and for the
3GPP documents whose exact version the code does not fix, it prints the official page instead.

3GPP archive file names encode the version: `38901-h00.zip` is V17.0.0 (major version 10 = `a`,
11 = `b`, …, 16 = `g`, 17 = `h`, 19 = `j`).

## Copyright

The 3GPP specifications and contributions are © the 3GPP Organizational Partners (ARIB, ATIS,
CCSA, ETSI, TSDSI, TTA, TTC), and the ITU-R Recommendations and Reports are © ITU. They are
available free of charge from the official sites linked below. **They are not redistributed in
this repository**, and `standards_cache/` is excluded from git. The CSV files in
`validation/reference/` and `tests/calibration/` contain only numeric values (and summary
statistics of published results) that are cited, with document, version and table, so that the
code can be checked against them; no text of the documents is reproduced. This note describes
what the project does; it is not legal advice.

## 1. Calibration and evaluation

| document | version | sections / tables used | what it is for in VektorRAN | official download |
|---|---|---|---|---|
| 3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz* | **V17.0.0** (models and calibration); V16.0.0 (calibration investigation) | §7.4 pathloss, LOS probability, O2I (Tab. 7.4.1-1, 7.4.2-1, 7.4.3-2); §7.5 fast fading and large-scale parameters (Tab. 7.5-6); §7.6 spatial consistency; §7.8 calibration (Tab. 7.8-1, 7.8-2) | The 3GPP radio-channel model: how the signal weakens with distance and walls and how its echoes look in city, rural and indoor settings; §7.8 also defines the calibration campaigns that every simulator should reproduce. | [38.901 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/) (`38901-h00.zip`, `38901-g00.zip`) |
| 3GPP TR 38.900, *Study on channel model for frequency spectrum above 6 GHz* | **V14.0.0** (2016-06) | Tab. 7.5-6 (UMa/UMi O2I and InH-Office columns) | The predecessor of TR 38.901 that the companies used in the 2016 calibration; VektorRAN offers its tables (`table_version: "2016"`) only to reproduce that calibration. | [38.900 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.900/) (`38900-e00.zip`) |
| 3GPP TR 25.996, *Spatial channel model for MIMO simulations* | V19.0.0 | Annex A (circular angle spread) | Defines how the spread of arrival and departure angles is measured, as TR 38.901 Tab. 7.8-2 requires for the full calibration. | [25.996 folder](https://www.3gpp.org/ftp/Specs/archive/25_series/25.996/) (`25996-j00.zip`) |
| 3GPP TR 36.873, *Study on 3D channel model for LTE* | V12.7.0 | Tab. 6-1 (UE height and floors) | Places indoor users on the floors of buildings, as the TR 38.901 and M.2412 layouts ask. | [36.873 folder](https://www.3gpp.org/ftp/Specs/archive/36_series/36.873/) (`36873-c70.zip`) |
| 3GPP **R1-165974** (RAN1#85, Samsung), *E-mail discussion summary of the large scale calibration* | as submitted (May 2016) | attachment `Phase1Calibration_v42_CMCC.xlsx` | The results of 21 companies for the TR 38.901 §7.8.1 large-scale calibration; VektorRAN's coupling-gain and geometry CDFs are compared with them. Summary statistics: `tests/calibration/r1_165974_large_scale.csv`. | [R1-165974.zip](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165974.zip) |
| 3GPP **R1-165975** (RAN1#85, Samsung), *E-mail discussion summary of the full scale calibration* | as submitted (May 2016) | attachments `Phase2Config1Calibration_v35_CMCC.xlsx`, `Phase2Config2Calibration_v28_CMCC.xlsx` | The results of 19 companies for the TR 38.901 §7.8.2 full calibration (delay and angle spreads, SIR, singular values). Summary statistics: `tests/calibration/r1_165975_full.csv`. | [R1-165975.zip](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_85/Docs/R1-165975.zip); also in the [RAN1 e-mail discussion archive](https://www.3gpp.org/ftp/email_discussions/RAN1/Archives/RAN1_ChM_Calibration/) |
| 3GPP R1-1700990 (RAN1 NR AH#1, Samsung), *E-mail discussion summary [87-35] on additional feature calibration* | as submitted (Jan. 2017) | `Phase3*.xlsx` attachments | Calibration of the optional channel features (blockage, large bandwidth/array, oxygen absorption, spatial consistency); cited by the calibration spec, not yet part of the pass/fail campaigns. | [R1-1700990.zip](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_AH/NR_AH_1701/Docs/R1-1700990.zip) |
| Report **ITU-R M.2412-0**, *Guidelines for evaluation of radio interface technologies for IMT-2020* | M.2412-0 (10/2017) | §7.1.1–7.1.2 (spectral-efficiency metrics); Tab. 5a–5c (configuration A of InH-, Dense Urban-, Rural-eMBB); §8.4 | How the ITU wants 5G candidates to be evaluated: the test environments (layout, frequency, power, users) and how spectral efficiency is measured. Values: `validation/reference/itu_m2412_table5_config_a.csv`. | [ITU page](https://www.itu.int/pub/R-REP-M.2412-2017) (manual download) |
| Report **ITU-R M.2410-0**, *Minimum requirements related to technical performance for IMT-2020 radio interface(s)* | M.2410-0 (11/2017) | §4.4–4.5, Tab. 1 (5th-percentile user SE) and Tab. 2 (average SE) | The minimum performance a 5G system must reach; VektorRAN's IMT-2020 results are compared with it. Values: `validation/reference/itu_m2410_dl_requirements.csv`. | [ITU page](https://www.itu.int/pub/R-REP-M.2410-2017) (manual download) |
| 3GPP **TR 37.910**, *Study on self evaluation towards IMT-2020 submission* | V16.1.0 (ETSI TR 137 910 V16.1.0, 2020-11) | Tab. B.3.1.1-2 (overhead model OH1); Tab. 5.4.1.1.1-1/-2, 5.4.1.2.1-1, 5.4.1.3.1-1 (NR FDD results) | 3GPP's own IMT-2020 evaluation of 5G NR: VektorRAN takes its control-signal overhead model and uses its results as reference ranges. Values: `validation/reference/tr37910_*.csv`. | [37.910 folder](https://www.3gpp.org/ftp/Specs/archive/37_series/37.910/) (`37910-g10.zip`) |
| 3GPP **TR 38.821**, *Solutions for NR to support non-terrestrial networks (NTN)* | V16.2.0 | §6.1.1, Tab. 6.1.1.1-1/-2/-3, 6.1.1.1-9 (satellite parameters, cases), Tab. 6.1.1.2-1 (DL calibration results) | The satellite (NTN) system parameters and the calibration results that the NTN module is tested against. Values: `validation/reference/tr38821_dl_calibration.csv`. | [38.821 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.821/) (`38821-g20.zip`) |
| 3GPP TR 38.811, *Study on New Radio (NR) to support non-terrestrial networks* | V15.4.0 | §4.2 (geometry), §6.4.1 (satellite antenna), §6.6 (large-scale NTN channel, Tab. 6.6.1-1, 6.6.2-1..3) | The channel model for links between satellites and users on the ground. | [38.811 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.811/) (`38811-f40.zip`) |

## 2. Specifications behind the models

These define the NR physical layer, protocols and traffic models that the simulator implements.
The sections used are cited in the code and in [`docs/specs/`](specs/calibration.md); the
values checked are on the [Standards check](standards_check.md) page.

| document | version | main sections / tables used | what it is for in VektorRAN | official download |
|---|---|---|---|---|
| 3GPP TS 38.211, *NR; Physical channels and modulation* | V17.4.0 | Tab. 4.2-1 (numerologies); §5.1.3–5.1.5 (QAM mapping) | The NR frame structure (subcarrier spacing, slots) and the modulation alphabets. | [38.211 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.211/) (`38211-h40.zip`) |
| 3GPP TS 38.212, *NR; Multiplexing and channel coding* | Rel-17 (V17.x) | §7.2.1 (transport-block CRC), §7.2.2 (LDPC base graph), §5.2.2 (code-block segmentation) | How a transport block is split and coded, which sets the payload sizes of the link model. | [38.212 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.212/) |
| 3GPP TS 38.213, *NR; Physical layer procedures for control* | Rel-17 (V17.x) | §4.1 (SS/PBCH beams), §6 (beam failure), §7.1.1 (uplink power control), §9.2.3 (HARQ-ACK timing), §11.1 | Uplink power control, beam management and feedback timing. | [38.213 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.213/) |
| 3GPP TS 38.214, *NR; Physical layer procedures for data* | V17.5.0 | Tab. 5.1.2.2.1-1 (RBG); §5.1.3.1 (MCS tables); §5.2.2 (CQI tables, Type I codebook Tab. 5.2.2.2.1-1..-3, CSI reference resource §5.2.2.5) | How the base station picks modulation and coding, and how the UE reports channel quality and precoders. | [38.214 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/) (`38214-h50.zip`) |
| 3GPP TR 38.802, *Study on New Radio access technology; physical layer aspects* | Rel-14 (V14.x) | Annex A (evaluation assumptions) | Evaluation assumptions of the uplink scenarios. | [38.802 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.802/) |
| 3GPP TS 38.101-1 / 38.101-2, *UE radio transmission and reception* | V17.7.0 | Tab. 5.3.2-1 (number of RBs per bandwidth) | How many resource blocks fit in each channel bandwidth (FR1, FR2). | [38.101-1](https://www.3gpp.org/ftp/Specs/archive/38_series/38.101-1/), [38.101-2](https://www.3gpp.org/ftp/Specs/archive/38_series/38.101-2/) |
| 3GPP TS 38.331 (RRC), TS 38.133 (RRM requirements) | V17.3.0, V17.7.0 | TS 38.331 §5.5.3.2, §9.2.3; TS 38.133 §6.1.1.2.2, §8.1, §9.2.5 | Measurement filtering, handover and radio-link-failure timers and delays. | [38.331](https://www.3gpp.org/ftp/Specs/archive/38_series/38.331/), [38.133](https://www.3gpp.org/ftp/Specs/archive/38_series/38.133/) |
| 3GPP TS 38.321 / 38.322 / 38.323 (MAC, RLC, PDCP) | Rel-17 | header formats (TS 38.321 §6.1.2, TS 38.322 §6.2.2, TS 38.323 §6.2.2) | Protocol header sizes counted in the traffic and QoS model. | [38.321](https://www.3gpp.org/ftp/Specs/archive/38_series/38.321/), [38.322](https://www.3gpp.org/ftp/Specs/archive/38_series/38.322/), [38.323](https://www.3gpp.org/ftp/Specs/archive/38_series/38.323/) |
| 3GPP TS 36.101 | V17.8.0 | Annex B.2.3, B.2.3A (MIMO correlation matrices) | Reference for the correlated-antenna fading option. | [36.101 folder](https://www.3gpp.org/ftp/Specs/archive/36_series/36.101/) |
| 3GPP TS 23.501, *System architecture for the 5G System* | V17.7.0 and V19.5.0 | Tab. 5.7.4-1 (5QI) | The QoS classes (priority, delay budget, error rate) of the traffic model. | [23.501 folder](https://www.3gpp.org/ftp/Specs/archive/23_series/23.501/) |
| 3GPP TR 36.814 | V9.0.0 | Tab. A.2.1.1.2-3; §A.2.1.3 (traffic models) | Inter-site shadowing correlation and the VoIP and traffic conventions. | [36.814 folder](https://www.3gpp.org/ftp/Specs/archive/36_series/36.814/) (`36814-900.zip`) |
| 3GPP TR 36.839 | V11.1.0 | §5.2.2, Tab. 5.2.1.3.1, Tab. 5.2.4.1 | Handover delays and the ping-pong definition in the mobility model. | [36.839 folder](https://www.3gpp.org/ftp/Specs/archive/36_series/36.839/) |
| 3GPP TR 36.872 / TR 36.889 | V12.1.0 / V13.0.0 | Annex A.1 (FTP model 3) | The bursty file-download traffic model. | [36.872](https://www.3gpp.org/ftp/Specs/archive/36_series/36.872/), [36.889](https://www.3gpp.org/ftp/Specs/archive/36_series/36.889/) |
| 3GPP TR 38.838, *Study on XR evaluations for NR* | V17.0.0 | §5.1, 5.3, 5.4, 7.2.2 | The extended-reality (XR) video traffic model. | [38.838 folder](https://www.3gpp.org/ftp/Specs/archive/38_series/38.838/) |
| 3GPP TS 28.312, *Intent driven management services for mobile networks* | V18.6.0 | title and concepts | Terminology for the LLM / intent interface. | [28.312 folder](https://www.3gpp.org/ftp/Specs/archive/28_series/28.312/) |
| 3GPP R1-031303 (RAN1#35, Ericsson), *System-level evaluation of OFDM – further considerations* | as submitted (2003) | EESM formula | The effective-SINR mapping (EESM) link-abstraction option. | [TSGR1_35 Docs folder](https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/TSGR1_35/Docs/) |
| Report ITU-R M.2135-1 | M.2135-1 | Annex 2, Tab. A2-1 (VoIP) | The VoIP traffic model. | [ITU page](https://www.itu.int/pub/R-REP-M.2135-2009) |

Sources that are not 3GPP or ITU documents (IEEE 802.16m EMD, NGMN, journal papers) are listed with
the items they support on the [Standards check](standards_check.md) page.
