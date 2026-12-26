# Reference tables used in calibration and evaluation

*Português abaixo.*

Small, factual tables of the standard values that VektorRAN's calibration and IMT-2020 evaluation
compare against. Every row carries its provenance: `document`, `version`, `table_clause`, `page`
(when known) and a `note`. No text of any standard is copied here, only the numbers needed to check
the code, each with its source. The documents themselves are not in this repository; see
[Standards used](../../docs/standards.md) for where to download them and
`scripts/fetch_standards.py` to fetch them into a local, git-ignored `standards_cache/`.

| file | source | used by |
|---|---|---|
| `itu_m2412_table5_config_a.csv` | Report ITU-R M.2412-0, Tables 5a–5c (configuration A) for InH-, Dense Urban- and Rural-eMBB | `scripts/imt2020_eval.py` (`ENVIRONMENTS`, `BANDWIDTH_MHZ`, `UE_NOISE_FIGURE_DB`); the `script_field` column names the constant. Rows with an empty `script_field` are listed in `docs/imt2020.md` §2 and set by the deployment components |
| `itu_m2410_dl_requirements.csv` | Report ITU-R M.2410-0, Tables 1–2, downlink | `scripts/imt2020_eval.py` (`REQUIREMENTS`) |
| `tr37910_oh1_overhead.csv` | 3GPP TR 37.910 V16.1.0, Table B.3.1.1-2 (OH1, FDD, FR1), evaluated at 52 PRB / 1 ms slot | `scripts/imt2020_eval.py` (`N_RE_OVERHEAD` = ⌊168 − Σ⌋ = 144) |
| `tr37910_nr_fdd_results.csv` | 3GPP TR 37.910 V16.1.0, NR FDD results, 10 MHz, channel model A (page numbers of the ETSI PDF) | reference ranges in `docs/imt2020.md` §4.2 (not used by code) |
| `tr38821_dl_calibration.csv` | 3GPP TR 38.821 V16.2.0, Table 6.1.1.2-1 (DL, mean of the companies) | `tests/test_ntn.py` (`TR38821_DL`) |

The 3GPP R1-165974 and R1-165975 calibration curves are not duplicated here. Their across-company
summary statistics are already in `tests/calibration/r1_165974_large_scale.csv` and
`tests/calibration/r1_165975_full.csv` (format and source in
[Calibration reference](../../docs/calibration_reference.md)).

`tests/test_reference_tables.py` checks that these files agree with the constants in the code, so
a change on one side without the other fails the test suite.

---

# Tabelas de referência usadas na calibração e na avaliação

Tabelas pequenas e factuais dos valores das normas com os quais a calibração e a avaliação IMT-2020 do
VektorRAN se comparam. Cada linha traz a sua procedência: `document`, `version`, `table_clause`, `page`
(quando conhecida) e uma `note`. Nenhum texto de norma é copiado aqui, só os números necessários para
conferir o código, cada um com a sua fonte. Os documentos em si não estão neste repositório; ver
[Normas usadas](../../docs/standards.pt.md) para saber onde baixá-los e `scripts/fetch_standards.py`
para baixá-los num `standards_cache/` local, ignorado pelo git.

| arquivo | fonte | usado por |
|---|---|---|
| `itu_m2412_table5_config_a.csv` | Relatório ITU-R M.2412-0, Tabelas 5a–5c (configuração A) para InH-, Dense Urban- e Rural-eMBB | `scripts/imt2020_eval.py` (`ENVIRONMENTS`, `BANDWIDTH_MHZ`, `UE_NOISE_FIGURE_DB`); a coluna `script_field` dá o nome da constante. Linhas com `script_field` vazio estão em `docs/imt2020.pt.md` §2 e são definidas pelos componentes de implantação |
| `itu_m2410_dl_requirements.csv` | Relatório ITU-R M.2410-0, Tabelas 1–2, downlink | `scripts/imt2020_eval.py` (`REQUIREMENTS`) |
| `tr37910_oh1_overhead.csv` | 3GPP TR 37.910 V16.1.0, Tabela B.3.1.1-2 (OH1, FDD, FR1), avaliada em 52 PRB / slot de 1 ms | `scripts/imt2020_eval.py` (`N_RE_OVERHEAD` = ⌊168 − Σ⌋ = 144) |
| `tr37910_nr_fdd_results.csv` | 3GPP TR 37.910 V16.1.0, resultados de NR FDD, 10 MHz, modelo de canal A (páginas do PDF da ETSI) | faixas de referência em `docs/imt2020.pt.md` §4.2 (não usadas pelo código) |
| `tr38821_dl_calibration.csv` | 3GPP TR 38.821 V16.2.0, Tabela 6.1.1.2-1 (DL, média das empresas) | `tests/test_ntn.py` (`TR38821_DL`) |

As curvas de calibração das 3GPP R1-165974 e R1-165975 não são duplicadas aqui. As suas estatísticas
resumidas entre empresas já estão em `tests/calibration/r1_165974_large_scale.csv` e
`tests/calibration/r1_165975_full.csv` (formato e fonte em
[Referência de calibração](../../docs/calibration_reference.pt.md)).

`tests/test_reference_tables.py` confere que estes arquivos batem com as constantes do código, de modo
que uma mudança de um lado sem o outro faz a suíte de testes falhar.
