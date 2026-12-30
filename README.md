# Replication code: common and bank-specific skew in Bank Nifty options, 2010–2026

Code for "Do index options price what their members price? Common and bank-specific skew in Bank Nifty options, 2010–2026" by Abhishek Chandra Shukla and Madhura Bedarkar (QRD 2027, IIT Bombay).

## Data

| Source | Access | Used for |
| --- | --- | --- |
| NSE futures and options bhavcopy, daily, Jan 2010 to Dec 2026 | Public, downloaded by `code/nse/dl.py` from nsearchives.nseindia.com | NSE measure of skew, put–call parity, expiry days |
| Bloomberg 30-day implied volatility at 90–110% moneyness, prices, free-float shares, India VIX | Licensed; not distributed | Bloomberg measure of skew, weights, returns, correlation, controls |
| Bank Nifty membership lists, 84 dates, 2006–2026 | Not distributed; `build_ds.py` and `an16.py` read `data/bank_nifty_membership.json`, a dictionary from ticker to the dates on which the stock is a member of Bank Nifty | Index membership |

Place the Bloomberg workbooks named in `code/analysis/load.py` in `data/bloomberg/`. For the index and each bank they hold daily `PX_LAST`, `CUR_MKT_CAP`, free-float shares and `30DAY_IMPVOL_90.0%MNY_DF`, `_95.0%`, `_100.0%`, `_105.0%` and `_110.0%`, exported with the Bloomberg Excel add-in, and one sheet holds the market series such as India VIX. Without them only the NSE-based parts can be rebuilt. The membership file is not distributed, and `build_ds.py` and `an16.py` expect a file with the layout given in the table.

IDFC Bank was renamed IDFC First Bank and its NSE symbol changed from IDFCBANK to IDFCFIRSTB on 16 January 2019; `iv.py` joins the two series. NSE changed the bhavcopy format on 8 July 2024. `iv.py` takes each trading date from the file name (YYYYMMDD) and parses expiry dates in both formats; `integrity.py` checks dates, monthly file counts, duplicates and expiry order before any estimation.

## Steps

In the repository root create `work/nse` and `work/audit/figures`, and copy the scripts of `code/analysis` into `work/audit`, because some of them read each other as text. Set `PYTHONPATH` to `../../code/nse:../../code/analysis`. Then:

1. In `work/nse`: `python ../../code/nse/dl.py 2010-01-01 2026-12-18 8 7200` downloads the bhavcopy files into `days/`. The arguments are the first date, the last date, the number of parallel downloads and a time limit in seconds; run it again to continue.
2. In `work/nse`: `python ../../code/nse/iv.py YEAR` for each year 2010 to 2026, then `make_30d.py`, `pcp.py` and `pcp2.py` from the same folder of code.
3. In `work/audit`: `load.py`, `audit4.py`, `audit7.py` and `build_ds.py` (Bloomberg panel, weights, controls), then `integrity.py`.
4. In `work/audit`: `an1.py` (gap series), `an20.py` and `an21.py` (reconciliation, liquidity, realised correlation), `an4.py`, `an5.py`, `an6.py`, `an7.py`, `an18.py`, `an19.py`, then `final_all.py`, `robust_final.py` and `figs_final.py`.
5. In `work/audit`: `final_review.py`, `final_review2.py`, `final_contrib.py`, `final_law.py`, `final_law2.py`, `final_owner.py`, `final_support.py`, `final_support2.py`, `figs_owner.py`, `final_guarantee.py`, `final_covid.py`, `final_growth.py`, `final_share.py`, `final_share2.py`, `final_share3.py`, `final_share4.py`, `appendix_ic.py`, `final_bench.py`, `final_bench_fig.py`, `final_bench_diag.py`, `final_bench_diag2.py`, `final_bench_chk1.py`, and `final_bench_diag3.py` once with the argument `NSE` and once with `BBG` (`ucfit.py` holds the model fits).
6. In `work/audit`: `final_ref1.py` (split with option-implied correlations), `final_ref2.py` (instrumental variables), `final_ref5.py` (forms of the implied correlation), `final_ref3.py` (joint model of the two sources, class in `biv.py`), `final_ref7.py`, `final_ref4.py`, `final_ref8.py` (cross terms, equal shares, Clark–West statistics, missing banks, free float), then `python final_ref3_boot.py par 499`, `python final_ref3_boot.py res 499` and `python final_ref3_boot.py res 499 4 implied` (bootstrap tests, about 25 minutes each).

Run every analysis script with `work/audit` as the current folder. The whole sequence was last run from this folder layout on 30 December 2026, from the raw files to the results of the paper.

## Where each result comes from

| Manuscript item | Script |
| --- | --- |
| Tables 1 to 4, A2, B1 and C1, correlation premium | `final_all.py` (writes `final_all.json`) |
| Table 2 variants (Bloomberg member set, common days, filter, NSE spread) | `an20.py` |
| Table 5 and Section 6.2 | `final_law.py`, `final_law2.py`; bank-week panel from `final_contrib.py` |
| Table 6 and the split of the increase | `final_share.py` |
| Table 7 | `final_share2.py` |
| Leaving out one bank (Section 6.3) | `final_share3.py` |
| Two-year windows, annual shares and Figure 2 | `final_share4.py` |
| Trends and Table 8 | `final_growth.py` |
| Table 9 | `final_law2.py`, `final_owner.py`, `final_support.py`, `final_support2.py`, `final_covid.py`, `final_guarantee.py` |
| Figure 3 | `figs_owner.py` |
| Table 12 | `robust_final.py`; liquidity screens with equal weights from `an20.py` |
| Table E3, option-implied rows of Tables 5 and 7, ownership shares with implied correlations | `final_ref1.py`, `final_ref5.py`; hand check and detectable effects in `final_ref4.py` |
| Instrumented coefficient in Table 5 | `final_ref2.py` |
| Tables E6 and E7, Clark–West panels of Table E8, missing banks and free float in Section 7 | `final_ref8.py` |
| Tables E4 and E5, joint model in Section 6.7 | `biv.py`, `final_ref3.py`, `final_ref3_boot.py`, `final_ref7.py` |
| Tables 10, 11, E1 and E2, Diebold–Mariano panels of Table E8, Figure 4 | `final_bench.py` (benchmark models, state-space fits, forecasts and bootstrap; writes `final_bench.json`), `ucfit.py` (model fits), `final_bench_fig.py` (Figure 4), `final_bench_diag.py`, `final_bench_diag2.py` and `final_bench_diag3.py` (residual checks and bootstrap by autoregressive order), `final_bench_chk1.py` (looks for bootstrap draws that did not converge; there are none). All read `share_series.pkl`, which `final_share.py` writes. |
| Realised and implied correlation series | `an21.py` (writes `realised.pkl`) |
| Three small former members (Section 4.3) | `an19.py` |
| Tables A3 and B2, 312 placebo dates and one-sided placebo shares | `final_review.py` |
| Instrumented lagged gap (Appendix B) | `final_review2.py` |
| Table C2 | `an4.py` (parity), `an5.py` (curvature, variance premium), `appendix_ic.py` (implied correlation) |
| Return dynamics and expiry-day test (Appendix C) | `an5.py`, `an6.py` |
| Tables D1 and D2 | `final_support.py`, `final_support2.py` |
| Interest-rate sensitivity (Section 4.2) | `iv.py` with `R` set to 0.03 and 0.09 |
| Figure 1, Figure A1 (`Figure2_gap_correlation.png`), Figure C1 (`Figure4_placebo.png`) and Figure C2 (`FigureA1_parity.png`) | `figs_final.py` |

Table A1 lists the conjectures and contains no estimates.

## Software

Python 3.13; pandas 3.0.5, numpy 2.5.3, statsmodels 0.15.0, scipy 1.18.1, arch 9.0.0, matplotlib 3.11.2, openpyxl 3.1.5.

## Notes

- Implied volatilities use the Black (1976) formula with a fixed 6% interest rate.
- Index skew, member skew and gap are measured on the same days (coverage of member weight at least 0.8).
- Standard errors are Newey–West; event tests compare each estimate with 535 (2024) or 217 (2016) placebo dates.
- Some scripts print more output than the manuscript reports.
- `an2.py`, `an3.py`, `an8.py`, `an9.py`, `an10.py`, `an11.py` and `an15.py` are earlier exploratory tests. The manuscript does not use their output; they are kept for transparency.
