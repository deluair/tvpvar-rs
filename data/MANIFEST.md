# Empirical inputs

Verified on 2026-12-30 (US Eastern). Counts exclude headers and include date columns. SHA-256 covers the exact CSV bytes. All three files are complete, with one row per observed date, ordered oldest first.

| File | Rows | Columns | First to last | SHA-256 |
|---|---:|---:|---|---|
| FEDFUNDS.csv | 869 | 2 | 1954-07 to 2026-11 | `7e5e2231b51b81124cf04ec3b8bb9c0fa789fa61a18d0de72560683ab8c02849` |
| monthly.csv | 799 | 111 | 1959-03 to 2025-09 | `a39d8985bc5926a0e9f7fdfe23071472f0550ea727e14c42cfba7f94364360c6` |
| industries.csv | 6,748 | 50 | 2000-01-03 to 2026-10-30 | `3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539` |
| ../benchmarks/macrodata.csv | 203 | 14 | 1959Q1 to 2009Q3 | `d93c0d3a7a77ef83c3af14e46032bb1d02ae3a512b22ab94159a8ca226fcf708` |

## Federal funds rate

The staged `FEDFUNDS.csv` is unchanged. [Board of Governors, H.15 via FRED](https://fred.stlouisfed.org/series/FEDFUNDS), monthly averages of daily effective rates in percent, unadjusted. The snapshot includes the November 2026 observation released December 1, 2026. The original download timestamp was not recorded. All overlapping levels matched the November FRED-MD file before differencing.

## Monthly macro panel

Federal Reserve Bank of St. Louis, [FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases), [November 2026 vintage CSV](https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2026-11-md.csv), SHA-256 `78456359a2be3cf62ccfeb3a9283063fd0865c415a4d8f1b71ab7d70d617f947`. Source has 814 monthly observations and 126 series plus date and a transformation row.

1. Take January 1959 through September 2025. October 2025 has gaps in 21 series. Keep only columns complete over the selected interval. Exclude names beginning with S&P and transformation code 7.
2. Preserve source order except for FEDFUNDS. Use the staged rate levels aligned by month and move the rate to the last column.
3. Apply the source transformation row in float64. Code 1 retains levels (9 columns), 2 takes first differences (16), 4 takes natural logs (5), 5 takes first differences of natural logs (47), and 6 takes second differences of natural logs (33). No annualization, multiplication by 100, outlier replacement or interpolation.
4. Drop the first two dates for common support. Write ISO month starts and 15 significant digits. The example treats RPI through ISRATIOx as slow (56 columns), the next 53 as fast and the last column as policy. This ordering is a modeling choice.

## Daily industry returns

Kenneth R. French Data Library, [49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), October 2026 CRSP vintage. Archive SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. The upstream URL rolls forward. Member `49_Industry_Portfolios_Daily.csv`, first value-weighted daily block. Dates are YYYYMMDD trading days.

The staged `ff49_daily_2000_2026.csv` (SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`) contains the extract from 2000 onward. All 49 labels, dates and 330,652 returns matched the source after dividing reported percent by 100. The committed file trims trailing fractional zeros and redundant decimal points. Industry portfolios are financial series, distinct from the monthly macro indicators.

## Legacy regression fixture

[Statsmodels US macrodata](https://github.com/statsmodels/statsmodels/tree/main/statsmodels/datasets/macrodata), byte-matched to the installed statsmodels 0.15.0 package. The CSV contains year and quarter followed by 12 series. The original statistical release vintage is unconfirmed. Used only for numerical regression checks.

The project MIT license covers code. Source data retain their providers' terms and attribution.
