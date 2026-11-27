# Data description

File: `data/data.csv`, daily frequency, trading days, not redistributed with the code.

| column | content |
|---|---|
| DATE | trading date |
| SWTI | WTI crude oil spot price (USD per barrel) |
| FWTI | WTI crude oil futures price (USD per barrel) |
| PRO | propane price |
| COM | commodity price index |
| GAS | natural gas price |
| RDL | (as in the data set of Yan et al., 2021) |
| RUB | rubber price |
| GOLD | gold price |
| SIL | silver price |

Period: 1997 to 28 February 2019.

| block | period | observations |
|---|---|---|
| training | 1997-01-01 to 2011-12-31 | 3,758 |
| validation | 2012-01-01 to 2014-12-31 | 753 |
| test | 2015-01-01 to 2019-02-28 | 1,036 |

Both WTI series are same-day closing values. Forecasts are issued after the close of day t.

Source: China Wind Economic Database (commercial licence). The data set was published by Yan et al. (2021) as supplementary material to their article; please obtain it from there. Check your copy with

```
python src/make_checksum.py data/data.csv
```

Expected SHA-256: `b01135da858b20b8dc1120f0d89b60d358d85e2d2ea5220b983a6cc8556744e6`

## Stored decompositions

`decompositions/` (if present) contains the rolling CEEMDAN cache in the format written by `src/decompose.py`: one file per block of 200 origins, each holding the origin indices and, per origin, an array of shape (K, 80) with the last 80 columns of the K components, ordered from high frequency to the residue. Values are standardised with training-block statistics, so the file does not contain prices in USD.
