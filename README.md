# SN21 miner model

LightGBM quantile models (P10/P50/P90 for cost, conversions and efficiency change at 7/14/28 days)
over features built from the SN21 episode payload. Container contract: one episode JSON per line on
stdin, one prediction JSON per line on stdout; no network; deterministic.
