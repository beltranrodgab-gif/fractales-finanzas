# Phase 1 data quality (row 107) — no prices, coverage only

Panel: 129 series, 1980-01-02 → 2026-12-08

## Series available per year

|      |   industry |   sector |   asset |   stocks |
|-----:|-----------:|---------:|--------:|---------:|
| 1980 |          0 |        0 |       2 |        0 |
| 1981 |          0 |        0 |       2 |        0 |
| 1982 |          0 |        0 |       2 |        0 |
| 1983 |          1 |        0 |       2 |        0 |
| 1984 |          2 |        0 |       2 |        0 |
| 1985 |          6 |        0 |       4 |        0 |
| 1986 |         24 |        0 |       5 |        0 |
| 1987 |         29 |        0 |       5 |        0 |
| 1988 |         29 |        0 |       5 |        0 |
| 1989 |         30 |        0 |       5 |        0 |
| 1990 |         32 |        0 |       5 |        0 |
| 1991 |         32 |        0 |       5 |        0 |
| 1992 |         32 |        0 |       7 |        0 |
| 1993 |         33 |        0 |       8 |        0 |
| 1994 |         33 |        0 |       8 |        0 |
| 1995 |         33 |        0 |       8 |        0 |
| 1996 |         33 |        0 |       9 |        0 |
| 1997 |         35 |        0 |       9 |        0 |
| 1998 |         36 |        0 |       9 |        8 |
| 1999 |         36 |        9 |      10 |        8 |
| 2000 |         36 |        9 |      11 |        8 |
| 2001 |         38 |        9 |      11 |        8 |
| 2002 |         38 |        9 |      13 |        8 |
| 2003 |         38 |        9 |      18 |        8 |
| 2004 |         38 |        9 |      18 |        8 |
| 2005 |         38 |        9 |      19 |        8 |
| 2006 |         38 |        9 |      20 |        8 |
| 2007 |         38 |        9 |      22 |        8 |
| 2008 |         38 |        9 |      22 |        8 |
| 2009 |         38 |        9 |      22 |        8 |
| 2010 |         38 |        9 |      22 |        8 |
| 2011 |         38 |        9 |      22 |        8 |
| 2012 |         38 |        9 |      22 |        8 |
| 2013 |         38 |        9 |      22 |        8 |
| 2014 |         38 |        9 |      22 |        8 |
| 2015 |         38 |        9 |      22 |        8 |
| 2016 |         38 |        9 |      22 |        8 |
| 2017 |         38 |        9 |      22 |        8 |
| 2018 |         37 |        9 |      22 |        8 |
| 2019 |         37 |        9 |      22 |        8 |
| 2020 |         37 |        9 |      22 |        8 |
| 2021 |         37 |        9 |      22 |        8 |
| 2022 |         33 |        9 |      22 |        8 |
| 2023 |         33 |        9 |      22 |        8 |
| 2024 |         33 |        9 |      22 |        8 |
| 2025 |         33 |        9 |      22 |        8 |
| 2026 |         32 |        9 |      22 |        8 |

## Markets (own catalogue needs ≥ 15 years of index history)



## Reliability filter (clean.py rules R1–R8): values removed / filled and grade per series

| series                    |   values |   impossible |   spikes |   cross_source |   cross_source_flagged_only |   stale |   agree_with_other_sources | grade   |   filled_gaps |   usable_days |
|:--------------------------|---------:|-------------:|---------:|---------------:|----------------------------:|--------:|---------------------------:|:--------|--------------:|--------------:|
| industry:fsaix            |     9542 |            0 |        0 |              0 |                           0 |     489 |                 nan        | B       |           316 |          8585 |
| industry:fsavx            |    10189 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           362 |          9767 |
| industry:fsrbx            |    10189 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           362 |          9767 |
| industry:fbiox            |    10324 |            0 |        0 |              0 |                           0 |      12 |                 nan        | B       |           365 |          9907 |
| industry:fschx            |    10421 |            0 |        0 |              0 |                           0 |      21 |                 nan        | B       |           370 |         10007 |
| industry:fscsx            |    10421 |            0 |        0 |              0 |                           0 |      19 |                 nan        | B       |           370 |         10007 |
| industry:fspcx            |    10324 |            0 |        0 |              0 |                           0 |       9 |                 nan        | B       |           366 |          9907 |
| industry:fcyix            |     7377 |            0 |        0 |              0 |                           0 |     172 |                 nan        | B       |           265 |          6689 |
| industry:fsdax            |    10731 |            0 |        0 |              0 |                           0 |       5 |                 nan        | B       |           379 |         10327 |
| industry:fselx            |    10421 |            0 |        0 |              0 |                           0 |      19 |                 nan        | B       |           370 |         10007 |
| industry:fsenx            |    11445 |            0 |        0 |              0 |                           0 |     833 |                 nan        | B       |           383 |         10694 |
| industry:fsesx            |     9547 |            0 |        0 |              0 |                           0 |     489 |                 nan        | B       |           316 |          8590 |
| industry:fslex            |     9430 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           338 |          8986 |
| industry:fidsx            |    11340 |            0 |        0 |              0 |                           0 |     721 |                 nan        | B       |           383 |         10694 |
| industry:fdfax            |    10421 |            0 |        0 |              0 |                           0 |      19 |                 nan        | B       |           370 |         10007 |
| industry:fsagx            |    10324 |            0 |        0 |              0 |                           0 |       9 |                 nan        | B       |           366 |          9907 |
| industry:fsphx            |    11445 |            0 |        0 |              0 |                           0 |     817 |                 nan        | B       |           383 |         10694 |
| industry:fshcx            |    10189 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           362 |          9767 |
| industry:fshox            |    10126 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           360 |          9702 |
| industry:fdcpx            |    10421 |            0 |        0 |              0 |                           0 |      19 |                 nan        | B       |           370 |         10007 |
| industry:fsrpx            |    10324 |            0 |        0 |              0 |                           0 |       9 |                 nan        | B       |           366 |          9907 |
| industry:fslbx            |    10421 |            0 |        0 |              0 |                           0 |      19 |                 nan        | B       |           370 |         10007 |
| industry:fsmex            |     7199 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           266 |          6681 |
| industry:fbmpx            |    10189 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           362 |          9767 |
| industry:fnarx            |     7491 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           276 |          6986 |
| industry:fsdpx            |    10126 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           360 |          9702 |
| industry:fsptx            |    11445 |            0 |        0 |              0 |                           0 |     294 |                 nan        | B       |           394 |         11061 |
| industry:fstcx            |    10421 |            0 |        0 |              0 |                           0 |      19 |                 nan        | B       |           370 |         10007 |
| industry:fsrfx            |    10126 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           360 |          9702 |
| industry:fsutx            |    11340 |            0 |        0 |              0 |                           0 |     735 |                 nan        | B       |           382 |         10694 |
| industry:fwrlx            |     6592 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           246 |          6057 |
| industry:fscpx            |     9177 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           330 |          8725 |
| industry:fphax            |     6407 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           239 |          5863 |
| industry:fresx            |    10092 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           360 |          9670 |
| industry:fscgx            |     7898 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           279 |          7393 |
| industry:fsvlx            |    10324 |            0 |        0 |              0 |                           0 |       9 |                 nan        | C       |           366 |          9907 |
| industry:fsngx            |     7690 |            0 |        0 |              0 |                           0 |     489 |                 nan        | B       |           256 |          6674 |
| industry:fsdcx            |     8395 |            0 |        0 |              0 |                           0 |     489 |                 nan        | B       |           279 |          7403 |
| sector:xlb                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xle                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xlf                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xli                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xlk                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xlp                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xlu                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xlv                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| sector:xly                |     7033 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           262 |          6512 |
| asset:spy                 |     8523 |            0 |        0 |              0 |                           1 |       0 |                   0.999883 | A       |           309 |          8051 |
| asset:vfinx               |    11831 |            0 |        0 |              0 |                           1 |       0 |                   0.999883 | A       |           413 |         11461 |
| asset:naesx               |    11831 |            0 |        0 |              0 |                           0 |    1194 |                 nan        | B       |           389 |         10690 |
| asset:iwm                 |     6673 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           249 |          6142 |
| asset:qqq                 |     6981 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           258 |          6457 |
| asset:vustx               |    10218 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           363 |          9797 |
| asset:vfitx               |     8841 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           320 |          8373 |
| asset:vfisx               |     8841 |            0 |        0 |              0 |                           0 |     996 |                 nan        | B       |           305 |          3341 |
| asset:tlt                 |     6132 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           226 |          5576 |
| asset:ief                 |     6132 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           226 |          5576 |
| asset:shy                 |     6132 |            0 |        0 |              0 |                           0 |      12 |                 nan        | B       |           226 |          5564 |
| asset:vwesx               |    11831 |            0 |        0 |              0 |                           0 |      47 |                 nan        | B       |           412 |         11351 |
| asset:lqd                 |     6132 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           226 |          5576 |
| asset:vwehx               |    11831 |            0 |        0 |              0 |                           0 |    2657 |                 nan        | B       |           336 |          1514 |
| asset:hyg                 |     4948 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           182 |          4347 |
| asset:gld                 |     5548 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           206 |          4972 |
| asset:uup                 |     4976 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           183 |          4377 |
| asset:dbc                 |     5244 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           194 |          4656 |
| asset:pcrix               |     6150 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           227 |          5593 |
| asset:efa                 |     6364 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           238 |          5821 |
| asset:eem                 |     5953 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           220 |          5391 |
| asset:vgtsx               |     7703 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           283 |          7203 |
| country_etf:ewa           |     7722 |            0 |        0 |              0 |                           0 |      12 |                 nan        | B       |           283 |          7223 |
| country_etf:ewc           |     7722 |            0 |        0 |              0 |                           0 |      58 |                 nan        | B       |           284 |          7223 |
| country_etf:ewd           |     7722 |            0 |        0 |              0 |                           0 |       5 |                 nan        | B       |           284 |          7223 |
| country_etf:ewg           |     7722 |            0 |        0 |              0 |                           0 |      13 |                 nan        | B       |           284 |          7223 |
| country_etf:ewh           |     7722 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           284 |          7223 |
| country_etf:ewi           |     7722 |            0 |        1 |              0 |                           0 |       5 |                 nan        | B       |           284 |          7218 |
| country_etf:ewj           |     7722 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           284 |          7223 |
| country_etf:ewk           |     7722 |            0 |        0 |              0 |                           0 |      59 |                 nan        | B       |           280 |          7213 |
| country_etf:ewl           |     7722 |            0 |        0 |              0 |                           0 |       8 |                 nan        | B       |           284 |          7223 |
| country_etf:ewm           |     7722 |            0 |        0 |              0 |                           0 |      13 |                 nan        | B       |           284 |          7219 |
| country_etf:ewn           |     7722 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           284 |          7223 |
| country_etf:ewo           |     7722 |            0 |        1 |              0 |                           0 |      90 |                 nan        | B       |           282 |          7217 |
| country_etf:ewp           |     7722 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           284 |          7223 |
| country_etf:ewq           |     7722 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           284 |          7223 |
| country_etf:ews           |     7722 |            0 |        0 |              0 |                           0 |      13 |                 nan        | B       |           284 |          7218 |
| country_etf:ewu           |     7722 |            0 |        0 |              0 |                           0 |      10 |                 nan        | B       |           284 |          7223 |
| country_etf:eww           |     7722 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           284 |          7223 |
| country_etf:ewy           |     6683 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           249 |          6152 |
| country_etf:ewt           |     6654 |            0 |        0 |              0 |                           0 |       8 |                 nan        | B       |           248 |          6122 |
| country_etf:ewz           |     6640 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           246 |          6107 |
| country_etf:eza           |     5997 |            0 |        0 |              0 |                           0 |      11 |                 nan        | B       |           221 |          5436 |
| country_etf:fxi           |     5577 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           206 |          5002 |
| country_etf:ech           |     4792 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           179 |          4187 |
| country_etf:tur           |     4705 |            0 |        1 |              0 |                           0 |       0 |                 nan        | B       |           173 |          4096 |
| country_etf:eis           |     4705 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           173 |          4097 |
| country_etf:thd           |     4703 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           173 |          4093 |
| country_etf:eido          |     4173 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           155 |          3546 |
| country_etf:epol          |     4160 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           155 |          3532 |
| country_etf:enzl          |     4091 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           153 |          3462 |
| country_etf:argt          |     3966 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           148 |          3332 |
| country_etf:enor          |     3741 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           140 |          3097 |
| country_etf:eden          |     3739 |            0 |        0 |              0 |                           0 |       5 |                 nan        | B       |           140 |          3097 |
| country_etf:inda          |     3733 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           140 |          3091 |
| country_etf:ksa           |     2823 |            0 |        0 |              0 |                           0 |      29 |                 nan        | B       |           105 |          2147 |
| country_fund:fpbfx        |    10125 |            0 |        0 |              0 |                           0 |       5 |                 nan        | B       |           360 |          9701 |
| country_fund:ficdx        |     9181 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           330 |          8727 |
| country_fund:femkx        |     9091 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           328 |          8636 |
| country_fund:fjpnx        |     8618 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           312 |          8147 |
| country_fund:fseax        |     8469 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           307 |          7992 |
| country_fund:flatx        |     7925 |            0 |        0 |              0 |                           0 |      16 |                 nan        | B       |           285 |          7410 |
| country_fund:fnorx        |     7825 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           288 |          7331 |
| country_fund:fhkcx        |     7723 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           284 |          7226 |
| global_sector:ixn         |     6299 |            0 |        0 |              0 |                           0 |      18 |                 nan        | B       |           233 |          5748 |
| global_sector:ixg         |     6299 |            0 |        0 |              0 |                           0 |      24 |                 nan        | B       |           233 |          5748 |
| global_sector:ixj         |     6299 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           233 |          5748 |
| global_sector:ixc         |     6303 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           235 |          5756 |
| global_sector:ixp         |     6299 |            0 |        0 |              0 |                           0 |       4 |                 nan        | B       |           233 |          5748 |
| global_sector:mxi         |     5084 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           189 |          4491 |
| global_sector:exi         |     5081 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           189 |          4487 |
| global_sector:kxi         |     5083 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           191 |          4492 |
| global_sector:rxi         |     5084 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           190 |          4492 |
| global_sector:jxi         |     5084 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           189 |          4491 |
| stocks:n_liquid           |     7278 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           269 |          6764 |
| stocks:breadth_50d        |     7258 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           269 |          6744 |
| stocks:breadth_200d       |     7258 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           269 |          6744 |
| stocks:new_high_minus_low |     7258 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           269 |          6744 |
| stocks:advance_share      |     7256 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           270 |          6741 |
| stocks:dispersion         |     7256 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           270 |          6741 |
| stocks:ew_return          |     7256 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           270 |          6741 |
| stocks:median_20d         |     7256 |            0 |        0 |              0 |                           0 |       0 |                 nan        | B       |           270 |          6741 |

## Every series (before cleaning)

| series                    | source                                        | kind   |   publication_lag_days | start      | end        |   days |   missing_business_days_pct |   moves_over_15pct |   largest_move_pct |   stale_runs_5d |   largest_daily_change |
|:--------------------------|:----------------------------------------------|:-------|-----------------------:|:-----------|:-----------|-------:|----------------------------:|-------------------:|-------------------:|----------------:|-----------------------:|
| industry:fsaix            | Tiingo (Air transport)                        | price  |                      0 | 1985-12-16 | 2023-10-27 |   9542 |                        3.42 |                  2 |               20.5 |               1 |                nan     |
| industry:fsavx            | Tiingo (Automotive)                           | price  |                      0 | 1986-06-30 | 2026-12-08 |  10189 |                        3.44 |                  1 |               16.5 |               0 |                nan     |
| industry:fsrbx            | Tiingo (Banking)                              | price  |                      0 | 1986-06-30 | 2026-12-08 |  10189 |                        3.44 |                  8 |               18.8 |               0 |                nan     |
| industry:fbiox            | Tiingo (Biotech)                              | price  |                      0 | 1985-12-16 | 2026-12-08 |  10324 |                        3.44 |                  1 |               17.7 |               1 |                nan     |
| industry:fschx            | Tiingo (Chemicals)                            | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  1 |               18.7 |               1 |                nan     |
| industry:fscsx            | Tiingo (Software)                             | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  2 |               16.9 |               1 |                nan     |
| industry:fspcx            | Tiingo (Insurance)                            | price  |                      0 | 1985-12-16 | 2026-12-08 |  10324 |                        3.44 |                  1 |               16.7 |               1 |                nan     |
| industry:fcyix            | Tiingo (Industrials)                          | price  |                      0 | 1997-02-28 | 2026-07-16 |   7377 |                        3.76 |                  0 |               11.8 |               1 |                nan     |
| industry:fsdax            | Tiingo (Defense & aerospace)                  | price  |                      0 | 1984-05-08 | 2026-12-08 |  10731 |                        3.42 |                  0 |               14   |               1 |                nan     |
| industry:fselx            | Tiingo (Semiconductors)                       | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  4 |               18.8 |               1 |                nan     |
| industry:fsenx            | Tiingo (Energy)                               | price  |                      0 | 1981-07-14 | 2026-12-08 |  11445 |                        3.39 |                  6 |               21.7 |              41 |                nan     |
| industry:fsesx            | Tiingo (Energy services)                      | price  |                      0 | 1985-12-16 | 2023-11-03 |   9547 |                        3.42 |                  7 |               28.1 |               1 |                nan     |
| industry:fslex            | Tiingo (Environment)                          | price  |                      0 | 1989-06-29 | 2026-12-08 |   9430 |                        3.47 |                  0 |               13.9 |               0 |                nan     |
| industry:fidsx            | Tiingo (Financials)                           | price  |                      0 | 1981-12-10 | 2026-12-08 |  11340 |                        3.4  |                  2 |               15.4 |              37 |                nan     |
| industry:fdfax            | Tiingo (Consumer staples)                     | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  0 |               14.1 |               1 |                nan     |
| industry:fsagx            | Tiingo (Gold miners)                          | price  |                      0 | 1985-12-16 | 2026-12-08 |  10324 |                        3.44 |                  4 |               24   |               1 |                nan     |
| industry:fsphx            | Tiingo (Health care)                          | price  |                      0 | 1981-07-14 | 2026-12-08 |  11445 |                        3.39 |                  1 |               18.6 |              43 |                nan     |
| industry:fshcx            | Tiingo (Health care services)                 | price  |                      0 | 1986-06-30 | 2026-12-08 |  10189 |                        3.44 |                  1 |               15.8 |               0 |                nan     |
| industry:fshox            | Tiingo (Construction & housing)               | price  |                      0 | 1986-09-29 | 2026-12-08 |  10126 |                        3.44 |                  3 |               21.2 |               0 |                nan     |
| industry:fdcpx            | Tiingo (Tech hardware)                        | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  2 |               25.4 |               1 |                nan     |
| industry:fsrpx            | Tiingo (Retailing)                            | price  |                      0 | 1985-12-16 | 2026-12-08 |  10324 |                        3.44 |                  1 |               15.9 |               1 |                nan     |
| industry:fslbx            | Tiingo (Brokerage)                            | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  1 |               19   |               1 |                nan     |
| industry:fsmex            | Tiingo (Medical devices)                      | price  |                      0 | 1998-04-28 | 2026-12-08 |   7199 |                        3.58 |                  0 |               11.9 |               0 |                nan     |
| industry:fbmpx            | Tiingo (Communication services)               | price  |                      0 | 1986-06-30 | 2026-12-08 |  10189 |                        3.44 |                  0 |               14.4 |               0 |                nan     |
| industry:fnarx            | Tiingo (Natural resources)                    | price  |                      0 | 1997-02-28 | 2026-12-08 |   7491 |                        3.57 |                  4 |               19.9 |               0 |                nan     |
| industry:fsdpx            | Tiingo (Materials)                            | price  |                      0 | 1986-09-29 | 2026-12-08 |  10126 |                        3.44 |                  1 |               24   |               0 |                nan     |
| industry:fsptx            | Tiingo (Technology)                           | price  |                      0 | 1981-07-14 | 2026-12-08 |  11445 |                        3.39 |                  4 |               20.5 |              15 |                nan     |
| industry:fstcx            | Tiingo (Telecom)                              | price  |                      0 | 1985-07-29 | 2026-12-08 |  10421 |                        3.44 |                  1 |               15.1 |               1 |                nan     |
| industry:fsrfx            | Tiingo (Transportation)                       | price  |                      0 | 1986-09-29 | 2026-12-08 |  10126 |                        3.44 |                  2 |               15.9 |               0 |                nan     |
| industry:fsutx            | Tiingo (Utilities)                            | price  |                      0 | 1981-12-10 | 2026-12-08 |  11340 |                        3.4  |                  0 |               14.1 |              37 |                nan     |
| industry:fwrlx            | Tiingo (Wireless)                             | price  |                      0 | 2000-09-21 | 2026-12-08 |   6592 |                        3.61 |                  0 |               13   |               0 |                nan     |
| industry:fscpx            | Tiingo (Consumer discretionary)               | price  |                      0 | 1990-06-29 | 2026-12-08 |   9177 |                        3.48 |                  0 |               13.8 |               0 |                nan     |
| industry:fphax            | Tiingo (Pharma)                               | price  |                      0 | 2001-06-18 | 2026-12-08 |   6407 |                        3.61 |                  0 |                9.9 |               0 |                nan     |
| industry:fresx            | Tiingo (Real estate)                          | price  |                      0 | 1986-11-14 | 2026-12-08 |  10092 |                        3.45 |                  5 |               18.8 |               0 |                nan     |
| industry:fscgx            | Tiingo (Industrial equipment)                 | price  |                      0 | 1986-09-29 | 2018-01-26 |   7898 |                        3.39 |                  1 |               29.3 |               0 |                nan     |
| industry:fsvlx            | Tiingo (Consumer finance/fintech)             | price  |                      0 | 1985-12-16 | 2026-12-08 |  10324 |                        3.44 |                  1 |               16   |               1 |                nan     |
| industry:fsngx            | Tiingo (Natural gas)                          | price  |                      0 | 1993-04-21 | 2023-11-03 |   7690 |                        3.49 |                  4 |               24.2 |               1 |                nan     |
| industry:fsdcx            | Tiingo (Communications equipment)             | price  |                      0 | 1990-06-29 | 2023-10-27 |   8395 |                        3.46 |                  1 |               18.3 |               1 |                nan     |
| sector:xlb                | Tiingo (SPDR XLB)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  0 |               12.5 |               0 |                nan     |
| sector:xle                | Tiingo (SPDR XLE)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  3 |               20.1 |               0 |                nan     |
| sector:xlf                | Tiingo (SPDR XLF)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  5 |               16.7 |               0 |                nan     |
| sector:xli                | Tiingo (SPDR XLI)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  0 |               12.7 |               0 |                nan     |
| sector:xlk                | Tiingo (SPDR XLK)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  1 |               16.1 |               0 |                nan     |
| sector:xlp                | Tiingo (SPDR XLP)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  0 |                9.4 |               0 |                nan     |
| sector:xlu                | Tiingo (SPDR XLU)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  0 |               12.8 |               0 |                nan     |
| sector:xlv                | Tiingo (SPDR XLV)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  0 |               14.2 |               0 |                nan     |
| sector:xly                | Tiingo (SPDR XLY)                             | price  |                      0 | 1998-12-22 | 2026-12-08 |   7033 |                        3.6  |                  0 |               12.7 |               0 |                nan     |
| asset:spy                 | Tiingo (S&P 500 ETF)                          | price  |                      0 | 1993-01-29 | 2026-12-08 |   8523 |                        3.51 |                  0 |               14.5 |               0 |                nan     |
| asset:vfinx               | Tiingo (S&P 500 fund (1976))                  | price  |                      0 | 1976-08-31 | 2026-12-08 |  12593 |                        3.99 |                  1 |               20.5 |               0 |                nan     |
| asset:naesx               | Tiingo (US small caps fund)                   | price  |                      0 | 1980-01-02 | 2026-12-08 |  11831 |                        3.38 |                  4 |               24.2 |              59 |                nan     |
| asset:iwm                 | Tiingo (Russell 2000 ETF)                     | price  |                      0 | 2000-05-26 | 2026-12-08 |   6673 |                        3.61 |                  0 |               13.3 |               0 |                nan     |
| asset:qqq                 | Tiingo (Nasdaq 100 ETF)                       | price  |                      0 | 1999-03-10 | 2026-12-08 |   6981 |                        3.58 |                  1 |               16.8 |               0 |                nan     |
| asset:vustx               | Tiingo (Long Treasury fund (1986))            | price  |                      0 | 1986-05-19 | 2026-12-08 |  10218 |                        3.44 |                  0 |                7.8 |               0 |                nan     |
| asset:vfitx               | Tiingo (Intermediate Treasury fund (1991))    | price  |                      0 | 1991-10-28 | 2026-12-08 |   8841 |                        3.5  |                  0 |                2.6 |               0 |                nan     |
| asset:vfisx               | Tiingo (Short Treasury fund)                  | price  |                      0 | 1991-10-28 | 2026-12-08 |   8841 |                        3.5  |                  0 |                1   |              96 |                nan     |
| asset:tlt                 | Tiingo (20y+ Treasury ETF)                    | price  |                      0 | 2002-07-26 | 2026-12-08 |   6132 |                        3.55 |                  0 |                7.5 |               0 |                nan     |
| asset:ief                 | Tiingo (7-10y Treasury ETF)                   | price  |                      0 | 2002-07-26 | 2026-12-08 |   6132 |                        3.55 |                  0 |                3.4 |               0 |                nan     |
| asset:shy                 | Tiingo (1-3y Treasury ETF)                    | price  |                      0 | 2002-07-26 | 2026-12-08 |   6132 |                        3.55 |                  0 |                1   |               0 |                nan     |
| asset:vwesx               | Tiingo (Long investment-grade corporate fund) | price  |                      0 | 1980-01-02 | 2026-12-08 |  11831 |                        3.38 |                  0 |                5.1 |               3 |                nan     |
| asset:lqd                 | Tiingo (Investment-grade corporate ETF)       | price  |                      0 | 2002-07-26 | 2026-12-08 |   6132 |                        3.55 |                  0 |                9.8 |               0 |                nan     |
| asset:vwehx               | Tiingo (High-yield corporate fund (1980))     | price  |                      0 | 1980-01-02 | 2026-12-08 |  11831 |                        3.38 |                  0 |               12.2 |             209 |                nan     |
| asset:hyg                 | Tiingo (High-yield corporate ETF)             | price  |                      0 | 2007-04-11 | 2026-12-08 |   4948 |                        3.55 |                  0 |               12.3 |               0 |                nan     |
| asset:gld                 | Tiingo (Gold ETF (2004))                      | price  |                      0 | 2004-11-18 | 2026-12-08 |   5548 |                        3.58 |                  0 |               11.3 |               0 |                nan     |
| asset:uup                 | Tiingo (US dollar ETF (2007))                 | price  |                      0 | 2007-03-01 | 2026-12-08 |   4976 |                        3.55 |                  0 |                3.8 |               0 |                nan     |
| asset:dbc                 | Tiingo (Commodities ETF (2006))               | price  |                      0 | 2006-02-03 | 2026-12-08 |   5244 |                        3.57 |                  0 |                7.9 |               0 |                nan     |
| asset:pcrix               | Tiingo (Commodity fund (2002))                | price  |                      0 | 2002-07-01 | 2026-12-08 |   6150 |                        3.56 |                  0 |               11.3 |               0 |                nan     |
| asset:efa                 | Tiingo (Developed markets ex-US ETF)          | price  |                      0 | 2001-08-17 | 2026-12-08 |   6364 |                        3.62 |                  1 |               15.9 |               0 |                nan     |
| asset:eem                 | Tiingo (Emerging markets ETF)                 | price  |                      0 | 2003-04-11 | 2026-12-08 |   5953 |                        3.56 |                  3 |               22.8 |               0 |                nan     |
| asset:vgtsx               | Tiingo (International stock fund (1996))      | price  |                      0 | 1996-04-29 | 2026-12-08 |   7703 |                        3.56 |                  0 |               12.1 |               0 |                nan     |
| country_etf:ewa           | Tiingo (Australia country ETF)                | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  2 |               20.7 |               0 |                nan     |
| country_etf:ewc           | Tiingo (Canada country ETF)                   | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  0 |               13.3 |               5 |                nan     |
| country_etf:ewd           | Tiingo (Sweden country ETF)                   | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  0 |               13.7 |               1 |                nan     |
| country_etf:ewg           | Tiingo (Germany country ETF)                  | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  1 |               19.8 |               1 |                nan     |
| country_etf:ewh           | Tiingo (Hong Kong country ETF)                | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  4 |               20.3 |               0 |                nan     |
| country_etf:ewi           | Tiingo (Italy country ETF)                    | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  2 |               15.6 |               1 |                nan     |
| country_etf:ewj           | Tiingo (Japan country ETF)                    | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  1 |               17.2 |               0 |                nan     |
| country_etf:ewk           | Tiingo (Belgium country ETF)                  | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  0 |               13.5 |               6 |                nan     |
| country_etf:ewl           | Tiingo (Switzerland country ETF)              | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  0 |               11.8 |               0 |                nan     |
| country_etf:ewm           | Tiingo (Malaysia country ETF)                 | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  3 |               19   |               1 |                nan     |
| country_etf:ewn           | Tiingo (Netherlands country ETF)              | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  0 |               14.4 |               0 |                nan     |
| country_etf:ewo           | Tiingo (Austria country ETF)                  | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  3 |               16.4 |               6 |                nan     |
| country_etf:ewp           | Tiingo (Spain country ETF)                    | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  1 |               16.3 |               0 |                nan     |
| country_etf:ewq           | Tiingo (France country ETF)                   | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  0 |               13.1 |               0 |                nan     |
| country_etf:ews           | Tiingo (Singapore country ETF)                | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  3 |               17.9 |               1 |                nan     |
| country_etf:ewu           | Tiingo (UK country ETF)                       | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  1 |               17.1 |               2 |                nan     |
| country_etf:eww           | Tiingo (Mexico country ETF)                   | price  |                      0 | 1996-04-01 | 2026-12-08 |   7722 |                        3.56 |                  5 |               21.5 |               0 |                nan     |
| country_etf:ewy           | Tiingo (Korea country ETF)                    | price  |                      0 | 2000-05-12 | 2026-12-08 |   6683 |                        3.61 |                  6 |               22.4 |               0 |                nan     |
| country_etf:ewt           | Tiingo (Taiwan country ETF)                   | price  |                      0 | 2000-06-23 | 2026-12-08 |   6654 |                        3.61 |                  1 |               18   |               0 |                nan     |
| country_etf:ewz           | Tiingo (Brazil country ETF)                   | price  |                      0 | 2000-07-14 | 2026-12-08 |   6640 |                        3.6  |                 12 |               25.6 |               0 |                nan     |
| country_etf:eza           | Tiingo (South Africa country ETF)             | price  |                      0 | 2003-02-07 | 2026-12-08 |   5997 |                        3.55 |                  3 |               22.9 |               1 |                nan     |
| country_etf:fxi           | Tiingo (China country ETF)                    | price  |                      0 | 2004-10-08 | 2026-12-08 |   5577 |                        3.56 |                  4 |               21.2 |               0 |                nan     |
| country_etf:ech           | Tiingo (Chile country ETF)                    | price  |                      0 | 2007-11-20 | 2026-12-08 |   4792 |                        3.6  |                  2 |               15.7 |               0 |                nan     |
| country_etf:tur           | Tiingo (Turkey country ETF)                   | price  |                      0 | 2008-03-28 | 2026-12-08 |   4705 |                        3.55 |                  4 |               21.2 |               0 |                nan     |
| country_etf:eis           | Tiingo (Israel country ETF)                   | price  |                      0 | 2008-03-28 | 2026-12-08 |   4705 |                        3.55 |                  1 |               17.4 |               0 |                nan     |
| country_etf:thd           | Tiingo (Thailand country ETF)                 | price  |                      0 | 2008-04-01 | 2026-12-08 |   4703 |                        3.55 |                  2 |               17.2 |               0 |                nan     |
| country_etf:eido          | Tiingo (Indonesia country ETF)                | price  |                      0 | 2010-05-07 | 2026-12-08 |   4173 |                        3.58 |                  0 |               14.9 |               0 |                nan     |
| country_etf:epol          | Tiingo (Poland country ETF)                   | price  |                      0 | 2010-05-26 | 2026-12-08 |   4160 |                        3.59 |                  0 |               13.7 |               0 |                nan     |
| country_etf:enzl          | Tiingo (New Zealand country ETF)              | price  |                      0 | 2010-09-02 | 2026-12-08 |   4091 |                        3.61 |                  2 |               15.7 |               0 |                nan     |
| country_etf:argt          | Tiingo (Argentina country ETF)                | price  |                      0 | 2011-03-03 | 2026-12-08 |   3966 |                        3.6  |                  2 |               24.4 |               0 |                nan     |
| country_etf:enor          | Tiingo (Norway country ETF)                   | price  |                      0 | 2012-01-24 | 2026-12-08 |   3741 |                        3.61 |                  0 |               14.6 |               0 |                nan     |
| country_etf:eden          | Tiingo (Denmark country ETF)                  | price  |                      0 | 2012-01-26 | 2026-12-08 |   3739 |                        3.61 |                  0 |                8.6 |               1 |                nan     |
| country_etf:inda          | Tiingo (India country ETF)                    | price  |                      0 | 2012-02-03 | 2026-12-08 |   3733 |                        3.61 |                  1 |               15.4 |               0 |                nan     |
| country_etf:ksa           | Tiingo (Saudi Arabia country ETF)             | price  |                      0 | 2015-09-17 | 2026-12-08 |   2823 |                        3.62 |                  2 |               17.1 |               2 |                nan     |
| country_fund:fpbfx        | Tiingo (Pacific Basin fund (1986))            | price  |                      0 | 1986-09-30 | 2026-12-08 |  10125 |                        3.44 |                  1 |               16.5 |               1 |                nan     |
| country_fund:ficdx        | Tiingo (Canada fund (1990))                   | price  |                      0 | 1990-06-25 | 2026-12-08 |   9181 |                        3.48 |                  0 |               13.9 |               0 |                nan     |
| country_fund:femkx        | Tiingo (Emerging markets fund (1990))         | price  |                      0 | 1990-10-31 | 2026-12-08 |   9091 |                        3.49 |                  1 |               15.3 |               0 |                nan     |
| country_fund:fjpnx        | Tiingo (Japan fund (1992))                    | price  |                      0 | 1992-09-15 | 2026-12-08 |   8618 |                        3.5  |                  0 |               10.9 |               0 |                nan     |
| country_fund:fseax        | Tiingo (Emerging Asia fund (1993))            | price  |                      0 | 1993-04-19 | 2026-12-08 |   8469 |                        3.51 |                  0 |               12.4 |               0 |                nan     |
| country_fund:flatx        | Tiingo (Latin America fund (1993))            | price  |                      0 | 1993-04-19 | 2024-10-07 |   7925 |                        3.48 |                  5 |               23.2 |               1 |                nan     |
| country_fund:fnorx        | Tiingo (Nordic fund (1995))                   | price  |                      0 | 1995-11-02 | 2026-12-08 |   7825 |                        3.56 |                  0 |               14.1 |               0 |                nan     |
| country_fund:fhkcx        | Tiingo (China region fund (1996))             | price  |                      0 | 1996-03-29 | 2026-12-08 |   7723 |                        3.56 |                  0 |               14.3 |               0 |                nan     |
| global_sector:ixn         | Tiingo (Global technology)                    | price  |                      0 | 2001-11-26 | 2026-12-08 |   6299 |                        3.57 |                  0 |               14.2 |               1 |                nan     |
| global_sector:ixg         | Tiingo (Global financials)                    | price  |                      0 | 2001-11-26 | 2026-12-08 |   6299 |                        3.57 |                  0 |               14.4 |               2 |                nan     |
| global_sector:ixj         | Tiingo (Global health care)                   | price  |                      0 | 2001-11-26 | 2026-12-08 |   6299 |                        3.57 |                  0 |               11.6 |               0 |                nan     |
| global_sector:ixc         | Tiingo (Global energy)                        | price  |                      0 | 2001-11-16 | 2026-12-08 |   6303 |                        3.59 |                  3 |               19.5 |               0 |                nan     |
| global_sector:ixp         | Tiingo (Global telecom)                       | price  |                      0 | 2001-11-26 | 2026-12-08 |   6299 |                        3.57 |                  0 |               13.6 |               0 |                nan     |
| global_sector:mxi         | Tiingo (Global materials)                     | price  |                      0 | 2006-09-22 | 2026-12-08 |   5084 |                        3.58 |                  1 |               16.4 |               0 |                nan     |
| global_sector:exi         | Tiingo (Global industrials)                   | price  |                      0 | 2006-09-27 | 2026-12-08 |   5081 |                        3.59 |                  0 |               10.7 |               0 |                nan     |
| global_sector:kxi         | Tiingo (Global consumer staples)              | price  |                      0 | 2006-09-21 | 2026-12-08 |   5083 |                        3.62 |                  0 |                9.9 |               0 |                nan     |
| global_sector:rxi         | Tiingo (Global consumer discretionary)        | price  |                      0 | 2006-09-21 | 2026-12-08 |   5084 |                        3.6  |                  0 |               12.2 |               0 |                nan     |
| global_sector:jxi         | Tiingo (Global utilities)                     | price  |                      0 | 2006-09-22 | 2026-12-08 |   5084 |                        3.58 |                  1 |               15.7 |               0 |                nan     |
| stocks:n_liquid           | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-01-02 | 2026-12-07 |   7278 |                        3.56 |                nan |              nan   |             nan |               2397     |
| stocks:breadth_50d        | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-01-30 | 2026-12-07 |   7258 |                        3.57 |                nan |              nan   |             nan |                  0.882 |
| stocks:breadth_200d       | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-01-30 | 2026-12-07 |   7258 |                        3.57 |                nan |              nan   |             nan |                  0.403 |
| stocks:new_high_minus_low | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-01-30 | 2026-12-07 |   7258 |                        3.57 |                nan |              nan   |             nan |                  0.565 |
| stocks:advance_share      | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-02-02 | 2026-12-07 |   7256 |                        3.59 |                nan |              nan   |             nan |                  0.953 |
| stocks:dispersion         | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-02-02 | 2026-12-07 |   7256 |                        3.59 |                nan |              nan   |             nan |                  0.09  |
| stocks:ew_return          | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-02-02 | 2026-12-07 |   7256 |                        3.59 |                nan |              nan   |             nan |                  0.212 |
| stocks:median_20d         | Tiingo all US stocks (aggregate)              | level  |                      0 | 1998-02-02 | 2026-12-07 |   7256 |                        3.59 |                nan |              nan   |             nan |                  0.177 |
