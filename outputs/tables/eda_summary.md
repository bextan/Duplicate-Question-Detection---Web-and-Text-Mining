# Exploratory statistics

## Dataset overview

| split   |   queries |   pairs |   unique candidate titles |   duplicate pairs |   duplicate rate |   candidates / query (mean) |   duplicates / query (mean) |   duplicates / query (max) |
|:--------|----------:|--------:|--------------------------:|------------------:|-----------------:|----------------------------:|----------------------------:|---------------------------:|
| train   |     17847 |  533738 |                    331562 |             20666 |           0.0387 |                       29.91 |                        1.16 |                          6 |
| val     |      2000 |   59784 |                     54785 |              2352 |           0.0393 |                       29.89 |                        1.18 |                          5 |
| test    |      2992 |   89470 |                     79806 |              3467 |           0.0388 |                       29.9  |                        1.16 |                          6 |

## Title lengths (test)

|       |   query (words) |   candidate (words) |   query (chars) |   candidate (chars) |
|:------|----------------:|--------------------:|----------------:|--------------------:|
| count |         2992    |            89470    |         2992    |            89470    |
| mean  |            8.5  |                7.25 |           53.16 |               44.48 |
| std   |            3.45 |                3.16 |           19.86 |               17.72 |
| min   |            1    |                1    |           13    |               10    |
| 25%   |            6    |                5    |           39    |               32    |
| 50%   |            8    |                7    |           50    |               42    |
| 75%   |           11    |                9    |           64    |               54    |
| max   |           26    |               29    |          149    |              150    |

## Inferred language per split

| language   |   train |   val |   test |
|:-----------|--------:|------:|-------:|
| java       |    6584 |   704 |    972 |
| javascript |    6382 |   735 |   1013 |
| python     |    4835 |   558 |   1003 |
| unknown    |      46 |     3 |      4 |

## Vocabulary

| split   |   tokens |   vocabulary size |   type/token ratio |   hapax legomena (freq=1) |   OOV rate vs train (tokens) |
|:--------|---------:|------------------:|-------------------:|--------------------------:|-----------------------------:|
| train   |  1840385 |             49636 |             0.027  |                     31734 |                     nan      |
| val     |   291184 |             14108 |             0.0485 |                      8325 |                       0.0153 |
| test    |   426091 |             18137 |             0.0426 |                     10889 |                       0.0145 |

## Lexical overlap (test)

| label         |   count |   mean |   std |   min |   25% |   50% |   75% |   max |   share with zero overlap |
|:--------------|--------:|-------:|------:|------:|------:|------:|------:|------:|--------------------------:|
| non-duplicate |   86003 |  0.254 | 0.147 |     0 | 0.143 | 0.222 | 0.333 |     1 |                     0.008 |
| duplicate     |    3467 |  0.4   | 0.207 |     0 | 0.25  | 0.375 | 0.5   |     1 |                     0.004 |

## Data quality: candidates with a title identical to the query

| split   |   identical-title pairs |   labelled duplicate |   labelled NON-duplicate |   queries affected |
|:--------|------------------------:|---------------------:|-------------------------:|-------------------:|
| train   |                     328 |                   98 |                      230 |                211 |
| val     |                      40 |                   15 |                       25 |                 32 |
| test    |                      47 |                   17 |                       30 |                 39 |