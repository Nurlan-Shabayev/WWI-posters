# Evaluation

Posters read: 199. Labels come from the Library of Congress catalogue, so a field is only scored where the catalogue has a usable value.

| Field | Gemini | Posters scored |
|---|---|---|
| Year, exact | 76% | 46 |
| Year, within 1 | 98% | 46 |
| Year found at all | 23% | 199 |
| Language | 98% | 111 |
| Country | 86% | 180 |
| Artist | 47% | 78 |
| Kind of poster | 88% | 85 |

Model calls: 303 (10 answered from the cache). Tokens: 348,048 in, 142,090 out.
Reading one poster takes about 2,040 tokens and 22.5 s.

Kind of poster, catalogue (rows) vs Gemini (columns):

| catalogue_type   |   food_conservation |   public_notice |   recruitment |   relief_charity |   war_bonds |
|:-----------------|--------------------:|----------------:|--------------:|-----------------:|------------:|
| recruitment      |                   0 |               1 |            67 |                0 |           0 |
| relief_charity   |                   0 |               3 |             0 |                1 |           0 |
| war_bonds        |                   0 |               0 |             0 |                0 |           7 |
| war_work         |                   4 |               1 |             0 |                1 |           0 |
