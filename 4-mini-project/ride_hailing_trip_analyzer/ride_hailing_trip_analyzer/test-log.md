# Test Log

Environment: Python + pandas unit tests. Run `pytest -q` to reproduce.

| # | Test input / scenario | Expected result | Result |
|---|---|---|---|
| 1 | Valid CSV with required columns | Validation passes | PASS |
| 2 | Missing `fare` column | Clear validation error | PASS |
| 3 | Empty DataFrame | Empty-file error | PASS |
| 4 | Zero-distance trip | Excluded and counted | PASS |
| 5 | Fare/km above 3× median | Excluded and counted | PASS |
| 6 | Ordinary trip | Included in aggregates | PASS |
| 7 | Cancelled trip with a fare | Retained; cancellation counted | PASS |
| 8 | Trip crosses midnight | Hour derived from its own start timestamp | PASS |
| 9 | Missing rating | Excluded from rating-share denominator | PASS |
| 10 | Case/space variation in cancellation value | Recognized as cancelled | PASS |
| 11 | Invalid timestamp | Not included in analysis | PASS |
| 12 | All trips excluded | Empty clean result handled | PASS |

Prompt improvement/re-test: Baseline prompt asked for an operations brief. The revised prompt explicitly requires use of computed tables only, no invented metrics, and a limitations section. This is a prompt-design change; its effect on factual quality must be manually reviewed with a configured Groq API key before claiming an observed improvement.
