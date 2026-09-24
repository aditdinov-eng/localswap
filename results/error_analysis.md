# localswap error analysis — qwen2.5-3b (20 items)

## Per-field accuracy (lower = the exact-match blocker)
| Field | Accuracy | Correct | Wrong | Missed | Gold n |
|---|---|---|---|---|---|
| vendor | 0.74 | 14 | 4 | 1 | 19 |
| amount | 0.75 | 15 | 5 | 0 | 20 |
| category | 0.90 | 18 | 2 | 0 | 20 |
| date | 0.94 | 15 | 1 | 0 | 16 |
| currency | 1.00 | 20 | 0 | 0 | 20 |

Exact-match records: 9/20.
Field appears in a failing item this many times:
vendor=5, amount=5, date=1, category=2

## Sample mismatches on worst fields: vendor, amount

### vendor
- gold `Namecheap` vs pred `namecheap.com`  ← _Domain renewal namecheap.com 13.98 USD 2026-01-30_
- gold `GitHub` vs pred `GitHub Copilot`  ← _GitHub Copilot business seat - USD 19 - 2026/02/12_
- gold `Anthropic` vs pred ``  ← _Anthropic API usage $42.55 for the month, invoice dated 2026_
- gold `Google Workspace` vs pred `Google`  ← _Google Workspace 6 users x $6 = $36.00 billed 2026-02-28_
- gold `Mall Bali Galeria` vs pred `unknown`  ← _Parking at Mall Bali Galeria 15000 rupiah 2026-02-15_

### amount
- gold `1850000` vs pred `185000`  ← _Dinner with the team at Locavore, total 1.850.000 IDR, 22 Ja_
- gold `2499000` vs pred `249900`  ← _Bought a standing desk from IKEA Rp 2.499.000 on 07 Feb 2026_
- gold `36.00` vs pred `36`  ← _Google Workspace 6 users x $6 = $36.00 billed 2026-02-28_
- gold `8.40` vs pred `8.4`  ← _Upwork service fee GBP 8.40 on 2026-01-19_
- gold `55000` vs pred `55`  ← _Lunch at McDonald's Sunset Road 55rb_
