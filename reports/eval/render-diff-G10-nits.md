# render_links diff, main versus PR (task G.10)

Base `a38f404` at `a38f4045b3`, PR checkout at `b255163193`. 11665 distinct replies x 4 chunk setups (`unrenderable`, `tests`, `no_url`, `no_chunks`). Replies: every string literal of `tests/common/test_links.py`, the #60 / #68 review cases, the generated property-test replies (content clauses x separators x lead-ins x the 9 mined phrases, plus content followed by more text).

| count | value |
|---|---|
| total | 46660 |
| unchanged | 46636 |
| empty_to_non_empty | 0 |
| non_empty_to_changed | 24 |
| anything_to_empty_with_content | 0 |
| anything_to_empty_lead_in_only | 0 |
| pr_empty_with_content | 4 |
| flags_or_linked_differ | 0 |

Anything-to-empty for a reply with content: **0**. PR renders empty for a reply with content: **4**. Flags or linked positions that differ: **0** (flags are unchanged by this PR).

`pr_empty_with_content` is the documented glued-token case only: a token glued to a placeholder (`Thanks!{{link:1}}`) is removed whole as `malformed_link` by design (same on main): `unrenderable`: `Thanks!{{link:1}}`, `tests`: `Thanks!{{link:1}}`, `no_url`: `Thanks!{{link:1}}`, `no_chunks`: `Thanks!{{link:1}}`.

## Every non-empty output that changes (24)

| setup | input | main | PR | note |
|---|---|---|---|---|
| unrenderable | `Review B1: ''https://x.com/{{link:1}}'' is one URL token; no ''}}'' survives.` | `Review B1 is one URL token; no ''}}'' survives.` | `Review B1: is one URL token; no ''}}'' survives.` | same words, spacing or punctuation only |
| unrenderable | `Status: {{link:2}} pending review.` | `Status pending review.` | `Status: pending review.` | same words, spacing or punctuation only |
| unrenderable | `Fees: {{link:2}} $25.` | `Fees $25.` | `Fees: $25.` | same words, spacing or punctuation only |
| unrenderable | `Your claim was approved: {{link:2}} check your email.` | `Your claim was approved check your email.` | `Your claim was approved: check your email.` | same words, spacing or punctuation only |
| unrenderable | `Visit us at: {{link:2}} Thanks` | `Visit us at: Thanks` | `Thanks` | drops lead-in words only (visit us at) |
| unrenderable | `Hi! Visit us at: {{link:2}}` | `Hi! Visit us` | `Hi!` | drops lead-in words only (visit us) |
| tests | `Review B1: ''https://x.com/{{link:1}}'' is one URL token; no ''}}'' survives.` | `Review B1 is one URL token; no ''}}'' survives.` | `Review B1: is one URL token; no ''}}'' survives.` | same words, spacing or punctuation only |
| tests | `Status: {{link:2}} pending review.` | `Status pending review.` | `Status: pending review.` | same words, spacing or punctuation only |
| tests | `Fees: {{link:2}} $25.` | `Fees $25.` | `Fees: $25.` | same words, spacing or punctuation only |
| tests | `Your claim was approved: {{link:2}} check your email.` | `Your claim was approved check your email.` | `Your claim was approved: check your email.` | same words, spacing or punctuation only |
| tests | `Visit us at: {{link:2}} Thanks` | `Visit us at: Thanks` | `Thanks` | drops lead-in words only (visit us at) |
| tests | `Hi! Visit us at: {{link:2}}` | `Hi! Visit us` | `Hi!` | drops lead-in words only (visit us) |
| no_url | `Review B1: ''https://x.com/{{link:1}}'' is one URL token; no ''}}'' survives.` | `Review B1 is one URL token; no ''}}'' survives.` | `Review B1: is one URL token; no ''}}'' survives.` | same words, spacing or punctuation only |
| no_url | `Status: {{link:2}} pending review.` | `Status pending review.` | `Status: pending review.` | same words, spacing or punctuation only |
| no_url | `Fees: {{link:2}} $25.` | `Fees $25.` | `Fees: $25.` | same words, spacing or punctuation only |
| no_url | `Your claim was approved: {{link:2}} check your email.` | `Your claim was approved check your email.` | `Your claim was approved: check your email.` | same words, spacing or punctuation only |
| no_url | `Visit us at: {{link:2}} Thanks` | `Visit us at: Thanks` | `Thanks` | drops lead-in words only (visit us at) |
| no_url | `Hi! Visit us at: {{link:2}}` | `Hi! Visit us` | `Hi!` | drops lead-in words only (visit us) |
| no_chunks | `Review B1: ''https://x.com/{{link:1}}'' is one URL token; no ''}}'' survives.` | `Review B1 is one URL token; no ''}}'' survives.` | `Review B1: is one URL token; no ''}}'' survives.` | same words, spacing or punctuation only |
| no_chunks | `Status: {{link:2}} pending review.` | `Status pending review.` | `Status: pending review.` | same words, spacing or punctuation only |
| no_chunks | `Fees: {{link:2}} $25.` | `Fees $25.` | `Fees: $25.` | same words, spacing or punctuation only |
| no_chunks | `Your claim was approved: {{link:2}} check your email.` | `Your claim was approved check your email.` | `Your claim was approved: check your email.` | same words, spacing or punctuation only |
| no_chunks | `Visit us at: {{link:2}} Thanks` | `Visit us at: Thanks` | `Thanks` | drops lead-in words only (visit us at) |
| no_chunks | `Hi! Visit us at: {{link:2}}` | `Hi! Visit us` | `Hi!` | drops lead-in words only (visit us) |

## Notes summary

- same words, spacing or punctuation only: 16
- drops lead-in words only: 8
