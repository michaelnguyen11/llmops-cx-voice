# Grounded pilot sample: build of record, 20 seeded examples per variant (G.9 refresh)

Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is the real human agent text, unchanged byte for byte, except that a grounded target gets one appended mined closing line with `{{link:n}}` for its main supporting chunk; Claude only labelled chunks (G.3). Targets carry no citation markers. A URL in the real reply is mapped to `{{link:n}}` when it matches a shown supporting chunk, otherwise the row is dropped (ADR-018 amendment 5, G.5).

> **PROVISIONAL prompt layout** `provisional-last-user-v2` (sha256 `b0c41c49e7344922...`): not OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).

## Run notes

- Refreshed 2026-12-11 (G.9) from the full build of record (MLflow run b556c2a05dd643e187cbcfc9a1d28964), replacing the 300-turn G.4 sample, which predated the dedup, the re-split and the link format. Template v2, no citation markers, closing {{link:n}} line on grounded targets.
- Unscored (--no-score), local, provisional; the grounded files are not Hub-freeze-checked. Option C re-split (ADR-018 amendment 4); planned split names (owner, revised): dev becomes test, train and eval keep their names; files keep the current names for now. The full report is grounded-pilot.md.

## Settings

| setting | value |
|---|---|
| template | `provisional-last-user-v2` sha256 `b0c41c49e7344922282e783962658172f921482b202f285f6aa08c12074f7aa8`, provisional True |
| retriever top_k (k per row) | 3 |
| not_covered MultiDoc2Dial min share (module constant) | 0.7 |
| max uses of one hold text per split (module constant) | 10 |
| identical small-talk exchanges kept per split | 3 |
| filler min chars / max target chars / max docs chars | 80 / 1000 / 8000 |
| max OPSD row chars (teacher_prompt + other message contents; OPSD only) | 12000 |
| student system sha256 | `e8e8ea4132f25e02...` |
| eval version | 2 |

## Rows by split and variant

| split | grounded | not_covered | small_talk |
|---|---|---|---|
| train | 12751 | 4247 | 3113 |
| dev | 706 | 235 | 235 |
| eval | 712 | 237 | 237 |
| **all** | 14169 | 4719 | 3585 |

Shares over all splits: grounded 63.0%, not_covered 21.0%, small_talk 16.0%.

Files:

| file | rows | by variant | sha256 |
|---|---|---|---|
| `grounded/eval/eval-grounded-v2.jsonl` | 1186 | {'abstain': 237, 'answer': 712, 'small_talk': 237} | `c9c8bd516ebb` |
| `grounded/opsd/voice.jsonl` | 20110 | {'grounded': 12750, 'not_covered': 4247, 'small_talk': 3113} | `55e08ee91fb7` |
| `grounded/sft/dev.jsonl` | 1176 | {'grounded': 706, 'not_covered': 235, 'small_talk': 235} | `20ecb9448def` |
| `grounded/sft/train.jsonl` | 20111 | {'grounded': 12751, 'not_covered': 4247, 'small_talk': 3113} | `88641aa62eae` |

## Planned vs realised

ADR-018 amendments 1 and 2: `grounded.variants` are targets relative to grounded rows: target(v) = round(w_v / w_grounded x grounded rows); small talk gets min(target, available). not_covered is at least 70% MultiDoc2Dial; when the MultiDoc2Dial turns that cannot be grounded are too few, grounded-eligible turns are converted (option (a), owner decision 2026-12-10: supports and partial chunks removed, ABCD hold target), the fewest that meet the target; grounded is trimmed only by them (`converted`: minus on grounded, plus on not_covered). `planned` = selected by the mix; `realised` = rows written (after hold-text and ABCD retrieval drops).

| split | variant | available | target | planned | realised | planned share | realised share | converted | shortfall |
|---|---|---|---|---|---|---|---|---|---|
| dev | grounded | 867 | 706 | 706 | 706 | 60.0% | 60.0% | -161 | 0 |
| dev | not_covered | 75 | 235 | 235 | 235 | 20.0% | 20.0% | 161 | 0 |
| dev | small_talk | 251 | 235 | 235 | 235 | 20.0% | 20.0% | 0 | 0 |
| eval | grounded | 864 | 712 | 712 | 712 | 60.0% | 60.0% | -152 | 0 |
| eval | not_covered | 85 | 237 | 237 | 237 | 20.0% | 20.0% | 152 | 0 |
| eval | small_talk | 248 | 237 | 237 | 237 | 20.0% | 20.0% | 0 | 0 |
| train | grounded | 15639 | 12751 | 12751 | 12751 | 63.4% | 63.4% | -2888 | 0 |
| train | not_covered | 1363 | 4250 | 4250 | 4247 | 21.1% | 21.1% | 2888 | 0 |
| train | small_talk | 3113 | 4250 | 3113 | 3113 | 15.5% | 15.5% | 0 | 1137 |

Converted grounded-eligible turns (option (a)): 3201 planned, 3201 written as not_covered rows; convertible turns (a not_covered twin exists) by split: {'dev': 663, 'eval': 644, 'train': 11899}. By domain (spread in proportion to grounded supply):

| split | domain | converted (planned) | converted (rows) |
|---|---|---|---|
| dev | dmv | 48 | 48 |
| dev | ssa | 39 | 39 |
| dev | studentaid | 29 | 29 |
| dev | va | 45 | 45 |
| eval | dmv | 43 | 43 |
| eval | ssa | 34 | 34 |
| eval | studentaid | 29 | 29 |
| eval | va | 46 | 46 |
| train | dmv | 807 | 807 |
| train | ssa | 669 | 669 |
| train | studentaid | 563 | 563 |
| train | va | 849 | 849 |

Convertible turns left out because earlier agent turns already cover at least 50% of the real reply's content words: {'dev': 84, 'eval': 90, 'train': 1484}. Within a domain, turns that keep a same-domain irrelevant chunk are converted first.

## Small-talk supply

Small-talk candidates (customer greeting / thanks / closing answered by an agent greeting / thanks / closing), all MultiDoc2Dial and ABCD conversations (no labels needed), by duplicate cap (identical exchanges kept per split), with and without the ABCD agent turns that de-macro flags as macros. Macro-flagged greetings and thanks are allowed as small-talk targets only (ADR-018 amendment 1). Chosen cap: **3**.

| split | raw | raw, no macro | cap 3 | cap 3, no macro | cap 10 | cap 10, no macro | cap 25 | cap 25, no macro |
|---|---|---|---|---|---|---|---|---|
| dev | 253 | 32 | 251 | 32 | 253 | 32 | 253 | 32 |
| eval | 251 | 46 | 248 | 46 | 251 | 46 | 251 | 46 |
| train | 3996 | 660 | 3113 | 636 | 3657 | 644 | 3924 | 659 |

ABCD small-talk candidates whose target is macro-flagged (lost to `abcd.macro_target` before amendment 1), by split and origin: {'dev': {'abcd': 221}, 'eval': {'abcd': 205}, 'train': {'abcd': 3336}}.

## Domain x variant

Domain = MultiDoc2Dial domain of the conversation (`dmv`, `ssa`, `studentaid`, `va`) or `abcd`. ABCD-native `not_covered` rows show MultiDoc2Dial chunks retrieved for a retail message: **assumed irrelevant** (government docs vs a retail question), not labelled.

| domain (all splits) | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 784 | 3579 |
| dmv | 3976 | 1144 | 2 |
| ssa | 3285 | 888 | 0 |
| studentaid | 2749 | 734 | 4 |
| va | 4159 | 1169 | 0 |

dev:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 37 | 233 |
| dmv | 211 | 56 | 0 |
| ssa | 171 | 46 | 0 |
| studentaid | 125 | 39 | 2 |
| va | 199 | 57 | 0 |

eval:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 46 | 237 |
| dmv | 200 | 54 | 0 |
| ssa | 162 | 42 | 0 |
| studentaid | 136 | 39 | 0 |
| va | 214 | 56 | 0 |

train:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 701 | 3109 |
| dmv | 3565 | 1034 | 2 |
| ssa | 2952 | 800 | 0 |
| studentaid | 2488 | 656 | 2 |
| va | 3746 | 1056 | 0 |

## Drops by reason

Per turn, first failing rule. `md2d.*`: MultiDoc2Dial turns that are no candidate at all (`no_label`: the label stage did not cover the turn; `label_failed`: sent but no usable verdict; `history_not_user`: another agent turn comes right before). `grounded.*` / `not_covered.*`: why a labelled turn is no candidate of that variant (one turn can count in both). `abcd.*`: ABCD hold / small-talk turns that are no target under the plain rules (macro, short, hard flag, unscored, low score). `*.ratio_trim`: surplus not_covered / small-talk candidates over their target (grounded is trimmed only by option (a) conversion); `small_talk.duplicate`: identical exchanges over the cap; `*.opsd_too_long`: OPSD prompt rows over the OPSD length guard (the SFT row stays).

| reason | turns |
|---|---|
| abcd.macro_target | 248 |
| grounded.bracket_marker | 194 |
| grounded.no_factual_claims | 5371 |
| grounded.no_supports | 953 |
| grounded.opsd_too_long | 1 |
| grounded.unsupported_claims | 566 |
| grounded.url_not_in_context | 98 |
| md2d.history_not_user | 1885 |
| md2d.label_failed | 9 |
| not_covered.abcd_no_retrieval | 3 |
| not_covered.abcd_not_a_request | 898 |
| not_covered.nc_not_a_request | 2617 |
| not_covered.no_factual_claims | 5372 |
| not_covered.no_supports | 965 |
| not_covered.ratio_trim | 2 |
| small_talk.duplicate | 888 |
| small_talk.ratio_trim | 27 |

Chunks taken out of rows that are still built (not drops): irrelevant chunks of an article that holds a gold / supports / partial section; `dup_text.*`: chunks with the same (casefolded, whitespace-collapsed) text as a shown chunk, dropped in assembly (`label_disagreements`: copies with different labels, the stronger is used).

| filter | count |
|---|---|
| dup_text.chunks | 7730 |
| dup_text.label_disagreements | 13 |
| dup_text.turns | 6857 |
| not_covered.irrelevant_same_doc.chunks | 886 |
| not_covered.irrelevant_same_doc.turns | 808 |

## Domain-shortcut checks

| check | value |
|---|---|
| not_covered from MultiDoc2Dial (supports + partial removed) | 3935 (83.4%) |
| not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks) | 784 (16.6%) |
| MultiDoc2Dial not_covered with in-domain chunks (labelled irrelevant, from an article other than every gold / supports / partial one) | 3643 (92.6%) |
| MultiDoc2Dial not_covered with cross-domain fillers (no such in-domain chunk) | 292 (7.4%) |
| converted rows with cross-domain fillers only (compare with grounded below) | 0 (0.0%) |
| grounded rows topped up with cross-domain fillers (< distractors.min labelled irrelevant) | 6292 (44.4%) |
| grounded rows whose supports chunk is a gold section the retriever did NOT return | 10384 (73.3%) |
| small_talk from MultiDoc2Dial / ABCD | 6 / 3579 |
| shown chunks containing a bracketed number (MultiDoc2Dial span-id artifact) | 2323 |

Chunks per row (a count that differs by variant would be a shortcut):

| variant | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| grounded | 0 | 0 | 10236 | 3671 | 238 | 24 |
| not_covered | 0 | 1451 | 1947 | 1321 | 0 | 0 |
| small_talk | 3585 | 0 | 0 | 0 | 0 | 0 |

## Hold-text reuse (MultiDoc2Dial not_covered targets)

Pool: real ABCD agent turns of the same split with hold / check / escalate phrasing, 3-20 words, no question, digits, URL, retail / account nouns or names, and a target under the plain rules (not a macro, not hard-flagged, scored >= min_score when scored). Pick: seeded hash of the row id into the sorted distinct texts, next text when one is used 10 times.

Distinct texts in the pool by split: {'dev': 74, 'eval': 84, 'train': 1335}. Rows: 3935; distinct texts used: 1334.

| uses of one text | texts |
|---|---|
| 1 | 266 |
| 2 | 355 |
| 3 | 285 |
| 4 | 207 |
| 5 | 126 |
| 6 | 48 |
| 7 | 28 |
| 8 | 13 |
| 9 | 4 |
| 11 | 2 |

Most used:

| text | uses |
|---|---|
| `'ok, one moment'` | 11 |
| `'Let me check the system.'` | 11 |
| `'Sure, one moment'` | 9 |
| `"Okay I'd be more than happy to look into that for you give me just one moment."` | 9 |
| `'Okay, I still should be able to change it, let me check.'` | 9 |
| `'Got it. Give me a second.'` | 9 |
| `'Okay, let me look into the status here...'` | 8 |
| `'Thanks, one moment'` | 8 |
| `'I am still trying to pull up your information. Please wait a moment.'` | 8 |
| `'Yes, one moment please.'` | 8 |
| `'Thanks, one moment please.'` | 8 |
| `'Sure thing let me see what information I can find for you.'` | 8 |
| `'I can certainly answer that for you. Please give me a moment to look up that information.'` | 8 |
| `'let me check what our system says'` | 8 |
| `'Oh I see. Ok. One moment please.'` | 8 |

## Links and supporting chunks (ADR-018 amendment 5)

No citation markers and no raw URLs in targets: the model links a linkable chunk (a url, or a MultiDoc2Dial page) with `{{link:n}}`, rendered to the url at serving. Target building (G.5): a URL of the real reply that matches a shown supporting chunk becomes `{{link:n}}`, any other URL drops the row, and a reply with no link gets one mined closing line when its main supporting chunk is linkable. The prompt never shows a url, only `link="yes"` on linkable documents. A reply with a bracketed number such as `[25]` (a MultiDoc2Dial span-id artifact) is dropped (`grounded.bracket_marker`), so the model does not learn to write citation-like markers.

|  | value |
|---|---|
| chunks shown (summed over rows) | 41865 |
| of which with a url | 0 |
| of which linkable | 41865 |
| of which not linkable | 0 |
| chunks by link source | {'source_page': 41865} |
| targets with a URL, by variant | {'grounded': 0, 'not_covered': 0, 'small_talk': 0} |
| URLs mapped to `{{link:n}}` (rule 1) | 0 |
| closing lines appended (rule 3) | 14169 |
| appended, by phrase | {'For more info, check out: {{link:n}}': 1533, 'For more information, please visit {{link:n}}': 1597, "Here's more info: {{link:n}}": 1470, "Here's the link: {{link:n}}": 1581, 'More info here: {{link:n}}': 1610, 'Take a look here: {{link:n}}': 1534, 'We have more info about this here: {{link:n}}': 1676, 'You can check here: {{link:n}}': 1582, 'You can read more here: {{link:n}}': 1586} |
| rows whose main chunk is not linkable | 0 |
| rows dropped: `link_line_not_identical` | 0 |
| rows dropped: `link_malformed` | 0 |
| rows dropped: `too_many_links` | 0 |
| rows dropped: `url_not_in_context` | 98 |
| rows dropped: `url_not_supporting` | 0 |
| grounded rows by supporting chunks shown (split: {n: rows}) | {'dev': {'1': 648, '2': 49, '3': 8, '4': 1}, 'eval': {'1': 642, '2': 62, '3': 8}, 'train': {'1': 11527, '2': 1021, '3': 180, '4': 23}} |

## min_grounded_share

Measured on supply (ADR-018 amendment 1, spec 3.4) over the labelled splits among train and dev (train + dev; label splits ['train', 'dev', 'eval']), re-checked after option (a): grounded candidates 16506 minus converted = 13457 / eligible MultiDoc2Dial agent turns 23346 = **0.5764** vs `min_grounded_share` 0.2: ok.

Projected for a full label run (grounded candidates / LABELLED eligible turns 23338): **0.5766**. Grounded rows written: 13457. Eligible turns by split: {'dev': 1216, 'eval': 1215, 'train': 22130}; labelled: {'dev': 1216, 'eval': 1214, 'train': 22122}.

Reading of spec 3.4 (owner decision): 'a customer message precedes' means the message directly before the agent turn (only those turns can become rows); eval items are not training rows; dev counts only once it is labelled (`--label-splits`).

## Examples

Up to 20 seeded picks per variant (seed 1) from the train SFT rows (dev and eval rows when train has none). Shown as trained: the last user message (documents block + customer text) and the target; the system message is the shared student prompt (spec 2.6) and earlier turns are left out here.

### grounded (20)

**`multidoc2dial:6d31d2671e6ebed0ae9ae186530fe6bf#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Debt-to-Earnings (D/E) Rate Data
On April 25 , 2018, program appeal status information was updated to reflect decisions made to date ; some appeals remain subject to review and, consequently, no decisions have been made. Appeals classified as abandoned represent those instances in which a school submitted a notice of intent to appeal but did not subsequently submit required information by the deadline. Appeals classified as approved are instances in which the schools met the requirements for the U.S. Department of Education to grant the program appeals. As of April 25 , 2018 , no appeals that have been reviewed have been denied. On the spreadsheet , a single asterisk * indicates that the information presented in the field has changed from what was presented prior to the April 25 , 2018, update. A double asterisk * * indicates that the program rates were recalculated after the final rates were issued to correct for errors in the data reported to the NSLDS database. Glossary of Terms used in the D / E data spreadsheet Download the Debt to Earnings data spreadsheet
</document>

<document id="2" link="yes">
Title: Data Management
The following resources provide information for Data Management at Federal Student Aid on current and planned data management initiatives. Data Migration Roadmap Data Model Standards and Guidelines Data Standardization Policies and Procedures
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Is there glossary of terms used in the data spreadsheet?
```

Target:

```text
Yes, there is a glossary of terms used in the D/E data spreadsheet.
You can read more here: {{link:1}}
```

**`multidoc2dial:cdb7d21d42a35c81b58a1f0472148b71#8`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Become a diesel emissions inspection station
The inspection station must purchase a DMV - approved smokemeter find a vendor. A station can conduct an emissions inspection on a diesel - powered vehicle if the station is licensed to conduct a safety inspection for that specific type of vehicle. To prove that an approved smokemeter was purchased , the station must send a photocopy of the invoice to this address
</document>

<document id="2" link="yes">
Title: The process for Board hearings has changed
If you're appealing a VA decision under the new process , keep reading below to learn how to request and prepare for a hearing. You'll follow the new process if you're : Appealing a VA decision you received on or after February 19 , 2019 Participating in the Rapid Appeals Modernization Program Opting into the new process using VA Form 10182
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I would like to know what I need to have or buy to become a Diesel Emissions Inspection Station?
```

Target:

```text
You would need to purchase a smokemeter that is approved by the DMV.
You can check here: {{link:1}}
```

**`multidoc2dial:e5ef681e37f1d983b8a03b7399b45278#10`** (grounded; 3 chunks; 8 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Point Reduction
Points may be reduced only once in any 18-month period. The DMV point system and insurance company " point " systems are separate and not related. Point reduction on your driving record does not affect points assigned by your insurance company for violations and accidents.
</document>

<document id="2" link="yes">
Title: What effect does point reduction have on my license and driving record?
The DMV point system and your insurance company s " point " systems are separate and not related. Point reduction on your driving record does not affect points assigned by your insurance company for violations and accidents.
</document>

<document id="3" link="yes">
Title: Points are not assigned for the following violations
any bicycle violation any pedestrian violation any parking violation any violation related to unregistered, unlicensed or uninsured operation any violation related to motor vehicle inspection, vehicle weights or dimensions or vehicle equipment other than inadequate service brakes any violation related to a business or the sale of goods established in the Vehicle and Traffic Law or any local law a violation related to the improper use of High Occupancy Vehicle Lanes in Suffolk County, between exits 49 and 57 of the Long Island Expressway any other violation not resulting from the operation of a motor vehicle
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

When are points not assigned in the NYS Driver Point System?
```

Target:

```text
Instances where points are not assigned are associated with violations relating to bicycles, pedestrians or parking
Here's more info: {{link:3}}
```

**`multidoc2dial:d8cb248feb3d7c1bcd9129fa6c24d880#10`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What are personalized plates?
Personalized plates are standard series plates that have a combination of numbers and letters that you select, for an additional fee in addition to your regular vehicle registration fee.
</document>

<document id="2" link="yes">
Title: Students with criminal convictions have limited eligibility for federal student aid.
Try This Resource Federal Student Aid Eligibility for Students Confined in Adult Correctional or Juvenile Justice Facilities Provides information for incarcerated individuals on federal student aid eligibility.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

What is considered a personalized plate?
```

Target:

```text
Personalized plates are standard series plates that have a combination of numbers and letters that you select.
Here's the link: {{link:1}}
```

**`multidoc2dial:9eb105eb22455d2b1f8f94ed51010299#12`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</document>

<document id="2" link="yes">
Title: How do I know which life insurance program I m eligible for?
Different programs cover Veterans VGLI, service members SGLI, and family members FSGLI. You may also be able to get short - term financial coverage through TSGLI to help you recover from a traumatic severe injury. And if you re disabled because of an injury or illness caused or made worse by your active service , you may be able to get coverage through S - DVI to continue your life insurance beyond 2 years after you leave the military.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

am i eligible for that program?
```

Target:

```text
if you re disabled because of an injury or illness caused or made worse by your active service
You can check here: {{link:2}}
```

**`multidoc2dial:ed73b6fff1b8e49148402f5e721d339f#9`** (grounded; 3 chunks; 8 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Family member benefits
Learn about the benefits you may qualify for as a spouse, dependent, or survivor. And find out what you're eligible for as a family member caring for a Veteran with disabilities.
</document>

<document id="2" link="yes">
Title: Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</document>

<document id="3" link="yes">
Title: Veterans Affairs
Veterans Affairs
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Can my wife enjoy the benefits?
```

Target:

```text
Yes, definitely.
Take a look here: {{link:1}}
```

**`multidoc2dial:c2bd1f2cb45e2b3dd1c3dc41f14ddc28#10`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: APPEALS
New Driver Probation You are on license probation for six months after you pass a road test. If you are found guilty of committing any two moving violations during your probation period , your license will be suspended for 60 days. It will also be suspended for 60 days if you are found guilty of committing a single, more serious violation during the probation period, including speeding, tailgating, unauthorized racing or reckless driving. For violations committed on or after November 1 , 2014 - If you are found guilty of committing a texting / cell phone violation during the probation period , your license will be suspended for 120 days. For texting / cell phone violations committed between July 1 , 2013 and October 31 , 2014, your probationary license will be suspended for 60 days.
</document>

<document id="2" link="yes">
Title: ATTEND YOUR HEARING
You do not have to testify but you may if you wish. You cannot be found guilty just because you do not testify.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Yeah, i filed one some months ago.
In fact, i'm waiting the resolution of it. What will happen if i'm found guilty in that appeal?
```

Target:

```text
If you are found guilty you'll have your license suspended for 60 days. Besides, you can be suspended if you are found guilty for a more serious violation like racing or tailgating.
For more info, check out: {{link:1}}
```

**`multidoc2dial:effdf41021ef8f3b1b3d0453bc75c72d#10`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Do I still have to pay a penalty if I don t have health insurance?
Note: If you didn t have coverage or an exemption in 2018 , you may still have to pay a fee when you file your 2018 taxes in April 2019. Go to HealthCare.gov to learn more about exemptions
</document>

<document id="2" link="yes">
Title: Department of Veterans Affairs (VA) Education Benefits
Department of Veterans Affairs (VA) Education Benefits
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

ok thanks
```

Target:

```text
you may still have to pay a fee when you file your 2018 taxes in April 2019
Here's the link: {{link:1}}
```

**`multidoc2dial:59fc506e085623a290c715eb69795ec2#13`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: How can I submit a complaint about how my college or career school is administering my financial aid?
Your college or career school not the U.S. Department of Education will distribute your financial aid. If you have questions about why your aid hasn t been paid out yet, or why it wasn t the amount you expected , contact your school.
</document>

<document id="2" link="yes">
Title: If I m incarcerated, can I get federal student aid?
If I m incarcerated, can I get federal student aid?
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Is it right to say I'm dealing with school when it comes to financial assistance, or is it managed by the federal government?
```

Target:

```text
Your college or career school not the U.S. Department of Education will distribute your financial aid.
For more information, please visit {{link:1}}
```

**`multidoc2dial:fa90cabd6f8b561806d599e1b821be4f#6`** (grounded; 3 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What original documents do I need?
You : We also must see proof of your identity. An acceptable document must be current not expired and show your name, identifying information date of birth or age and preferably a recent photograph. For example , as proof of identity Social Security must see your : U.S. driver's license ; State - issued non - driver identification card ; or U.S. passport.
</document>

<document id="2" link="yes">
Title: What original documents do I need?
We can accept only certain documents as proof of identity. For example , as proof of identity Social Security must see : U.S. driver's license ; State - issued non - driver identification card ; or U.S. passport.
</document>

<document id="3" link="yes">
Title: Endorsement and restriction changes
If the vehicle used for your skills test has : An automatic transmission , and this is your first road test in a commercial motor vehicle CMV , you will be given an E restriction. No form of airbrakes , and this is your first road test in a CMV , you will be given an L restriction.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

and for me, what documents can I use as proof of identity?
```

Target:

```text
You could use a state-issued non-driver ID card or a U.S. driver's license.
Here's more info: {{link:2}}
```

**`multidoc2dial:c8722d663fbe7f5c251d5cc1d4cdc8c1#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Follow us
Veterans Benefits Administration Facebook Veterans Benefits Administration Instagram Veterans Benefits Administration Linkedin Veterans Benefits Administration Twitter Veterans Benefits Administration YouTube
</document>

<document id="2" link="yes">
Title: 2. Is your condition "severe"?
Your condition must significantly limit your ability to do basic work such as lifting, standing, walking, sitting, and remembering for at least 12 months. If it does not , we will find that you are not disabled.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I see. May I ask another question? for Determination of Disability. What would qualify as a serious medical condition?
```

Target:

```text
A condition is considered severe if it limits your ability to do basic-work related activities.
We have more info about this here: {{link:2}}
```

**`multidoc2dial:d571c1e92fabd1deaaf0a2d0f823ec88#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Applying for Cancellation or Discharge
Application for cancellation or discharge of a Perkins Loan must be made to the school that made the loan or to the school s Perkins Loan servicer. The school or its servicer can provide forms and instructions specific to your type of cancellation or discharge.
</document>

<document id="2" link="yes">
Title: Federal Student Aid IT Standards
Federal Student Aid IT Standards
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

can I apply for a cancellation anywhere they do business?
```

Target:

```text
The application for the cancellation of a Perkins Loan must be made to the school that made the loan or to the school’s Perkins Loan servicer.
Here's the link: {{link:1}}
```

**`multidoc2dial:d23fb1022004a6a5cdc17688356eef86#16`** (grounded; 3 chunks; 14 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: More GI Bill benefits and information
Yellow Ribbon ProgramFind out if your school participates in the Yellow Ribbon Program, which can help pay tuition costs that the Post-9/11 GI Bill doesn t cover.
</document>

<document id="2" link="yes">
Title: Monthly Payments for Consolidation Loans
If you have a Direct Consolidation Loan or FFEL Consolidation Loan , the length of your repayment period will depend on the amount of your total education loan indebtedness. This total education loan indebtedness includes the amount of your consolidation loan and your other student loan debt. Other student loan debt includes any federal student loans that are not included in the consolidation loan, as well as private education loans that are not eligible for consolidation. The maximum amount of other student loan debt that may be considered in determining your repayment period may not exceed the loan amount you are consolidating.
</document>

<document id="3" link="yes">
Title: Monthly Payments for Consolidation Loans
If you have a Direct Consolidation Loan or FFEL Consolidation Loan , the length of your repayment period will depend on the amount of your total education loan indebtedness. This total education loan indebtedness includes the amount of your consolidation loan and your other student loan debt. Other student loan debt includes any federal student loans that are not included in the consolidation loan, as well as private education loans that are not eligible for consolidation.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

How will my payments differ with a FFEL Consolidation Loan?
```

Target:

```text
In this case, the length of your repayment period would be determined by the amount of your total education loan debt. This includes your consolidation loan and any other student loan debt.
You can read more here: {{link:3}}
```

**`multidoc2dial:5526bd3517efba312bd08fff10787851#1`** (grounded; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What is the Driver Violation Point System and how does it work?
The Driver Violation Point System gives the New York State DMV a way to identify and take action against high risk drivers. The DMV assigns points for certain traffic violations. If you get 11 points in an 18-month period , your driver license may be suspended. 1 However , the point system is not the only way to lose your license see Suspensions and Revocations [1].
</document>

<document id="2" link="yes">
Title: Benefits For Your Spouse
Even if you have never worked under Social Security , you may be able to get spouse s retirement benefits if you are at least 62 years of age and your spouse is receiving retirement or disability benefits. You can also qualify for Medicare at age 65.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

How can I get spouse SS benefits?
```

Target:

```text
you may be able to get spouse retirement benefits if you are at least 62 years old and your spouse is receiving benefits.
We have more info about this here: {{link:2}}
```

**`multidoc2dial:d9b2e2a81d68883680bdc6267ea03b8c#13`** (grounded; 3 chunks; 12 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What if I defaulted on my student loan but now I want to get more federal student aid?
What if I defaulted on my student loan but now I want to get more federal student aid?
</document>

<document id="2" link="yes">
Title: How do I get a federal student loan?
To get a federal loan , you must first complete the Free Application for Federal Student Aid FAFSA form. Learn more about applying for aid.
</document>

<document id="3" link="yes">
Title: PSLF Process
Alert! If you don t periodically submit the Employment Certification Form , then at the time you apply for forgiveness , you will be required to submit an Employment Certification Form for each employer where you worked while making the required 120 qualifying monthly payments.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Okay. Now, about where will i get form for application . Are there any alerts I should be aware of that are important
```

Target:

```text
Yes, if you don't periodically submit the Employment Certification Form at the time you apply for forgiveness you will be required to submit a form for each empolyer worked.
For more information, please visit {{link:3}}
```

**`multidoc2dial:bc05dbf1bad2ae92de8f4ad772356950#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Can I get disability benefits from VA?
You may be able to get disability benefits if one of the situations below describes your experience.
</document>

<document id="2" link="yes">
Title: Department of Veterans Affairs (VA) Education Benefits
Department of Veterans Affairs (VA) Education Benefits
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I see. May I ask another question. for disability compensation. Can I get disability benefits from VA?
```

Target:

```text
You may be able to get disability benefits if one of the situations below describes your experience
Here's more info: {{link:1}}
```

**`multidoc2dial:29bf2b1f4309d8fadb458364e90313cd#11`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What happens if I do not respond to my TVB ticket after I receive a suspension notice?
Note: Some convictions can cause the suspension or the revocation of your driver license. For more information , see Suspensions and Revocations [4] or read the DMV brochure Suppose Your License Were Taken Away [5].
</document>

<document id="2" link="yes">
Title: Pre-need eligibility for burial in a VA cemetery
You can apply to find out in advance if you can be buried in a VA national cemetery. This is called a pre - need determination of eligibility and it can help make the burial planning process easier for your family members in their time of need. Follow the steps below to apply.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I'm also curious about what happens if I don't react to my TVB ticket after receiving a suspension notice; where can I find out more?
```

Target:

```text
For more information, see Suspensions and Revocations or read the DMV brochure Suppose your license was taken from you
For more info, check out: {{link:1}}
```

**`multidoc2dial:0598353e5a89cf20d9315234b2c536a2#3`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Upload evidence to support your disability claim
If you ve filed a claim for disability compensation , you can continue uploading more evidence for up to one year to support your claim. Evidence may include supporting documents like medical test results, doctor s reports, and other records. Upload your evidence online now.
</document>

<document id="2" link="yes">
Title: Department of Veterans Affairs (VA) Education Benefits
Department of Veterans Affairs (VA) Education Benefits
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

yes I have.
```

Target:

```text
You can upload evidence for up to one year on your claim, such as medical test results, doctor reports and other records.
Take a look here: {{link:1}}
```

**`multidoc2dial:626eb5bc9aca1c2cefc72c245cbba779#15`** (grounded; 2 chunks; 14 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: You will not get your new title at the DMV
You will not get your new title at the DMV
</document>

<document id="2" link="yes">
Title: Creating a MyDMV account[1]
You must have your New York State driver license , permit or non - driver ID 1 your Social Security Number SSN the ZIP code currently on your New York State driver license, permit or non - driver ID record 2
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

if I still have problems what will I need to get a new account?
```

Target:

```text
You will need your New York State driver license to start, plus a few other documents
You can read more here: {{link:2}}
```

**`multidoc2dial:6c044ce4cac224ddefe8f791f77ee1b6#7`** (grounded; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: How do I get a federal student loan?
To get a federal loan , you must first complete the Free Application for Federal Student Aid FAFSA form. Learn more about applying for aid.
</document>

<document id="2" link="yes">
Title: What if I defaulted on my student loan but now I want to get more federal student aid?
What if I defaulted on my student loan but now I want to get more federal student aid?
</document>

<document id="3" link="yes">
Title: Try Loan Simulator
Loan Simulator is a new tool to help you make decisions about your student loans. Use it to find a repayment plan that meets your needs and goals or to decide whether to consolidate.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

and what is loan simulator?
```

Target:

```text
Loan Simulator is a new tool to help you make decisions about your student loans. Use it to find a payment plan that meets your needs and goals or to decide if you want to consolidate it.
Here's the link: {{link:3}}
```

### not_covered (20)

**`multidoc2dial:1278d865c5653a1d6aaa9d240bfa49f7#5`** (not_covered; 1 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:9549#7`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What else should I know about the exam?
What else should I know about the exam?
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

What else do I need to know?
```

Target:

```text
Thank you, let me see here.
```

**`abcd:6849#10`** (not_covered; 3 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What is included in the cost of college?
What is included in the cost of college?
</document>

<document id="2" link="yes">
Title: What is included in the cost of college?
College costs include more than tuition and room and board. Here are common costs :
</document>

<document id="3" link="yes">
Title: What is included in the cost of college?
Make sure colleges and career schools give you a clear statement of their tuition and fees.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

is shipping cost included in the displayed cost
```

Target:

```text
Got it, one moment.
I'm still looking, bear with me.
```

**`multidoc2dial:1f428251fab34bf3e12980d806489cd3#7`** (not_covered; 1 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:8227#8`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Does Social Security pay death benefits?
If there is no surviving spouse , the payment is made to a child who is eligible for benefits on the deceased s record in the month of death.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Should I apply for medicare if I start my benefits?
OK thank you. I would also like to find out about my spouse's benefits. What if my surviving spouse remarries?
```

Target:

```text
Give me a moment to check our system
```

**`abcd:145#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Hi
Hi
</document>

<document id="2" link="yes">
Title: 10. If I downgrade my license to a non-commercial class, am I eligible for a refund?
10. If I downgrade my license to a non-commercial class, am I eligible for a refund?
</document>

<document id="3" link="yes">
Title: Wondering how the amount of your federal student aid is determined?
Wondering how the amount of your federal student aid is determined?
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Hi, I recently was trying to obtain a refund, and I was wondering where I am in this process?
```

Target:

```text
Sure give me just one second.
```

**`abcd:8681#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Are you a student? A parent? An adult thinking about going back to school? Want to know how to prepare for college or career school?
Are you a student? A parent? An adult thinking about going back to school? Want to know how to prepare for college or career school?
</document>

<document id="2" link="yes">
Title: What should I do if I m having trouble paying my mortgage?
If you re late with a mortgage payment, or think you might be late with your next payment , contact your loan servicer right away. The sooner you contact them , the sooner they can help you find a solution.
</document>

<document id="3" link="yes">
Title: Are you a student? A parent? An adult thinking about going back to school? Want to know how to prepare for college or career school?
We ve provided checklists with the steps you can take to help your or your child s chances of getting into and being able to afford the school of your choice.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I want to know what happens if I am late on a subscription payment because I am thinking of buying stuff.
```

Target:

```text
Okay
Give me one moment to look into that
```

**`multidoc2dial:9c68ebfedc6655aed5adfc427bacb9e2#6`** (not_covered; 1 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:1878#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What does VA consider to be a traumatic event?
We consider any of these to be a traumatic event : You suffered a serious injury, personal or sexual trauma, or sexual violation , or You were threatened with injury, sexual assault, or death
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Military Sexual Trauma is something else to consider. Is there any way the VA can assist me?
```

Target:

```text
I'm sorry, letme look into that for you.
```

**`abcd:7800#8`** (not_covered; 3 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Didn't find what you were looking for?
Didn't find what you were looking for?
</document>

<document id="2" link="yes">
Title: Didn't find what you're looking for?
Didn't find what you're looking for?
</document>

<document id="3" link="yes">
Title: Didn't find what you were looking for?
Bill of sale
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

im looking at the picture and discription but cant seem to find out if you can detach the hood
```

Target:

```text
Of course, one moment.
```

**`multidoc2dial:baefaef7819ddd10db1c0ddba79e9477#12`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:3174#21`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Veterans Affairs
Veterans Affairs
</document>

<document id="2" link="yes">
Title: Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

In case is needed, is possible to speak with any coach in person?
```

Target:

```text
Sure
One moment
```

**`multidoc2dial:ad05bffb495d0ebed68f79df07e29021#7`** (not_covered; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:6862#9`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What happens if my TPD discharge request is denied?
If we determine that you don t qualify for a TPD discharge , Nelnet will notify you of the reason for the denial of your discharge application ; explain that you may ask us to reevaluate your discharge application if you provide new information that supports your eligibility for discharge within 12 months of the date you are notified that your discharge application has been denied ; explain that if you don t request reevaluation of your discharge application within 12 months of the date you re notified that your discharge application has been denied, and you still want us to reevaluate your eligibility, you must submit a new TPD discharge application with new information about your disabling condition that was not provided with your prior discharge application ; explain that you re again responsible for repaying your loans, and that your loan holder will notify you when your first payment is due ; and explain that if you applied for a discharge of a TEACH Grant service obligation, you re again responsible for meeting the terms and conditions of the service obligation.
</document>

<document id="2" link="yes">
Title: Does VA verify the information I provide?
After 75 days , we ll assume the information from the IRS and the SSA is correct. We ll send you a letter to explain the changes in your eligibility or copay status. We ll also explain how you can appeal our decision.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

explain me first
```

Target:

```text
Okay, I still should be able to change it, let me check.
```

**`multidoc2dial:f295cc96d40f3f7828f3af3e6848309f#1`** (not_covered; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:9923#3`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</document>

<document id="2" link="yes">
Title: Veterans Affairs
Veterans Affairs
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

can you give me more information and resources on professional and labor assistance
```

Target:

```text
OK. Let me see if I can help. One moment.
```

**`abcd:643#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: By express or overnight mail
By express or overnight mail
</document>

<document id="2" link="yes">
Title: I Want to Simulate Borrowing More Money
Coming Soon
</document>

<document id="3" link="yes">
Title: At an office and upgrade to an Enhanced or REAL ID
At an office and upgrade to an Enhanced or REAL ID
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Hello, I would like to upgrade to overnight shipping for my order because I want it as soon as possible.
Can you do that?
```

Target:

```text
Let me look into that.
```

**`abcd:1364#8`** (not_covered; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Questions about adding or removing certain kinds of dependents
Then select Update Dependents. Go to eBenefits
</document>

<document id="2" link="yes">
Title: Questions about adding or removing certain kinds of dependents
Questions about adding or removing certain kinds of dependents
</document>

<document id="3" link="yes">
Title: Where can dealers find information about filing or removing a lien?
Where can dealers find information about filing or removing a lien?
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

oh... i'm sorry... i'm such a ditz..
my friend wanted me to ask about this jaket..
the calvin klein puffer for $74
do you know how one would go about removing a stain?
```

Target:

```text
just one moment
```

**`multidoc2dial:f3b86b615d0080057c07d9e35a7baa49#8`** (not_covered; 1 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:9940#4`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Student loan forbearance allows you to temporarily stop making payments.
Student loan forbearance allows you to temporarily stop making payments.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I'd like to inquire about what would happen to my loan if I stop making payments while my deferment application is pending?
```

Target:

```text
One moment. I'll get that information for you.
```

**`multidoc2dial:7e07e8d835f39e10c0d1c363c2fce3d9#1`** (not_covered; 1 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:9401#10`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Social Security Credits
You must earn at least 40 Social Security credits to qualify for Social Security benefits. You earn Social Security credits when you work and pay Social Security taxes.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Can I still earn money and receive benefits at the same time?
```

Target:

```text
thanks you, let me check our system
```

**`multidoc2dial:5c11d0c2e2183855c3e088d75babe358#7`** (not_covered; 1 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:3525#4`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: For purposes of applying for federal student aid, what s the difference between a dependent student and an independent student?
Read the definitions, find out who has to provide parent information on the FAFSA form, and learn what to do if you aren t in contact with your parents.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

That's interesting. I've read that schools used to run surveys to figure out the rate of FAFSA completion, but they don't do that anymore. How is it done nowadays?
```

Target:

```text
Yes, one moment please.
```

**`multidoc2dial:cf0330cb85734687156895f727197275#6`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:8622#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: What federal student aid can I receive for my degree at an international school?
What federal student aid can I receive for my degree at an international school?
</document>

<document id="2" link="yes">
Title: What additional steps must I take to receive my loan?
If your financial aid package includes federal student loans , your school will tell you how to accept the loan.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Can you tell me if you can receive forgiveness from various entities such as teachers and public services?
```

Target:

```text
OK. Let me see what I can do. One moment.
```

**`multidoc2dial:5acc9979eda48975022743c261561fe3#17`** (not_covered; 2 chunks; 14 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:5286#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Veterans Affairs
Veterans Affairs
</document>

<document id="2" link="yes">
Title: Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

I'd also like to inquire about getting medical care. What number should I dial or where should I go?
```

Target:

```text
Oh, I'm sorry to hear that. Let me see what I can find out for you
```

**`multidoc2dial:c71e019f519a3f11455b1218f972efe2#1`** (not_covered; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 2; removed ids 4; target = ABCD hold turn `abcd:1506#14`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Entry of Addresses for DMV Records
When you submit a mailing address change online, and you do not have a residence address on file with the DMV , you are required to enter a residence address. Your residence address cannot be a post office box.
</document>

<document id="2" link="yes">
Title: VA nursing homes, assisted living, and home health care
As a Veteran , you may be able to get assisted living, residential live - in, or home health care through VA . Find out how to access these long - term care services.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Hello, can you advise me on the mechanisms to pay your federal student loan without falling into default?
```

Target:

```text
Thank you, one second while I enter it into the system.
```

**`abcd:5131#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Step 1
We start by putting your disability ratings in order, from highest to lowest percentage.
</document>

<document id="2" link="yes">
Title: We re working to give more family caregivers access to this program
As part of the VA MISSION Act , we re working to give more family caregivers access to this program so we can support them as they care for Veterans of all eras. We re in the process of putting in place the technology we need to support this expanded access. Then , the expansion will happen in 2 phases.
</document>

<document id="3" link="yes">
Title: After approval
After approval
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Does this shirt shrink after putting in the dryer?
```

Target:

```text
Let me check for you.
```

**`multidoc2dial:c5329d45b4be24e829b048a093f296bf#5`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:1425#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
<document id="1" link="yes">
Title: Benefits For Your Children
To receive benefits , the child must be unmarried and be : under age 18 ; or 18 - 19 years old and a full - time student no higher than grade 12 ; or 18 or older and have a disability that started before age 22.
</document>

<document id="2" link="yes">
Title: FAFSA Completion by High School and Public School District
Files ending in 18 year olds use the previous age assumption that applicants be no older than 18. All other files use the current assumption that applicants be no older than 19.
</document>
</documents>
Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.

Do I also need to be 18 or older?
```

Target:

```text
I'm going to write up a report about the slow loading speeds.
Give me one moment.
```

### small_talk (20)

**`abcd:6117#12`** (small_talk; 0 chunks; 6 earlier turns not shown)

Last user message:

```text
Cool, thanks!
```

Target:

```text
No problem. Is there anything else I can help you with?
```

**`abcd:8515#20`** (small_talk; 0 chunks; 13 earlier turns not shown)

Last user message:

```text
No, I think that was everything. Thanks for your help
```

Target:

```text
Have a great day!
```

**`abcd:7200#14`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
ok great thank you!
```

Target:

```text
Is there anything else I can help you with?
```

**`abcd:5473#2`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
Hello
```

Target:

```text
Hello, how may I help?
```

**`abcd:3138#18`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
No, that is all, thank you!
```

Target:

```text
No problem have a nice day
```

**`abcd:9751#26`** (small_talk; 0 chunks; 20 earlier turns not shown)

Last user message:

```text
No, that is all
```

Target:

```text
Have a good day.
```

**`abcd:7964#16`** (small_talk; 0 chunks; 10 earlier turns not shown)

Last user message:

```text
That is all. Thanks.
```

Target:

```text
You're welcome, have a nice day!
```

**`abcd:684#10`** (small_talk; 0 chunks; 6 earlier turns not shown)

Last user message:

```text
Great. Thank you so much.
```

Target:

```text
Is there anything else I can do for you?
```

**`abcd:9079#12`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
ok great thanks
```

Target:

```text
Is there anything else I can help with today?
```

**`abcd:2659#1`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
Hi
```

Target:

```text
how may i help you
```

**`abcd:4619#10`** (small_talk; 0 chunks; 5 earlier turns not shown)

Last user message:

```text
That is all! Thanks
```

Target:

```text
have a great day
```

**`abcd:4567#28`** (small_talk; 0 chunks; 20 earlier turns not shown)

Last user message:

```text
Okay
```

Target:

```text
Is there anything else today?
```

**`abcd:8248#13`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
that's it thanks
```

Target:

```text
You're welcome, enjoy the rest of your day.
```

**`abcd:2454#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
thats all
thanks
```

Target:

```text
You're welcome. Enjoy the rest of your evening!
```

**`abcd:9183#17`** (small_talk; 0 chunks; 13 earlier turns not shown)

Last user message:

```text
No, thanks again
```

Target:

```text
Have a nice day!
```

**`abcd:9201#18`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
That is all thanks
```

Target:

```text
Have a good day!
```

**`abcd:4535#16`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
thanks
```

Target:

```text
Have a good day.
```

**`abcd:6151#18`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
That's all for today. Thanks for your help.
```

Target:

```text
Have a great day.
```

**`abcd:9050#11`** (small_talk; 0 chunks; 6 earlier turns not shown)

Last user message:

```text
That is all. Thanks!
```

Target:

```text
You're welcome, have a nice day.
```

**`abcd:460#1`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
Hi
```

Target:

```text
Hello, can I help you with anything today?
```

## Train/serve gap (read before trusting any number here)

- **k**: rows show k = 3 retrieved chunks (plus 1-2 distractors on grounded rows); production `/search/mop` returns the top 20 chunks of up to 1,024 tokens each (~20k tokens), and the agentic mode merges per-source sub-agents, so what the answering model sees in production is unknown (ADR-018 open item).
- **Layout**: `provisional-last-user-v2` is PROVISIONAL (docs in the last user message, one `<document>` per chunk: title, url when present, content; no number or date). OSCAR's real layout is not known; a change re-renders the rows (raw chunks are kept), never relabels them.
- **Supports beyond top-k**: 10384 of 14169 grounded rows (73.3%) show a gold section the retriever did not return (kept by owner decision: a grounded row has a supporting chunk by construction). MultiDoc2Dial BM25 recall@3 is ~0.20; production shows only what retrieval returns, so the pilot over-represents 'the answer is in the docs'.
- **Retriever**: MultiDoc2Dial BM25 over gov-services sections, not DevHub; chunk lengths and titles differ from production chunks.

## Open items

- **doc_id overlap train vs dev/eval** (gold articles of MultiDoc2Dial dialogues per split): articles by split {'dev': 240, 'eval': 250, 'train': 451}; dev articles also in train 240 (100.0%), eval articles also in train 250 (100.0%). Splits are by conversation, not by article, so eval measures new conversations over SEEN documents, not unseen documents.
- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + rag team).
- **Labels for dev and eval** (waiting on the owner): `--label-splits` (default `train`) is the code path; this sample labels train only, so MultiDoc2Dial dev/eval turns are skipped (`no_label`) and a full build without eval labels skips (never freezes) an empty grounded eval file.
- **not_covered chunks** (owner decision): an abstain row shows only chunks labelled `irrelevant` from an article (doc_id) other than every gold section's and every supports / partial chunk's (G.3 labels are about the reply, so a same-article chunk could still answer the question), else cross-domain fillers; customer turns that are no question or request are not used (`not_covered.nc_not_a_request`).
- **Links in the pilot**: MultiDoc2Dial chunks have no url but are linkable (real public pages, ADR-018 amendment 5), so grounded targets carry `{{link:n}}` (G.5); offline they cannot be rendered to a real URL (`link_no_url`). A raw URL the model writes fails the eval hard limit `raw_url`; a malformed, unresolved or not-linkable placeholder fails `bad_link`.
- **Lineage of MultiDoc2Dial not_covered rows** (owner decision): `source` stays `multidoc2dial` (the prompt), `license` is the SPDX expression `Apache-2.0 AND MIT` (the target is an ABCD hold turn); the ABCD turn id is in `grounded/manifest.json` `hold_sources` and in the examples above.
