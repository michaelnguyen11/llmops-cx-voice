# Grounded pilot sample: variants (task G.4)

Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is real human agent text; Claude only labelled chunks (G.3) and chose where `[n]` markers go in grounded train/dev targets (G.5, section Citations).

> **PROVISIONAL prompt layout** `provisional-last-user-v0` (sha256 `014c28c37862ac12...`): not OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).

## Run notes

- Indicative only: 300 labelled MultiDoc2Dial train turns (G.3 stratified sample, seed 42) of 24,561 eligible train turns; dev/eval are not labelled (--label-splits train), so they have no grounded rows and their targets are 0.
- Input: labels read from judge store judge-e16652f726ba8e14 through a cache-only judge (no label calls: all 300 hits, 0 failures). ABCD: the cached full plain build's de-macro stage (no scores). Script: scratchpad run_sample_v4.py.
- Citations NOT in this refresh: the cite stage (201 grounded train rows, --cite-limit 300) stopped on the Claude subscription usage limit (resets 1am Asia/Ho_Chi_Minh); finished verdicts are saved in cite store judge-1718b65845d24cb1 and the same command resumes. The previous round cited 169/169 rows (0 dropped, 211/230 sentences = 91.7%). This report is the same build with --no-cite (cite.mode none).
- not_covered shortfall (56 of 67): only 8 MultiDoc2Dial turns cannot be grounded rows (grounded-eligible turns are never moved), and ABCD-native rows are limited to 3/7 of them by the 70% MultiDoc2Dial rule (705 ABCD candidates unused). Owner decision: move grounded-eligible turns up to the target, or relax the 70% rule.
- Architect review fixes (ADR-018 amendment 1): grounded never trimmed; min_grounded_share on supply over the labelled splits (train): 201/24,561 = 0.008 measured, 0.739 projected (201/272 labelled eligible turns); macro-flagged greetings/thanks allowed as small_talk targets (cap 3 kept: projected full-build small talk ~14% of rows); MAX_DOCS_CHARS 8000; OPSD guard 12,000 chars (sample OPSD rows: median 2,217, p99 5,395, max 10,575 chars; none dropped).
- CPU only: variants stage ~2 s; whole script 53 s wall (incl. BM25 retrieve rebuild), peak RSS 0.63 GB.

## Settings

| setting | value |
|---|---|
| template | `provisional-last-user-v0` sha256 `014c28c37862ac126edb53ab7d5567425b72a7254330d021c805b857576234c9`, provisional True |
| retriever top_k (k per row) | 3 |
| not_covered MultiDoc2Dial min share (module constant) | 0.7 |
| max uses of one hold text per split (module constant) | 10 |
| identical small-talk exchanges kept per split | 3 |
| filler min chars / max target chars / max docs chars | 80 / 1000 / 8000 |
| max OPSD row chars (teacher_prompt + other message contents; OPSD only) | 12000 |
| student system sha256 | `e8e8ea4132f25e02...` |
| eval version | 1 |

## Rows by split and variant

| split | grounded | not_covered | small_talk |
|---|---|---|---|
| train | 201 | 11 | 67 |
| dev | 0 | 0 | 0 |
| eval | 0 | 0 | 0 |
| **all** | 201 | 11 | 67 |

Shares over all splits: grounded 72.0%, not_covered 3.9%, small_talk 24.0%.

Files:

| file | rows | by variant | sha256 |
|---|---|---|---|
| `grounded/eval/eval-grounded-v1.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/opsd/voice.jsonl` | 279 | {'grounded': 201, 'not_covered': 11, 'small_talk': 67} | `c635f92f4691` |
| `grounded/sft/dev.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/sft/train.jsonl` | 279 | {'grounded': 201, 'not_covered': 11, 'small_talk': 67} | `90ac0f3495a3` |

## Planned vs realised

ADR-018 amendment 1: `grounded.variants` are targets relative to grounded. Every grounded candidate is kept; target(v) = round(w_v / w_grounded x grounded); each other variant gets min(target, available). `planned` = selected by the mix; `realised` = rows written (after hold-text, ABCD retrieval and citation drops). A shortfall is a scarce variant, not a trimmed grounded set.

| split | variant | available | target | planned | realised | planned share | realised share | shortfall |
|---|---|---|---|---|---|---|---|---|
| dev | grounded | 0 | 0 | 0 | 0 | n/a | n/a | 0 |
| dev | not_covered | 38 | 0 | 0 | 0 | n/a | n/a | 0 |
| dev | small_talk | 249 | 0 | 0 | 0 | n/a | n/a | 0 |
| eval | grounded | 0 | 0 | 0 | 0 | n/a | n/a | 0 |
| eval | not_covered | 46 | 0 | 0 | 0 | n/a | n/a | 0 |
| eval | small_talk | 250 | 0 | 0 | 0 | n/a | n/a | 0 |
| train | grounded | 201 | 201 | 201 | 201 | 72.0% | 72.0% | 0 |
| train | not_covered | 713 | 67 | 11 | 11 | 3.9% | 3.9% | 56 |
| train | small_talk | 3113 | 67 | 67 | 67 | 24.0% | 24.0% | 0 |

## Small-talk supply

Small-talk candidates (customer greeting / thanks / closing answered by an agent greeting / thanks / closing), all MultiDoc2Dial and ABCD conversations (no labels needed), by duplicate cap (identical exchanges kept per split), with and without the ABCD agent turns that de-macro flags as macros. Macro-flagged greetings and thanks are allowed as small-talk targets only (ADR-018 amendment 1). Chosen cap: **3**.

| split | raw | raw, no macro | cap 3 | cap 3, no macro | cap 10 | cap 10, no macro | cap 25 | cap 25, no macro |
|---|---|---|---|---|---|---|---|---|
| dev | 251 | 30 | 249 | 30 | 251 | 30 | 251 | 30 |
| eval | 254 | 49 | 250 | 49 | 254 | 49 | 254 | 49 |
| train | 3998 | 662 | 3113 | 636 | 3657 | 644 | 3924 | 659 |

ABCD small-talk candidates whose target is macro-flagged (lost to `abcd.macro_target` before amendment 1), by split and origin: {'dev': {'abcd': 221}, 'eval': {'abcd': 205}, 'train': {'abcd': 3336}}.

## Domain x variant

Domain = MultiDoc2Dial domain of the conversation (`dmv`, `ssa`, `studentaid`, `va`) or `abcd`. ABCD-native `not_covered` rows show MultiDoc2Dial chunks retrieved for a retail message: **assumed irrelevant** (government docs vs a retail question), not labelled.

| domain (all splits) | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 3 | 63 |
| dmv | 53 | 4 | 2 |
| ssa | 50 | 1 | 0 |
| studentaid | 40 | 1 | 2 |
| va | 58 | 2 | 0 |

train:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 3 | 63 |
| dmv | 53 | 4 | 2 |
| ssa | 50 | 1 | 0 |
| studentaid | 40 | 1 | 2 |
| va | 58 | 2 | 0 |

## Drops by reason

Per turn, first failing rule. `md2d.*`: MultiDoc2Dial turns that are no candidate at all (`no_label`: the label stage did not cover the turn; `label_failed`: sent but no usable verdict; `history_not_user`: another agent turn comes right before). `grounded.*` / `not_covered.*`: why a labelled turn is no candidate of that variant (one turn can count in both). `abcd.*`: ABCD hold / small-talk turns that are no target under the plain rules (macro, short, hard flag, unscored, low score). `*.ratio_trim`: surplus not_covered / small-talk candidates over their target (grounded is never trimmed); `small_talk.duplicate`: identical exchanges over the cap; `*.opsd_too_long`: OPSD prompt rows over the OPSD length guard (the SFT row stays).

| reason | turns |
|---|---|
| abcd.macro_target | 248 |
| grounded.has_url | 1 |
| grounded.no_factual_claims | 57 |
| grounded.no_supports | 5 |
| grounded.unsupported_claims | 8 |
| md2d.history_not_user | 2069 |
| md2d.no_label | 26928 |
| not_covered.abcd_not_a_request | 898 |
| not_covered.nc_not_a_request | 31 |
| not_covered.no_factual_claims | 57 |
| not_covered.no_supports | 5 |
| not_covered.ratio_trim | 786 |
| small_talk.duplicate | 891 |
| small_talk.ratio_trim | 3545 |

Chunks taken out of rows that are still built (not drops): irrelevant chunks of an article that holds a gold / supports / partial section.

| filter | count |
|---|---|
| not_covered.irrelevant_same_doc.chunks | 15 |
| not_covered.irrelevant_same_doc.turns | 14 |

## Domain-shortcut checks

| check | value |
|---|---|
| not_covered from MultiDoc2Dial (supports + partial removed) | 8 (72.7%) |
| not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks) | 3 (27.3%) |
| MultiDoc2Dial not_covered with in-domain chunks (labelled irrelevant, from an article other than every gold / supports / partial one) | 6 (75.0%) |
| MultiDoc2Dial not_covered with cross-domain fillers (no such in-domain chunk) | 2 (25.0%) |
| grounded rows topped up with cross-domain fillers (< distractors.min labelled irrelevant) | 73 (36.3%) |
| grounded rows whose supports chunk is a gold section the retriever did NOT return | 155 (77.1%) |
| small_talk from MultiDoc2Dial / ABCD | 4 / 63 |
| shown chunks containing a literal `[n]` in their content | 27 |

Chunks per row (a count that differs by variant would be a shortcut):

| variant | 0 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| grounded | 0 | 143 | 48 | 7 | 3 |
| not_covered | 0 | 6 | 5 | 0 | 0 |
| small_talk | 67 | 0 | 0 | 0 | 0 |

## Hold-text reuse (MultiDoc2Dial not_covered targets)

Pool: real ABCD agent turns of the same split with hold / check / escalate phrasing, 3-20 words, no question, digits, URL, `[n]`, retail / account nouns or names, and a target under the plain rules (not a macro, not hard-flagged, scored >= min_score when scored). Pick: seeded hash of the row id into the sorted distinct texts, next text when one is used 10 times.

Distinct texts in the pool by split: {'dev': 74, 'eval': 84, 'train': 1335}. Rows: 8; distinct texts used: 8.

| uses of one text | texts |
|---|---|
| 1 | 8 |

Most used:

| text | uses |
|---|---|
| `'Okay, let me see here.'` | 1 |
| `'Sure! Let me pull up that information for you. One moment.'` | 1 |
| `'Just a moment I will get that for you'` | 1 |
| `'Sure thing. Let me find that information for you.'` | 1 |
| `'I am sorry about that, let me check it for you, just a second.'` | 1 |
| `'I will check the system to see if this is an issue on our end'` | 1 |
| `'Okay, give me a second.'` | 1 |
| `'certainly\nhold on just a moment'` | 1 |

## Citations (G.5)

Grounded SFT train/dev targets get `[n]` markers from the G.5 citation stage, run after the final chunk shuffle (every kept row is checked with `cite.assert_matches` against its `rag_context`). Claude picks which sentence cites which `supports` chunk; code inserts the markers, so stripping them gives the real reply back. Eval references and OPSD prompts are not cited. Dropped rows are left out of the files.

|  | value |
|---|---|
| judge | None None (CLI None), spec `None` |
| limit / cite_all | None / None |
| grounded train/dev rows / sent / cited / not sent | None / 0 / 0 / 0 |
| dropped by reason | none |
| markers per kept row (markers: rows) | None |
| sentences cited (kept rows) | 0 / 0 (0.0%) |
| wall seconds, thinking tokens | None, None |

## min_grounded_share

Measured on supply (ADR-018 amendment 1, spec 3.4) over the labelled splits among train and dev (train; label splits ['train']): grounded candidates 201 / eligible MultiDoc2Dial agent turns 24561 = **0.0082** vs `min_grounded_share` 0.2: UNDER the threshold (a full build refuses; a pilot warns).

Projected for a full label run (grounded candidates / LABELLED eligible turns 272): **0.7390**. Grounded rows written: 201 (supply minus citation drops). Eligible turns by split: {'dev': 1354, 'eval': 1285, 'train': 24561}; labelled: {'train': 272}.

Reading of spec 3.4 (owner decision): 'a customer message precedes' means the message directly before the agent turn (only those turns can become rows); eval items are not training rows; dev counts only once it is labelled (`--label-splits`).

## Examples

Up to 20 seeded picks per variant (seed 1) from the train SFT rows (dev and eval rows when train has none). Shown as trained: the last user message (documents block + customer text) and the target; the system message is the shared student prompt (spec 2.6) and earlier turns are left out here.

### grounded (20)

**`multidoc2dial:7489ed95cc34d818e3879caed2c4215a#13`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Transferring ownership of a deceased individual's vehicle
Use this checklist to help you transfer the ownership when the vehicle owner is deceased PDF [2] MV-843.

[2] Transfer ownership
Transfer ownership
</documents>

Where do I place my registration sticker?
I would also like to ask, how can I process the transfer of ownership of a vehicle of someone who has already died?
```

Target:

```text
Use this checklist to help you transfer the ownership when the vehicle owner is deceased PDF MV-843
```

**`multidoc2dial:c846c65100975d21407f583467e497ad#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] I need more information about the types of repayment plans available.
Learn more about Repayment Plans. When You Must Begin Payments The Grace Period Making Payments Having Your Student Loan Forgiven

[2] What if I m a service member who hasn t yet received a service-connected disability rating?
What if I m a service member who hasn t yet received a service-connected disability rating?
</documents>

I'd also want to find out Having Student Loan Forgiven ? Can you give me some more information about the types of repayment plans available?
```

Target:

```text
Actually, besides for paying off your loan, there is also a possibility of having your student loan forgiven as well.
```

**`multidoc2dial:e05cf7943455b5ec9898265ab1ef34d3#1`** (grounded; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Drivers from other states
Drivers from other states

[2] Online Manual Orders
Most DMV manuals are available online through the DMV Publications [11] page. This includes the Online Driver's Manual and Study Guide with quizzes [12].
</documents>

We need drivers manuals
```

Target:

```text
Okay, most DMV manuals are available online through the DMV Publications page. You can get the Online Driver's Manual and Study Guide with quizzes.
```

**`multidoc2dial:d11b9fb52ee340d4abedb77161f4672e#15`** (grounded; 3 chunks; 14 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] You must renew at a DMV office if you
You must renew at a DMV office if you

[2] You MUST bring to the office the following original or certified proof documents:
The application process also requires the DMV to take a new photo.

[3] Conditional and restricted use licenses#3
You must apply for a conditional or restricted use license in person at a DMV office. You can do this at most, but not all, Motor Vehicles offices. Contact your nearest office [1] to find out where you can apply.
</documents>

The whole process must be done at the office?
```

Target:

```text
Yes. You can do this at most, but not all, motor vehicles office. You need to contact your nearest office to find out where you can apply.
```

**`multidoc2dial:a60690cc6f8b7f977cdedbf9031f3354#8`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Points are not assigned for the following violations
any bicycle violation any pedestrian violation any parking violation any violation related to unregistered, unlicensed or uninsured operation any violation related to motor vehicle inspection, vehicle weights or dimensions or vehicle equipment other than inadequate service brakes any violation related to a business or the sale of goods established in the Vehicle and Traffic Law or any local law a violation related to the improper use of High Occupancy Vehicle Lanes in Suffolk County, between exits 49 and 57 of the Long Island Expressway any other violation not resulting from the operation of a motor vehicle

[2] How do I receive the point reduction?
The PIRP course sponsor will notify the DMV within 10 weeks after you complete the course. DMV will then reduce the active points on your driving record by up to 4 points.
</documents>

Is there an infraction that I can commit that does not deserve points?
```

Target:

```text
Yes... bicycle violations, pedestrian violations and parking violations.
```

**`multidoc2dial:eae39edd57fe4ebfa20edb08e60d8e40#11`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] College Preparation YouTube Playlist
What is the Most Surprising Thing About College?

[2] Choosing a School
You have a variety of college options, from two - year community and junior colleges, to four - year colleges and universities, to technical, vocational, and trade schools. Get tips on things to consider when you re choosing a school, and use our free college search tool to find a school that matches your interests, career goals, and financial situation.
</documents>

the safest thing is that it meets the required standards since I read most of these but what are the terms that I can choose when deciding for a college school?
```

Target:

```text
You can choose between a two-year community and junior colleges or a four-year college and university.
```

**`multidoc2dial:c16dca7ff0acf706d9221d693df98585#1`** (grounded; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Surety Bond
If you do not have your Surety Bond , do not submit an application with DMV yet!

[2] Veterans Group Life Insurance (VGLI)
With Veterans Group Life Insurance VGLI , you may be able to keep your life insurance coverage after you leave the military for as long as you continue to pay the premiums. Find out if you qualify for VGLI and how to manage your coverage.
</documents>

How Group Life Insurance for Veterans (VGLI) works
```

Target:

```text
With Veterans Group Life Insurance VGLI , you may be able to keep your life insurance coverage after you leave the military for as long as you continue to pay the premiums .s Find out if you qualify for VGLI and how to manage your coverage
```

**`multidoc2dial:ed6707e5b0ec2346f9eb87159486ed46#1`** (grounded; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] How much will my service member pay for dependent coverage?
Nothing. We provide dependent coverage at no cost until the child is 18 years old, or sometimes longer if the child meets one of the requirements listed below.

[2] How much will my service member pay for spousal coverage and how do the premium payments work?
How much will my service member pay for spousal coverage and how do the premium payments work?

[3] How much coverage can I get with Family Servicemembers Group Life Insurance?
Up to a maximum of $100,000 of coverage for you as a spouse , not to exceed your service member s SGLI coverage , and $10,000 for each dependent child. Dependent children get free coverage.
</documents>

Hi, how you doing. Look, i was searching for information about insurance for family members. Could you tell me how much will my service member pay for dependent coverage?
```

Target:

```text
That would be nothing. We take care of that until the child is 18 years old, or more if meet some requirements.
```

**`multidoc2dial:633fa02965234e23694be7e48d92de46#8`** (grounded; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] Apply
Fill out the Decision Review Request: Board Appeal VA Form 10182. Download VA Form 10182 PDF

[2] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

[3] Veterans Affairs
Veterans Affairs
</documents>

How can I apply in the first place?
```

Target:

```text
You need to fill the Form VA 10182 or Decision Review Request.
```

**`multidoc2dial:f3a3d012a38ef06e3b4800c4b12890b7#7`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] If I have been granted Deferred Action for Childhood Arrivals (DACA), am I eligible for federal student aid?
If I have been granted Deferred Action for Childhood Arrivals (DACA), am I eligible for federal student aid?

[2] What is a Direct PLUS Loan Application for Graduate/Professional Students?
BEFORE YOU CONTINUE: If you have placed a security freeze on your credit file , you must lift or remove the freeze at each credit bureau before you continue. Your application will not be processed if you have a security freeze.
</documents>

My application process has been stalled, why is this?
```

Target:

```text
It might be because of the following: If you have placed a security freeze on your credit file, you must lift or remove the freeze at each credit bureau before you continue. Your application will not be processed if you have a security freeze. .
```

**`multidoc2dial:c507399e828655645217c25b929ad1d8#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

[2] How do I talk to someone right now?
You can also : Call 911. Go to the nearest emergency room. Go directly to your nearest VA medical center. It doesn't matter what your discharge status is or if you're enrolled in VA health care. Find your nearest VA medical center
</documents>

I just remember to ask about PTSD . what if I ever get into a moment when I really really need help?
```

Target:

```text
You should call 911 or go to the nearest emergency room
```

**`multidoc2dial:cd0202050c5ac232e75d00220239d3b9#14`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What are the different parts of Leandra's Law and what are the penalties for conviction?
The law established a new Class E Felony. The law states that no person shall operate a motor vehicle under the influence of alcohol or drugs while a child who is 15 years of age or younger is a passenger in the vehicle.

[2] Step 3: Go to the DMV
surrender your Class D license. apply and pay for your Class E license
</documents>

what the new class e felony?
```

Target:

```text
the law states that no personal shall operate a motor vehicle under the influence of alcohol or drugs while a child who is 15 years of age or younger is a passenger in the behicle.
```

**`multidoc2dial:cacf80cbb34e0161d5339ec9742b47f2#7`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Replacement Card for a Foreign Born U. S. Citizen Adult
You must present original documents or copies certified by the agency that issued them. We cannot accept photocopies or notarized copies. All documents must be current not expired. We cannot accept a receipt showing you applied for the document.

[2] Can I get disability benefits from VA?
Both of these must be true : Your prosthetic or orthopedic device or your skin medicine causes damage to your clothes , and You need this device or skin medicine because of an injury or illness related to your military service called a service - connected condition
</documents>

I'd like to know if the specific documents that you require me to submit for my replacement card is expired, what are my other options?
```

Target:

```text
All documents submitted to us must be current and not expired so you must procure a new one.
```

**`multidoc2dial:5ebb05e01def68120b351b8a5ee3ded0#7`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] How do I access women s health care services through VA?
You can also look for women s health services specific to your nearest VA medical center. To do this , go to the website of the VA health care system that the medical center is part of. In the page s navigation , click on Health Care Services. A submenu will appear. Select Women Veterans. Find your medical center s website

[2] Is Aidan secure and private?
Yes. Federal Student Aid will handle and store the data from your interactions with Aidan securely, and will never share it with third parties. Review our privacy policy for more information.
</documents>

That's a start. Where can I find women's health services near my location?
```

Target:

```text
You can look for women's health services specific to your nearest VA medical center. Simply go to the website of the VA health care system that the medical center is part of.
```

**`multidoc2dial:d6e1d2e793ef70e1e726c35265bc37b9#16`** (grounded; 2 chunks; 14 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] At a DMV office
You may pay this fee in person at any DMV office with a certified check, personal check or money order, payable to Commissioner of Motor Vehicles.

[2] Am I eligible for education benefits?
One of these must be true. The Veteran : Is permanently and totally disabled due to a service - connected disability , or Died while on active duty or as a result of a service - connected disability
</documents>

what can i do in a DMV office
```

Target:

```text
You may pay this fee in person at any DMV office with a certified check , personal check or money order , payable to Commissioner of Motor Vehicles
```

**`multidoc2dial:bc8ef90c4504dbe96e78d3206fb0168c#3`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Federal Student Aid IT Standards
The IT Standards Library identifies federal, Department and Federal Student Aid specific IT standards directly pertinent to Federal Student Aid's acquisitions.

[2] How can I lower the cost of college?
If you live off - campus , consider sharing a house or apartment with multiple housemates to cut down the cost of rent, and carpool to save on gas and parking. Most colleges and universities sponsor resident advisor programs that offer reduced tuition or reduced room and board costs if you work in a residence hall. You may be eligible for health care benefits including the following : Most young adults can stay on their parents family plan until they turn 26, even if they are married or still living with their parents. If you have been uninsured because of a pre - existing condition , you may be eligible to join the Pre - Existing Condition Insurance Plan. If you are in a new insurance plan , insurance companies cannot charge you a deductible or copays for recommended or preventive services such as flu shots or other immunizations. You can work part - time to pay part of your costs. Be sure your work and school schedules don t conflict and that you have enough time for studying. Here are a couple of options : The Federal Work - Study Program provides an opportunity to earn money while going to school. Ask schools if they participate in the program. Cooperative education programs allow students to alternate between working full - time and studying full - time. Most schools have placement offices that help students find employment and personnel offices that hire students to work on campus.
</documents>

Can you give me a good part-time job recommendation that is compatible with my studies?
```

Target:

```text
One good option is the Federal Work-Study Program that provides the opportunity to earn money while going to school. You can ask schools if they participate in the program.
```

**`multidoc2dial:2d7578243bf7edc03a5c116f35e79c80#10`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What financial aid does the government offer for military service or for family members of military personnel?
What financial aid does the government offer for military service or for family members of military personnel?

[2] Types of Financial Aid
A variety of financial aid sources are available to help you pay for college or career school Grants Scholarships Work-Study Jobs Loans Aid for Military Families Aid for International Study Aid and Other Resources From the U.S. Federal Government Aid From Your State Government Aid From Your College or Career School
</documents>

Does my state government offer financial aid?
```

Target:

```text
Yes. Your state government is another source for financial aid.
```

**`multidoc2dial:01a89c43d1ae33d58cf64da614b84895#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] How Much You Will Receive
If you don't already have an estimate , you can get your online with your personal my Social Security account or use our Benefit Calculators to determine how much you would get if you became disabled right now.

[2] If Your Spouse Also Worked Under Social Security
If your spouse is eligible for retirement benefits on his or her own record , we will always pay that amount first. But if the spouse benefit that is payable on your record is a higher amount , he or she will get a combination of benefits that equals that higher amount.
</documents>

Ah, now I get how it works. So if she gets a higher benefit, she'll receive an equal amount. Does that sound right?
```

Target:

```text
Yes, that is correct.
```

**`multidoc2dial:6b38271f47d9ce12610385fc0af4e997#4`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Contacting Social Security
We also want to make sure you receive accurate and courteous service. That is why we have a second Social Security representative monitor some telephone calls.

[2] Original Card for a Foreign Born U.S. Citizen Adopted Child
In some cases , we can assign your adopted child a number before the adoption is complete , but you may want to wait. Then , you can apply for the number using your child's new name. If you want to claim your child for tax purposes while the adoption is still pending , contact the Internal Revenue Service for Form W-7A, Application for Taxpayer Identification Number for Pending U.S. Adoptions. For more information, see Social Security Numbers For Children (Publication No. 05-10023).
</documents>

Yeah, that's exactly what i want to do.
```

Target:

```text
Perfect. In that case, you must contact the U.S IRS for you to get Form W-7A or Application for Taxpayer Identification Number for Pending U.S Adoptions.
```

**`multidoc2dial:fd38b3f007153f2fe6659beaf07102ce#1`** (grounded; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] More questions about adding a dependent to your VA disability compensation
Department of Veterans Affairs Evidence Intake Center PO Box 4444 Janesville , WI 53547 - 4444

[2] VA disability compensation for PTSD
Posttraumatic stress can happen after someone goes through a traumatic event such as combat, an assault, or a disaster. Most people have some stress reactions following trauma. But if the reactions don t go away over time or they disrupt your life , you may have posttraumatic stress disorder PTSD. Find out if you can get disability compensation or benefits if you have symptoms of PTSD.
</documents>

Hi, i need information about VA disability compensation for PTSD
```

Target:

```text
Posttraumatic stress can happen after someone goes through a traumatic event such as combat , an assault , or a disaster .
```

### not_covered (11)

**`abcd:8038#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] Hi
Hi

[2] How much will the transfer cost?
How much will the transfer cost?

[3] How much do personalized plates cost?
How much do personalized plates cost?
</documents>

Hi, how much does it cost to get my name stiched onto something?
stitched sorry
```

Target:

```text
Let me check that out for you
```

**`abcd:7403#11`** (not_covered; 3 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] Will you tell a motorist if I searched his records?
Will you tell a motorist if I searched his records?

[2] What should I do if I'm the buyer?
A motorboat's VIN is located on its hull , and a manufactured home's VIN is stamped on its chassis. A motor vehicle's VIN is usually located on the driver's side dashboard, near the windshield :

[3] To request online, you must first create a MyDMV account
It is very important that you read the instructions on this page for applying online before you begin.
</documents>

Very well. Tell them that Mr. Hull is not pleased!
```

Target:

```text
Very well allow me a minute to emphasize this point.
```

**`abcd:9002#4`** (not_covered; 3 chunks; 2 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] A little about the tests you have to pass
A little about the tests you have to pass

[2] Wondering how the amount of your federal student aid is determined?
Wondering how the amount of your federal student aid is determined?

[3] How to remove a CORRECTIVE LENSES restriction
You must prove that you can pass a vision test without corrective lenses.
</documents>

wondering if you can remove the stain without ruining it
say you spill a bunch of pasta sauce on it making dinner etc
because even a little stain would ruin it
```

Target:

```text
don't worry, let me check the info
one moment please
```

**`multidoc2dial:b80a077de8be8e057203d837b9d514dc#3`** (not_covered; 3 chunks; 2 earlier turns not shown; k 3; distractor ids 3; removed ids 3; target = ABCD hold turn `abcd:2561#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Description
90 or More Days Delinquent on any Debt : Any open account that is currently 90 or more days past due.

[2] Why might I want to buy private dental insurance through VADIP as a Veteran?
If you're not eligible for free VA dental care , VADIP can help you buy private dental insurance at a reduced cost.

[3] Adults Disabled Before Age 22
An adult disabled before age 22 may be eligible for child's benefits if a parent is deceased or starts receiving retirement or disability benefits. We consider this a " child's " benefit because it is paid on a parent's Social Security earnings record.
</documents>

If I am an authorized TNC driver, may I pick up passengers in New York City?
```

Target:

```text
Just a moment I will get that for you
```

**`multidoc2dial:7860f5d4efeb502acd69ef13b19b5439#11`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:7254#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

[2] Veterans Affairs
Veterans Affairs
</documents>

can we select a provider or do they make us talk to the next available person?
```

Target:

```text
Sure thing. Let me find that information for you.
```

**`multidoc2dial:aa3c3d8e8b4fc0eaf9d44c0837a57251#11`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:7522#10`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Know What You're Entitled To
Help ensure you get the retirement benefits you should by reviewing the basics like how we determine your benefit amount and who else in your family might be eligible. Visit our Learn About Retirement Benefits page to make sure you know the basics of retirement benefits.

[2] How do I close my account?
If there is a remaining balance in your account, you can have a refund check issued , or you can have the balance transferred to another escrow account that you have with DMV. When you close the account , please be sure to let us know what you want done with the remaining balance, if any, left in your account.
</documents>

Sure, I would also like to know how you determine the amount that is given in the refund?
```

Target:

```text
Okay, let me see here.
```

**`multidoc2dial:76f0863022df13672e552e3fb6dce3b9#14`** (not_covered; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:2752#10`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What happens if I do not respond to my TVB ticket after I receive a suspension notice?
Note: Some convictions can cause the suspension or the revocation of your driver license. For more information , see Suspensions and Revocations [4] or read the DMV brochure Suppose Your License Were Taken Away [5].

[2] Publications
Disability Benefits What You Need To Know When You Get Social Security Disability Benefits Other Disability Publications
</documents>

and what can cause my disability to get taken away if they review?
```

Target:

```text
I will check the system to see if this is an issue on our end
```

**`multidoc2dial:ab22ade69be8d7fd0f279d7a0cd4b410#12`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:6945#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What documents and information do I need to apply?
Llene la solicitud para Beneficions de Salud Forma 10 - 10EZ. Obtenga la Forma VA 10 - 10EZ Usted o alguien con poder legal para representarlo tiene que firmar la forma , e incluir la fecha en que fu firmada. Si esta usando un poder legal , tendra que incluir una copia de la forma con su solicitud. Si firma con una X , 2 personas que usted conoce tienen que tambien firmar acertando que lo vieron firmar la forma.

[2] What documents and information do I need to apply?
Para llenar su solicitude en persona, encuetre el Centro M dico de Veteranos mas cercano en esta liga: Encuentre el Centro o Cl nica de Veteranos mas cercano a usted O reciba ayuda por medio del Departmaneto de Veteranos de su estado. Encuentre el Departamento de Veteranos de su estado
</documents>

gracias cada vez comprendo mas lo que me quieres decir ahor otra pregunta ¿Hay otra opción para los miembros del servicio?
```

Target:

```text
certainly
hold on just a moment
```

**`multidoc2dial:9b60123cc3b3f6995c1af5dbaf40e1f0#10`** (not_covered; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:3056#10`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What happens if my driver license application is denied by DIU?
You have the following four options these options are also printed on denial letters issued by DIU : Accept the denial and take no further action. If there is a date printed on your denial letter that advises when you may reapply , you may submit a reapplication up to 60 days before that date. Request reconsideration of the denial by submitting the Request For Relicensing Reconsideration After Denial form included as part of your denial letter to : within sixty 60 days of the date of your denial letter. If you select this option please read and follow the directions below as you may submit all your unusual, extenuating and compelling circumstances only once per relicensing application. Please note that unusual, extenuating and compelling circumstances must meet all three criteria to be successful . IF, you have unusual, extenuating and compelling circumstances that you believe would form a valid basis for the Department to deviate from the general revocation policy and justify approval of your driver license application :

[2] If you don t qualify for burial benefits
We ll send you a denial decision letter explaining the reasons or basis of our denial. We ll also send you a form called Your Rights to Seek Further Review of Our Decision VA Form 20 - 0998 along with your denial letter. This form explains your rights to appeal or to request another review, and how to submit more evidence. You can send us more supporting documents whether or not you choose to appeal the pre - need decision.
</documents>

Ok, then i'll have it with me all times. Eh, some time ago i submitted a request but it was eventually denied. Can i file an appeal for that denied request?
It was a partial denial, by the way.
```

Target:

```text
I am sorry about that, let me check it for you, just a second.
```

**`multidoc2dial:e89b5d96bc3883dea28daeec1c979040#11`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:7150#3`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] How long does it take VA to make a decision?
For more information , you can call 877 - 222 - 8387, Monday through Friday , 8:00 a.m. to 8:00 p.m. ET. Please wait to hear back about your application rather than applying again. You don t need to do anything while you wait. We ll contact you if we need more information to make a decision.

[2] Is there anything that will make me more likely to get these benefits?
Is there anything that will make me more likely to get these benefits?
</documents>

So I won't be able to do anything until I get my ID, after which I'll have to wait to make adjustments and then wait for a newer ID? Sounds like a lot of work for a basic task.
```

Target:

```text
Sure! Let me pull up that information for you. One moment.
```

**`multidoc2dial:0a0ee619db09afdb3b1ef10d7bea3980#5`** (not_covered; 3 chunks; 4 earlier turns not shown; k 3; distractor ids 3; removed ids 4; target = ABCD hold turn `abcd:10425#7`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Why can't I enter my complete address on the NY State Registration for Out-State Snowmobile transaction?
Spaces count as a character. If your street address or city name is too long to fit in the field , please follow these guidelines in the order presented until the information fits within the field use numbers digits instead of words , for the house number if the street name is a word which has an accepted abbreviation (e.g. the name of a state), use that abbreviation abbreviate the street type omit the street type remove vowels starting from the last letter of the street name if the name ends in 2 vowels, start omitting vowels from the last consonant

[2] How to apply for the GI Bill and related benefits
Find out how to apply for the GI Bill and other VA education benefits as a Veteran, service member, or qualified family member.

[3] Inform Us Of Changes
If you need to make a change that cannot be done through my Social Security , you can contact us for additional support.
</documents>

Were can I find a copy of the MPN for a Direct PLUS Loan?
```

Target:

```text
Okay, give me a second.
```

### small_talk (20)

**`abcd:9318#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
nope that is it, thanks
```

Target:

```text
Have a wonderful day!
```

**`abcd:8213#19`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
that is all
```

Target:

```text
Thanks, enjoy the rest of you day.
```

**`abcd:4076#19`** (small_talk; 0 chunks; 14 earlier turns not shown)

Last user message:

```text
You too, thanks again!
```

Target:

```text
Thank you!
```

**`abcd:3199#19`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
ok thank you
```

Target:

```text
Is there anything else I can help with today?
```

**`abcd:9912#22`** (small_talk; 0 chunks; 18 earlier turns not shown)

Last user message:

```text
that's it
```

Target:

```text
have a great day
```

**`abcd:2916#21`** (small_talk; 0 chunks; 13 earlier turns not shown)

Last user message:

```text
Nope that is all
```

Target:

```text
Thank you. Have a great day!
```

**`abcd:9802#28`** (small_talk; 0 chunks; 21 earlier turns not shown)

Last user message:

```text
no thx
```

Target:

```text
have a good day
```

**`abcd:7864#1`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
Hi
```

Target:

```text
Hello, how may I help you?
```

**`abcd:9899#29`** (small_talk; 0 chunks; 18 earlier turns not shown)

Last user message:

```text
No, you've been great. Thank you and goodbye.
```

Target:

```text
Thanks! Have a great day
```

**`abcd:5987#17`** (small_talk; 0 chunks; 9 earlier turns not shown)

Last user message:

```text
ok that's more reasonable
that's all thank you for fixing
```

Target:

```text
No problem, have a nice day
```

**`abcd:1623#7`** (small_talk; 0 chunks; 2 earlier turns not shown)

Last user message:

```text
ok
```

Target:

```text
Anything else today?
```

**`abcd:6688#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
thank you have a good day
```

Target:

```text
have a great day
```

**`abcd:8984#8`** (small_talk; 0 chunks; 4 earlier turns not shown)

Last user message:

```text
Okay, give me one second
```

Target:

```text
No problem, take your time.
```

**`multidoc2dial:9d5b50793c391af9dfa21cb201c4835d#16`** (small_talk; 0 chunks; 14 earlier turns not shown)

Last user message:

```text
ok thank you
```

Target:

```text
Bye
```

**`abcd:4361#15`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
Great, thank you so much!
No, that was all!
```

Target:

```text
Have a nice day!
```

**`abcd:7804#12`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
great thank you
```

Target:

```text
You're welcome. Is there anything else I can help with today?
```

**`abcd:6637#9`** (small_talk; 0 chunks; 6 earlier turns not shown)

Last user message:

```text
Okay thank you
```

Target:

```text
Is there anything else you need help with today?
```

**`abcd:8613#25`** (small_talk; 0 chunks; 20 earlier turns not shown)

Last user message:

```text
thank you have a great day
```

Target:

```text
You're welcome, and you too
```

**`abcd:2877#18`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
okay well thanks for letting me know.
```

Target:

```text
you're welcome!
have a great day!
```

**`abcd:1622#22`** (small_talk; 0 chunks; 16 earlier turns not shown)

Last user message:

```text
no, thank you for your help
```

Target:

```text
Thank you and have a great day!
```

## Train/serve gap (read before trusting any number here)

- **k**: rows show k = 3 retrieved chunks (plus 1-2 distractors on grounded rows); production `/search/mop` returns the top 20 chunks of up to 1,024 tokens each (~20k tokens), and the agentic mode merges per-source sub-agents, so what the answering model sees in production is unknown (ADR-018 open item).
- **Layout**: `provisional-last-user-v0` is PROVISIONAL (docs in the last user message, `[n] title` + content, no url or date). OSCAR's real layout is not known; a change re-renders the rows (raw chunks are kept), never relabels them.
- **Supports beyond top-k**: 155 of 201 grounded rows (77.1%) show a gold section the retriever did not return (kept by owner decision: a grounded row has a supporting chunk by construction). MultiDoc2Dial BM25 recall@3 is ~0.20; production shows only what retrieval returns, so the pilot over-represents 'the answer is in the docs'.
- **Retriever**: MultiDoc2Dial BM25 over gov-services sections, not DevHub; chunk lengths and titles differ from production chunks.

## Open items

- **doc_id overlap train vs dev/eval** (gold articles of MultiDoc2Dial dialogues per split): articles by split {'dev': 262, 'eval': 234, 'train': 451}; dev articles also in train 262 (100.0%), eval articles also in train 234 (100.0%). Splits are by conversation, not by article, so eval measures new conversations over SEEN documents, not unseen documents.
- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + rag team).
- **Labels for dev and eval** (waiting on the owner): `--label-splits` (default `train`) is the code path; this sample labels train only, so MultiDoc2Dial dev/eval turns are skipped (`no_label`) and a full build without eval labels skips (never freezes) an empty grounded eval file.
- **not_covered chunks** (owner decision): an abstain row shows only chunks labelled `irrelevant` from an article (doc_id) other than every gold section's and every supports / partial chunk's (G.3 labels are about the reply, so a same-article chunk could still answer the question), else cross-domain fillers; customer turns that are no question or request are not used (`not_covered.nc_not_a_request`).
- **`[n]` inside chunk content**: MultiDoc2Dial sections carry their own link markers (`[1]`, `[10]`); they only reach the prompt (targets with a literal `[n]` are dropped), but they can be confused with the `[n]` chunk numbering.
- **Lineage of MultiDoc2Dial not_covered rows** (owner decision): `source` stays `multidoc2dial` (the prompt), `license` is the SPDX expression `Apache-2.0 AND MIT` (the target is an ABCD hold turn); the ABCD turn id is in `grounded/manifest.json` `hold_sources` and in the examples above.
