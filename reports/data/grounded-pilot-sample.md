# Grounded pilot sample: variants (task G.4)

Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is real human agent text; Claude only labelled chunks (G.3) and chose where `[n]` markers go in grounded train/dev targets (G.5, section Citations).

> **PROVISIONAL prompt layout** `provisional-last-user-v0` (sha256 `014c28c37862ac12...`): not OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).

## Run notes

- Indicative only: 300 labelled MultiDoc2Dial train turns (G.3 stratified sample, seed 42) of 24,561 eligible train turns; dev/eval are not labelled (--label-splits train), so they have no grounded rows and their targets are 0.
- Input: labels read from judge store judge-e16652f726ba8e14 through a cache-only judge (no label calls: all 300 hits, 0 failures). ABCD: the cached full plain build's de-macro stage (no scores). Built with --no-cite (cite.mode none): no citation calls, because the citation quota is shared with the running label run. The earlier cited round cited 169/169 rows (0 dropped, 211/230 sentences = 91.7%).
- Option (a), owner decision 2026-12-10 (ADR-018 amendment 2): 32 grounded-eligible turns converted to not_covered (dmv 9, ssa 8, studentaid 6, va 9; in proportion to grounded supply dmv 53 / ssa 50 / studentaid 40 / va 58). Before -> after (train rows): grounded 201 -> 169, not_covered 11 -> 56 (target 56 met; MultiDoc2Dial 40 = 71.4%, ABCD 16), small_talk 67 -> 56.
- Converted rows show no supports or partial chunk (removed_ids) and take a real ABCD hold turn as target; the real MultiDoc2Dial reply answers the question and is never used (0 of 201 grounded-eligible replies is a generic hold turn).
- min_grounded_share re-checked after conversion (supply 201 - 32 = 169): 169/24,561 = 0.007 measured, 0.621 projected (169/272 labelled eligible turns); a pilot warns.
- Limits: MAX_DOCS_CHARS 8000; OPSD guard 12,000 chars (none dropped). CPU only: 52 s wall incl. BM25 retrieve rebuild, peak RSS 0.68 GB.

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
| train | 169 | 56 | 56 |
| dev | 0 | 0 | 0 |
| eval | 0 | 0 | 0 |
| **all** | 169 | 56 | 56 |

Shares over all splits: grounded 60.1%, not_covered 19.9%, small_talk 19.9%.

Files:

| file | rows | by variant | sha256 |
|---|---|---|---|
| `grounded/eval/eval-grounded-v1.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/opsd/voice.jsonl` | 281 | {'grounded': 169, 'not_covered': 56, 'small_talk': 56} | `bc87ac31297f` |
| `grounded/sft/dev.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/sft/train.jsonl` | 281 | {'grounded': 169, 'not_covered': 56, 'small_talk': 56} | `9133e9991aaa` |

## Planned vs realised

ADR-018 amendments 1 and 2: `grounded.variants` are targets relative to grounded rows: target(v) = round(w_v / w_grounded x grounded rows); small talk gets min(target, available). not_covered is at least 70% MultiDoc2Dial; when the MultiDoc2Dial turns that cannot be grounded are too few, grounded-eligible turns are converted (option (a), owner decision 2026-12-10: supports and partial chunks removed, ABCD hold target), the fewest that meet the target; grounded is trimmed only by them (`converted`: minus on grounded, plus on not_covered). `planned` = selected by the mix; `realised` = rows written (after hold-text, ABCD retrieval and citation drops).

| split | variant | available | target | planned | realised | planned share | realised share | converted | shortfall |
|---|---|---|---|---|---|---|---|---|---|
| dev | grounded | 0 | 0 | 0 | 0 | n/a | n/a | 0 | 0 |
| dev | not_covered | 38 | 0 | 0 | 0 | n/a | n/a | 0 | 0 |
| dev | small_talk | 249 | 0 | 0 | 0 | n/a | n/a | 0 | 0 |
| eval | grounded | 0 | 0 | 0 | 0 | n/a | n/a | 0 | 0 |
| eval | not_covered | 46 | 0 | 0 | 0 | n/a | n/a | 0 | 0 |
| eval | small_talk | 250 | 0 | 0 | 0 | n/a | n/a | 0 | 0 |
| train | grounded | 201 | 169 | 169 | 169 | 60.1% | 60.1% | -32 | 0 |
| train | not_covered | 713 | 56 | 56 | 56 | 19.9% | 19.9% | 32 | 0 |
| train | small_talk | 3113 | 56 | 56 | 56 | 19.9% | 19.9% | 0 | 0 |

Converted grounded-eligible turns (option (a)): 32 planned, 32 written as not_covered rows; convertible turns (a not_covered twin exists) by split: {'dev': 0, 'eval': 0, 'train': 171}. By domain (spread in proportion to grounded supply):

| split | domain | converted (planned) | converted (rows) |
|---|---|---|---|
| train | dmv | 9 | 9 |
| train | ssa | 8 | 8 |
| train | studentaid | 6 | 6 |
| train | va | 9 | 9 |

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
| abcd | 0 | 16 | 52 |
| dmv | 44 | 13 | 2 |
| ssa | 42 | 9 | 0 |
| studentaid | 34 | 7 | 2 |
| va | 49 | 11 | 0 |

train:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 16 | 52 |
| dmv | 44 | 13 | 2 |
| ssa | 42 | 9 | 0 |
| studentaid | 34 | 7 | 2 |
| va | 49 | 11 | 0 |

## Drops by reason

Per turn, first failing rule. `md2d.*`: MultiDoc2Dial turns that are no candidate at all (`no_label`: the label stage did not cover the turn; `label_failed`: sent but no usable verdict; `history_not_user`: another agent turn comes right before). `grounded.*` / `not_covered.*`: why a labelled turn is no candidate of that variant (one turn can count in both). `abcd.*`: ABCD hold / small-talk turns that are no target under the plain rules (macro, short, hard flag, unscored, low score). `*.ratio_trim`: surplus not_covered / small-talk candidates over their target (grounded is trimmed only by option (a) conversion); `small_talk.duplicate`: identical exchanges over the cap; `*.opsd_too_long`: OPSD prompt rows over the OPSD length guard (the SFT row stays).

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
| not_covered.ratio_trim | 773 |
| small_talk.duplicate | 891 |
| small_talk.ratio_trim | 3556 |

Chunks taken out of rows that are still built (not drops): irrelevant chunks of an article that holds a gold / supports / partial section.

| filter | count |
|---|---|
| not_covered.irrelevant_same_doc.chunks | 15 |
| not_covered.irrelevant_same_doc.turns | 14 |

## Domain-shortcut checks

| check | value |
|---|---|
| not_covered from MultiDoc2Dial (supports + partial removed) | 40 (71.4%) |
| not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks) | 16 (28.6%) |
| MultiDoc2Dial not_covered with in-domain chunks (labelled irrelevant, from an article other than every gold / supports / partial one) | 20 (50.0%) |
| MultiDoc2Dial not_covered with cross-domain fillers (no such in-domain chunk) | 20 (50.0%) |
| grounded rows topped up with cross-domain fillers (< distractors.min labelled irrelevant) | 56 (33.1%) |
| grounded rows whose supports chunk is a gold section the retriever did NOT return | 131 (77.5%) |
| small_talk from MultiDoc2Dial / ABCD | 4 / 52 |
| shown chunks containing a literal `[n]` in their content | 25 |

Chunks per row (a count that differs by variant would be a shortcut):

| variant | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| grounded | 0 | 0 | 122 | 39 | 5 | 3 |
| not_covered | 0 | 3 | 20 | 33 | 0 | 0 |
| small_talk | 56 | 0 | 0 | 0 | 0 | 0 |

## Hold-text reuse (MultiDoc2Dial not_covered targets)

Pool: real ABCD agent turns of the same split with hold / check / escalate phrasing, 3-20 words, no question, digits, URL, `[n]`, retail / account nouns or names, and a target under the plain rules (not a macro, not hard-flagged, scored >= min_score when scored). Pick: seeded hash of the row id into the sorted distinct texts, next text when one is used 10 times.

Distinct texts in the pool by split: {'dev': 74, 'eval': 84, 'train': 1335}. Rows: 40; distinct texts used: 40.

| uses of one text | texts |
|---|---|
| 1 | 40 |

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
| `"Sure, I'll give you the information\none moment please"` | 1 |
| `'Perfect, thank you for the information! Let me check if there was something wrong on our end.'` | 1 |
| `'OK let me look into it'` | 1 |
| `"I'm going to write up a report about the slow loading speeds.\nGive me one moment."` | 1 |
| `'Just a minute while I search our system for you.'` | 1 |
| `'Okay, one moment while I check the system.'` | 1 |
| `'Ok, thank you for checking this.'` | 1 |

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

Measured on supply (ADR-018 amendment 1, spec 3.4) over the labelled splits among train and dev (train; label splits ['train']), re-checked after option (a): grounded candidates 201 minus converted = 169 / eligible MultiDoc2Dial agent turns 24561 = **0.0069** vs `min_grounded_share` 0.2: UNDER the threshold (a full build refuses; a pilot warns).

Projected for a full label run (grounded candidates / LABELLED eligible turns 272): **0.6213**. Grounded rows written: 169 (supply minus citation drops). Eligible turns by split: {'dev': 1354, 'eval': 1285, 'train': 24561}; labelled: {'train': 272}.

Reading of spec 3.4 (owner decision): 'a customer message precedes' means the message directly before the agent turn (only those turns can become rows); eval items are not training rows; dev counts only once it is labelled (`--label-splits`).

## Examples

Up to 20 seeded picks per variant (seed 1) from the train SFT rows (dev and eval rows when train has none). Shown as trained: the last user message (documents block + customer text) and the target; the system message is the shared student prompt (spec 2.6) and earlier turns are left out here.

### grounded (20)

**`multidoc2dial:84387752232c671121ec78bf74d4651d#11`** (grounded; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] More questions about adding a dependent to your VA disability compensation
If it s been more than one year since you got married or had or adopted a child , we may not pay you back to the date of the marriage, birth, or adoption. Instead , we may pay you back only to the date we received your claim for additional disability for the dependent or, in some cases, up to a year before before this date.

[2] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

[3] In person
Or get help through your state s Department of Veterans Affairs. Find your state s Department of Veterans Affairs
</documents>

If it s been more than one year since you got married or had or adopted a child
```

Target:

```text
we may pay you back only to the date we received your claim for additional disability for the dependent or , in some cases , up to a year before before this date .
```

**`multidoc2dial:eedfdf848bc86c30ba8d75b70374df0c#7`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Getting Benefits While Working
You can work while you receive Social Security retirement or survivors benefits. When you do , it could mean a higher benefit for you in the future.

[2] Do I receive point and insurance reduction if I take an I-PIRP course?
Yes. When you complete an I - PIRP course , you receive the same benefits as when you complete a classroom PIRP course. You can reduce your driver violation point total by a maximum of four points , and you can save ten percent on your auto liability and collision insurance premiums.
</documents>

Do I get the same benefits completing an I-PIRP course as I would a classroom PIRP course?
```

Target:

```text
Yes, you would receive the same benefits. This includes being able to reduce your driver violation point total by a maximum for 4 points and entitles you to save 10% on your auto liability and collision insurance premiums.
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

**`multidoc2dial:be3d0426d273b85f076149d3d89530a2#14`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Category III
And one of these is true. You: Were on active duty on September 30 , 1990 , and involuntarily separated not by your choice after February 2 , 1991, or Involuntarily separated on or after November 30 , 1993 , or Chose to voluntarily separate under either the Voluntary Separation Incentive VSI program or the Special Separation Benefit SSB program

[2] Where can I learn more about the income-driven repayment plans?
Want more information about the income - driven repayment plans? Browse our Income - Driven Plans Questions and Answers page.
</documents>

Ok, I was told that I qualify for Montgomery Bill under Category III. What does that category mean anyway?
```

Target:

```text
That category is for veterans who were on active duty on September 30, 1990. Does that apply to you?
```

**`multidoc2dial:e4f1a6baf7a2c4ea1aa6d27f44e6b54a#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Am I a highly qualified teacher?
Am I a highly qualified teacher?

[2] My name changed
You cannot renew registrations online for vehicles that are exempt registration fees - you must bring documentation that proves the vehicle is eligible for exempt status to a DMV office [9 ] that require proof of insurance, a tax certificate, or another document for each renewal vehicles vehicles that weigh 55,000 lbs. or more for - hire vehicles this includes taxis, livery vehicles, and buses semi - trailers with 6-year registrations vehicles with an apportioned registration issued under the International Registration Plan IRP vehicles with an ambulance, New York Press NYP, government or official registration rental vehicles If you are eligible for a' no fee' registration , you will need to renew at an office. You will need to bring documentation to prove you are eligible for exempt status. Only use the temporary if your registration is expired or about to expire , while you wait for your new registration documents to arrive in the mail.
</documents>

I'd like to ask another question about the name update. If I am qualified for a 'no charge' registration, how do I go about registering?
```

Target:

```text
You will need to renew at a DMV office and you will need to bring documentation to prove you are eligible for exempt status.
```

**`multidoc2dial:72ef79b4285cf21e472d7ea32067f21d#11`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What does it take to be an accredited representative or a VSO?
What does it take to be an accredited representative or a VSO?

[2] What does it cost to use an accredited representative or a VSO?
In general , no individual or organization may charge you a fee to help you file your initial application for benefits. But they may charge you for unusual expenses. It s only after we ve made a decision about your original claim that VA - accredited claims agents and attorneys may charge for their services. Make sure you ask up front what, if any, fees you ll be charged. If you believe a claims agent or attorney charged a fee that s too high , you can challenge it. Find out more in the How to Challenge a Fee guide
</documents>

Does it cost alot to use an accredited representative or a VSO?
```

Target:

```text
Actually, you are not charged a fee to help file your initial application for benefit; but can for unusual expenses.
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

**`multidoc2dial:f677b0c2c78d295c7985b57c0dfefda3#12`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Didn't find what you were looking for?
If you bought your vehicle from another person in a private sale , both you the buyer and the seller must complete the at NY State Department of Tax and Finance DTF-802. The DMV calculates the tax and issues a payment receipt.

[2] Helping Someone Else Apply Online
Helping Someone Else Apply Online
</documents>

Really?, That's nice!..What else can I register with you?
OK, thanks, I have in mind. Final question for now, please. Are there any considerations about buying a car from someone else in a private sale?
```

Target:

```text
Well, certainly there is. IF you have a situation like that, both you and the seller must pass the form DTF-802, in order to get your taxes calculated by the DMV and be issued a payment receipt to you.
```

**`multidoc2dial:f2c5c2583438a272b73c259c5e83a2eb#8`** (grounded; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] What happens if my NY State registration expires while I am on active duty?
What happens if my NY State registration expires while I am on active duty?

[2] Am I eligible for VA DIC as a surviving spouse or dependent?
The service member died from an injury or illness while on active duty or in the line of duty while on active duty for training , or

[3] How do I prepare before starting my application?
If you re an active - duty Servicemember , you ll need : A statement of service signed by your commander, adjutant, or personnel officer showing this information : Your full name Your Social Security number Your date of birth you entered duty The date The duration of any lost time The name of the command providing the information
</documents>

If I am an active duty member, do I need to have the benefit?
```

Target:

```text
A statement of service signed by your commander , adjutant , or personnel officer showing this information
```

**`multidoc2dial:6d0f387013c2b03fbd842b592d36f2e9#8`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Follow these 3 steps to renew online and keep your current document type
Step 1: Pass an eye test by an approved provider , like a pharmacy find a test location now [4], or have a professional complete a paper report.

[2] Are other family members eligible?
Under certain circumstances , the following family members may be eligible : A stepchild, grandchild, step grandchild, or adopted child ; and Parents , age 62 or older , who were dependent on the deceased for at least half of their support.
</documents>

One more concern about the family members eligibility. Could you please inform me what family members would may be eligible?
```

Target:

```text
Do you have a stepchild, grandchild, step grandchild, or adopted child could be eligible.
```

**`multidoc2dial:df25a76cb76dfe6be2f9d1bef705b0ae#10`** (grounded; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] Department of Veterans Affairs (VA) Education Benefits
Department of Veterans Affairs (VA) Education Benefits

[2] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

[3] Manage your health and benefits
Pay your VA copay billPay your VA copay securely online, by phone or mail, or in person and find out what to do if you're struggling to make payments.
</documents>

How has this appointment worked?
```

Target:

```text
there is the program Manage your health and benefits
```

**`multidoc2dial:315b9aff27b95c40e4e62e367e965a8d#15`** (grounded; 2 chunks; 14 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Apply For Benefits Online
If you want to apply for retirement benefits, disability benefits, or just Medicare and you meet certain criteria , you can complete your application online. You will be asked to agree to a Terms of Service Agreement and create or log in to your personal my Social Security account. If we are not able to process your request , you will receive specific information on how to contact us by phone or schedule an appointment.

[2] my Social Security | Security and Protection
my Social Security | Security and Protection
</documents>

Sure, why not.
```

Target:

```text
Good. An don't worry, if we are unable to do that, will send you information to contact us.
```

**`multidoc2dial:03a78ea0b85872e6ab803a60c3105a01#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] For family members of service members and Veterans with service-connected disabilities
Dependent family membersFind out if you're eligible for certain counseling services, training, and education benefits.

[2] What if my parents are divorced or separated?
Keep the following in mind as you read this section : For FAFSA purposes , your married parents are separated if they are considered legally separated by a state, or if they are legally married but have chosen to live separate lives, including living in separate households, as though they were not married. When two married persons live as a married couple but are separated by physical distance or have separate households , they are considered married for FAFSA purposes.
</documents>

One more thing to add to the VR&E facilities. Are these services available to family members of service members and veterans?
```

Target:

```text
Yes, dependent family members can get counseling services, training, and education benefits.
```

**`multidoc2dial:774999a5a66b872c52bb8b314f29bd4d#3`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What if I need help understanding my benefits or accessing services?
What if I need help understanding my benefits or accessing services?

[2] 1. Why do I have to self-certify?
New federal regulations require all commercial drivers to certify to the Department of Motor Vehicles DMV the type of driving they perform or expect to perform. Drivers that self - certify to a non - excepted driving type NA or NI are also required to submit a copy of their USDOT Medical Examiner s Certificate.
</documents>

Yes i need help understanding self-certification
```

Target:

```text
To be in compliance with federal regulations, all commercial drivers are required to certify to the DMV the type of driving they perform or expect to perform. If you self-certify to a non-excepted driving type NA or NI are also requited to submit a copy of their USDOT Medical Examiners Certificate.
```

**`multidoc2dial:814857d03c1f818e72de11046d6cee0a#11`** (grounded; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] Veterans Affairs
Veterans Affairs

[2] Family member benefits
Learn about the benefits you may qualify for as a spouse, dependent, or survivor. And find out what you're eligible for as a family member caring for a Veteran with disabilities.

[3] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</documents>

what about other benefits for family?
```

Target:

```text
You can learn about the benefits you may qualify for as a spouse , dependent , or survivor . Also, find out what you are eligible for as a family member caring for a Veteran with disabilities .
```

**`multidoc2dial:8fa707b828b18248d69a49d8e05a2553#10`** (grounded; 4 chunks; 8 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] Social Security Should Be Just One Part Of Your Retirement Plan
Social Security Should Be Just One Part Of Your Retirement Plan

[2] What original documents do I need?
Anyone age 12 or older requesting an original Social Security number must appear in person for an interview. We will ask for evidence to show you do not have a Social Security number. Here are examples of documents you can use to prove a Social Security number was never assigned : If you lived outside the United States for an extended period , a current or previous passport , school and/or employment records , and any other record that would show long - term residence outside the United States could be used to show you do not have a Social Security number. If you have lived in the United States and you are applying for an original Social Security number , we may ask you for information about the schools you attended or we may ask you to provide copies of tax records that would show you were never assigned a Social Security number.

[3] What original documents do I need?
Anyone age 12 or older requesting an original Social Security number must appear in person for an interview. We will ask for evidence to show you do not have a Social Security number. Here are examples of documents you can use to prove a Social Security number was never assigned : If you lived outside the United States for an extended period , a current or previous passport , school and/or employment records , and any other record that would show long - term residence outside the United States could be used to show you do not have a Social Security number. If you have lived in the United States and you are applying for an original Social Security number , we may ask you for information about the schools you attended or we may ask you to provide copies of tax records that would show you were never assigned a Social Security number.

[4] Get more information
Note: Please be ready to give us your name, email address, telephone number, and VA file number or Social Security number.
</documents>

I do not have one. I have lived in the US, and I am just now trying to get a social security number.
```

Target:

```text
Okay, we may need to ask for background on the schools you attended.
```

**`multidoc2dial:ad900c9c5316e07e8d4a410d23fdea94#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What other convictions might affect my aid?
If you have been convicted of a forcible or nonforcible sexual offense, and you are subject to an involuntary civil commitment upon completion of a period of incarceration for that offense , you cannot receive a Federal Pell Grant.

[2] My title certificate is lost and I need to remove a lien. What can I do?
Send an Application for a Duplicate Certificate of Title PDF [2] MV-902 and the original proof that indicates that the lien is satisfied to the address above, or bring them to a DMV office. The DMV processes a duplicate title certificate that does not list the lien and mails the certificate to you. The fee is $20.00. If you request that the DMV remove a lien when you apply for a duplicate title certificate , you can apply by mail or at a DMV office [3].
</documents>

I have a lien on my title certificate, but my certificate is lost, is there anything I can do in this instance?
```

Target:

```text
You must send an application for a Duplicate Certificate of Title and original proof which shows that a lien is satisfied to the address that is listed or alternatively, bring them to a DMV office. The DMV will issue you with a duplicate certificate but this does not list the lien. The certificate is mailed to you for a fee of $20.00
```

**`multidoc2dial:3ffa4cd8cf978d6ba2981b4290e9bb1c#9`** (grounded; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Benefits Planner: Disability | How You Apply
If you wish to help another person apply for disability benefits , please read.

[2] How Early Can I Apply?
Apply four months before you want your Social Security retirement benefits to start. If you want your benefits to start at age 62 , you can apply at age 61 and eight months.

[3] Benefits Planner: Disability | How You Apply | Social Security Administration#2
If you wish to help another person apply for disability benefits , please read.
</documents>

And if it is my wife who wants to apply?
what if I want to help her apply for the disability benefits?
```

Target:

```text
You can read all the information you need on our publications.
```

**`multidoc2dial:334167bbf201262d3169005a96d019e2#13`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Are jobs on campus or off campus?
If you re interested in getting a Federal Work - Study job while you re enrolled in college or career school , make sure you apply for aid early. Funds are limited.

[2] How do I use the online application?
Select the " Apply for Retirement Benefits " button above. You ll be asked to create or sign in to your my Social Security account and then go through a series of screens that will ask you questions about yourself, your family, and your work. Fill out the online application. You can complete your application in a single session or start the application now and finish it sometime later. If you: get stuck on a question , you can skip it and go back later. When you get to the end of the application , we'll let you know if there are any questions you still need to answer. can't complete your online application because you need to look something up, or for any other reason, you can " Return to a Saved Application " later without losing the information you entered. " Sign " the application electronically by clicking on the " Submit Now " button. It will appear on the screen after you have finished filling out the application. The only person who can " sign " the application is the person who is applying for benefits. A legal representative or person helping cannot sign the application. Helping Someone Apply Online.
</documents>

Do I need to complete the application in one session?
```

Target:

```text
If you get stuck on a question you can skip it and go back later
```

**`multidoc2dial:3921b8f276e637a098c2c0b4aee6052a#7`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Request a Reconsideration Online for a Non-Medical Determination
If you received a non - medical determination letter from us that you disagree with or you were denied for a reason that is not disability related for example: income, resources, overpayments, living arrangements, you can request a non - medical appeal online.

[2] I don t have enough proof of name identification to bring to the DMV. What can I do?
You may already have more proof documents than you think , or you may be able to get some proof documents. Here are some suggestions. Bank card debit with your name preprinted on it. Some banks will give you a card the same day you open an account. Online bill printouts. You can print out a copy of a paperless bill. For example , a phone bill, electricity / gas bill, water bill or cable bill. Divorce papers. You can contact your lawyer to find out where to go to obtain the papers, or check with the state where you got divorced. Remember , you must show us the original documents or a certified copy. Duplicate marriage certificate. You can check with the city, town or county where you were married. A lot of localities will allow you to order duplicates online. High school diploma or GED. You can contact the education department in the state where you graduated for a certified copy. If you attended school at a Community College , you may have received a General Educational Development GED certificate. You can contact the college for a certified copy. U.S. college transcripts. You can order these from a college or university you attended, even if you did not graduate there. You will need to have a photo ID from the college. Work ID , paystub or a W2 from state. These documents do not have to be from New York and they do not have to be current. Union card. The card can be from another state. If you lost the card , you can ask the union for help getting a duplicate. Even if you no longer have that union job , you may be a member for life. Life insurance policy. Check with your parents or spouse if they ever had a life insurance policy in your name. The policy must be in effect for at least 2 years. Check cashing card from a supermarket chain with your name printed on it.
</documents>

What should I do if I don't find the documents that prove my relationship and identity?
```

Target:

```text
Then you could also use a phone bill, electricity/gas bill, water bill or cable bill or divorce papers.
```

### not_covered (20)

**`multidoc2dial:c9f18d4941c996aaefee60a1a2ce4ae2#6`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:4430#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Vision requirements & restrictions#3
If you are mailing or bringing a Vision Test Report to DMV. It must be completed in English.

[2] Does my vehicle need to be authorized for TNC use?
Not by DMV. But TNC companies may have requirements on the vehicles they allow.
</documents>

but what would be the requirements?
```

Target:

```text
Sure, I'll give you the information
one moment please
```

**`abcd:6989#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] Hi
Hi

[2] Decide on the burial details and gather all related information
If the person is a Veteran or Reservist , you ll also need to tell us if you d like burial honors or memorial items, such as : A burial flag A Presidential Memorial Certificate Other possible military honors beyond the playing of Taps and flag folding and presentation

[3] Vehicles purchased or received as a gift from another person
Vehicles purchased or received as a gift from another person
</documents>

Hi there. I would like to know if it's possible to have my items gift wrapped?
```

Target:

```text
I'd be more than happy to look into that for you give me just one moment
```

**`abcd:3543#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] Hi
Hi

[2] The inspection sticker came off my vehicle
The inspection sticker came off my vehicle

[3] Getting Ready for College It s Easier Than You Think
It s never too early or too late to explore your options for college or career school. We ll walk through some key steps in preparing for college and provide resources that can help you along the way. You ll have to take the time to research and understand your options , but you don t have to do it alone. We re here to help students make informed decisions and find out what they need to do!
</documents>

Hi, can you verify my order status? I think my shipping came out too high
```

Target:

```text
I would happy to look into this for you.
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

**`multidoc2dial:a9a3fb6863eb980d800732db55b0caef#10`** (not_covered; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:6610#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Benefits Planner: Survivors | If You Are The Survivor | Social Security Administration#2
Just as you plan for your family's protection if you die , you should consider the Social Security benefits that may be available if you are the survivor that is, the spouse, child, or parent of a worker who dies. That person must have worked long enough under Social Security to qualify for benefits.

[2] Benefits Planner | Social Security Administration#2
Use our planners to help you better understand your Social Security protection as you plan for your financial future. Then choose a benefit calculator to get estimates of benefits you and your family may be eligible for.
</documents>

Is this for my protection?
```

Target:

```text
I'd be happy to look into that for you.
Just one moment.
```

**`multidoc2dial:c2ce7ec8fd3d271324dfab8245b5cc5b#12`** (not_covered; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 3; removed ids 4; target = ABCD hold turn `abcd:9946#7`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] For purposes of applying for federal student aid, what s the difference between a dependent student and an independent student?
Read the definitions, find out who has to provide parent information on the FAFSA form, and learn what to do if you aren t in contact with your parents.

[2] If I enter my tax information manually, will I be able to see it?
Yes. Tax return information that s entered manually will be visible on fafsa.gov, in the mobile app, and on your Student Aid Report.

[3] If you don t have a pre-need decision letter
To start , you may want to choose a funeral director to help you plan the burial. Then either you or the funeral director will need to take these 3 steps to schedule the burial.
</documents>

I would also like to know for my benefits under Social Security, can you please provide me with more details, about the benefits available to my spouse?
```

Target:

```text
Let me check the system about the issue
```

**`multidoc2dial:a098bf471417f21f8a3545498fdf0bb2#8`** (not_covered; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 4; target = ABCD hold turn `abcd:2204#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] When A Family Member Dies
If you need to report a death or apply for benefits , call 1 - 800 - 772 - 1213 TTY 1 - 800 - 325 - 0778. You can speak to a Social Security representative between 7 a.m. and 7 p.m. Monday through Friday. You can also visit your local Social Security office. An appointment is not required , but if you call ahead and schedule one, it may reduce the time you spend waiting to speak to someone.

[2] What if I have a stepparent?
If you have a stepparent who is married to the legal parent whose information you re reporting , you must provide information about that stepparent as well.
</documents>

If i received a Letter that states my license is suspended. What can I do?
```

Target:

```text
OK let me look into it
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

**`multidoc2dial:7d7826a53b6c0432587b577e9959490c#7`** (not_covered; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 3; removed ids 3; target = ABCD hold turn `abcd:1729#10`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] If You Have a Repair Problem
IMPORTANT : DMV staff will not investigate a complaint until a completed VS-35 Complaint Report has been received. The department does not investigate complaints that have been filed anonymously. There is a 90-day limit on reporting incidents related to a NYS Repair Shop. We cannot accept complaints against Repair Shops beyond the 90-day limit or 3,000 miles whichever comes first. The DMV cannot resolve disputes over the terms of manufacturer or third party warranties or guarantees. If you feel you have a NYS Lemon Law complaint , please see Lemon Law Complaints [3].

[2] Will I always pay the same amount each month under an income-driven repayment plan?
No. Under all of the income - driven repayment plans , your required monthly payment amount may increase or decrease if your income or family size changes from year to year. Each year you must recertify your income and family size. This means that you must provide your loan servicer with updated income and family size information so that your servicer can recalculate your payment. You must do this even if there has been no change in your income or family size.

[3] Your first license is valid for 5 years
For example , a learner permit that was issued to you in 2014 will be valid until your birthday in 2019. You pay the fee for a document that is valid for 5 years. If you pass your road test in 2017 , your driver license will expire in 2019. Your driver license keeps the expiration date of your learner permit. When you a change from a Class DJ junior license to a Class D senior license , the date does not change.
</documents>

I just remember to ask about get extended for traditional or technicals. Do you have any information I can read online for someone that just came home from the service? agent :You can visit the Coaching Into Care website
```

Target:

```text
Alright let me look into this quickly.
```

**`abcd:1923#14`** (not_covered; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] The "Consumer's Bill Of Rights"
A shop may not perform any services unless you give your permission. If the shop prepares a written work order , it must give you a copy. If you prepare a written work order , the shop must attach it to the invoice. If work is authorized verbally or by telephone , the invoice must show the date, time, and name of the person giving authorization.

[2] The "Consumer's Bill Of Rights"
Invoice

[3] By mail
If you send your application by mail , the IRB sends you a invoice. If additional information is required to process your application , the IRB sends a request for additional information with the invoice. Payment by mail must be by certified check or money order.
</documents>

fc596845 and I want another copy of the invoice.
```

Target:

```text
I am speaking with my supervisor, please hold for a moment.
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

**`abcd:3927#13`** (not_covered; 3 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] How To Apply Online For Just Medicare
How To Apply Online For Just Medicare

[2] How To Apply Online For Just Medicare
How To Apply Online For Just Medicare

[3] What if I ve just separated and I don t know where to start?
What if I ve just separated and I don t know where to start?
</documents>

Thanks!
Are they just Zachary or are they a blend?
```

Target:

```text
let me check!
these are a blend!
```

**`multidoc2dial:8c2c0b2fbf992f795d60edd866dd2e2e#8`** (not_covered; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 3; removed ids 4; target = ABCD hold turn `abcd:3264#7`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] 2. What lifetime sporting/recreational licenses, privileges or credentials can be added to my DMV issued photo document?
2. What lifetime sporting/recreational licenses, privileges or credentials can be added to my DMV issued photo document?

[2] Do it by mail:
You can transfer your IRP registration by mail. Follow the instructions on this page and Schedule A&C [3] IRP-6.

[3] By mail
This includes the plate frames and fasteners - we will not accept plates with them attached. Destroy the registration and inspection stickers from your windshield.
</documents>

what if you are not getting Social Security and you are not ready to retire?
```

Target:

```text
Oh I see. One moment
```

**`multidoc2dial:3083f2c7c396600f8704a4236fd668d8#7`** (not_covered; 1 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:10411#7`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What if I need to withdraw my hearing?
If you change your mind about having a hearing , you can write to the Board to withdraw cancel your hearing request. This won t speed up your appeal unless you also switch to the Direct Review appeal option, which can only be done at certain times.
</documents>

so I can just do the affidavit on the hearing and I won't have to show up?
```

Target:

```text
Perfect, thank you for the information! Let me check if there was something wrong on our end.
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

**`multidoc2dial:4f85a2141529f6558d3ff802ddc85f4c#7`** (not_covered; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:4042#5`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] In person
Or get help through your state s Department of Veterans Affairs. Find your state s Department of Veterans Affairs

[2] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</documents>

Can I get money to help buy a specially equipped car?
```

Target:

```text
sure just give me one moment while I take a look for you
```

**`multidoc2dial:47a4a5badfbcc1db812874e687c14285#9`** (not_covered; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 2; removed ids 3; target = ABCD hold turn `abcd:1763#7`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Common Questions and Answers Regarding Borrower Defense Decision Notifications
ED will proceed with the applicable discharge of your Direct Loans. If some of your federal student loans are Federal Family Education Loan FFEL Program loans and/or Federal Perkins Loan Program loans , they are not eligible for discharge under the Borrower Defense to Repayment law or regulations.

[2] What original documents do I need?
If you need a number to meet these state or local requirements , you must bring us a letter from the government agency. It must be on letterhead stationery no form letters or photocopies and : Specifically identify you as the applicant ; Cite the law requiring you to have a Social Security number ; Indicate that you meet all the agency's requirements, except having the number; and Contain an agency contact name and telephone number.
</documents>

What must Corporations and Limited Liability Companies (LLCs) do?
```

Target:

```text
Okay, one moment while I check the system.
```

**`multidoc2dial:772eb987a83561cc68b736050717babe#11`** (not_covered; 1 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:8227#8`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Am I eligible for Veterans Pension benefits from VA?
Am I eligible for Veterans Pension benefits from VA?
</documents>

Okay. Now, if I am unable to function and I'm qualified for VA Individual Unemployability. What kind of advantages am I eligible for?
```

Target:

```text
Give me a moment to check our system
```

**`multidoc2dial:7ce85466ee9bb432497470b3f5bacce6#6`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:1473#6`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Why should I take out federal student loans?
Why should I take out federal student loans?

[2] Why should I take out federal student loans?
Federal student loans are an investment in your future. You should not be afraid to take out federal student loans , but you should be smart about it.
</documents>

and who should give me the joint signature code?
```

Target:

```text
Let me check the status for you.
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

### small_talk (20)

**`abcd:5598#21`** (small_talk; 0 chunks; 14 earlier turns not shown)

Last user message:

```text
No that will be all. Thank you.
```

Target:

```text
Thank you. Have a great day!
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

**`abcd:6126#17`** (small_talk; 0 chunks; 10 earlier turns not shown)

Last user message:

```text
no thank you
```

Target:

```text
Have a nice day
```

**`abcd:4732#14`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
That's all
Thanks
```

Target:

```text
Have a nice day
```

**`abcd:2484#19`** (small_talk; 0 chunks; 15 earlier turns not shown)

Last user message:

```text
Ok. Thanks for your help. No I don't need anything else. Have a good evening
```

Target:

```text
Thanks, you too!
```

**`abcd:9277#17`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
Thanks for you help, that's all I needed.
```

Target:

```text
Have a great day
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

**`abcd:5815#25`** (small_talk; 0 chunks; 18 earlier turns not shown)

Last user message:

```text
Thank you
That is all. Thanks for your help
```

Target:

```text
Have a good day.
```

**`abcd:8588#17`** (small_talk; 0 chunks; 10 earlier turns not shown)

Last user message:

```text
no that is all I need
```

Target:

```text
Have a great day!
```

**`abcd:2226#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
that is all
thank you
```

Target:

```text
Have a nice day
```

**`abcd:3860#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
Okay, sounds good
that's all I needed to know
```

Target:

```text
have a good one!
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

**`abcd:7083#13`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
No.
```

Target:

```text
Have a good day.
```

**`abcd:2152#22`** (small_talk; 0 chunks; 15 earlier turns not shown)

Last user message:

```text
No that is it, thank you
```

Target:

```text
Have a good day.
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

**`multidoc2dial:9d5b50793c391af9dfa21cb201c4835d#16`** (small_talk; 0 chunks; 14 earlier turns not shown)

Last user message:

```text
ok thank you
```

Target:

```text
Bye
```

**`multidoc2dial:6272f4c7c2e47ac714ca58932734fde1#3`** (small_talk; 0 chunks; 2 earlier turns not shown)

Last user message:

```text
hi
```

Target:

```text
hi
```

**`abcd:3695#1`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
HEY HO!
```

Target:

```text
good afternoon, how can I help you?
```

**`abcd:2120#12`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
no that will be all, thank you
```

Target:

```text
Thank you, have a great day!
```

**`abcd:1165#38`** (small_talk; 0 chunks; 30 earlier turns not shown)

Last user message:

```text
that is all
```

Target:

```text
Have a great day
```

## Train/serve gap (read before trusting any number here)

- **k**: rows show k = 3 retrieved chunks (plus 1-2 distractors on grounded rows); production `/search/mop` returns the top 20 chunks of up to 1,024 tokens each (~20k tokens), and the agentic mode merges per-source sub-agents, so what the answering model sees in production is unknown (ADR-018 open item).
- **Layout**: `provisional-last-user-v0` is PROVISIONAL (docs in the last user message, `[n] title` + content, no url or date). OSCAR's real layout is not known; a change re-renders the rows (raw chunks are kept), never relabels them.
- **Supports beyond top-k**: 131 of 169 grounded rows (77.5%) show a gold section the retriever did not return (kept by owner decision: a grounded row has a supporting chunk by construction). MultiDoc2Dial BM25 recall@3 is ~0.20; production shows only what retrieval returns, so the pilot over-represents 'the answer is in the docs'.
- **Retriever**: MultiDoc2Dial BM25 over gov-services sections, not DevHub; chunk lengths and titles differ from production chunks.

## Open items

- **doc_id overlap train vs dev/eval** (gold articles of MultiDoc2Dial dialogues per split): articles by split {'dev': 262, 'eval': 234, 'train': 451}; dev articles also in train 262 (100.0%), eval articles also in train 234 (100.0%). Splits are by conversation, not by article, so eval measures new conversations over SEEN documents, not unseen documents.
- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + rag team).
- **Labels for dev and eval** (waiting on the owner): `--label-splits` (default `train`) is the code path; this sample labels train only, so MultiDoc2Dial dev/eval turns are skipped (`no_label`) and a full build without eval labels skips (never freezes) an empty grounded eval file.
- **not_covered chunks** (owner decision): an abstain row shows only chunks labelled `irrelevant` from an article (doc_id) other than every gold section's and every supports / partial chunk's (G.3 labels are about the reply, so a same-article chunk could still answer the question), else cross-domain fillers; customer turns that are no question or request are not used (`not_covered.nc_not_a_request`).
- **`[n]` inside chunk content**: MultiDoc2Dial sections carry their own link markers (`[1]`, `[10]`); they only reach the prompt (targets with a literal `[n]` are dropped), but they can be confused with the `[n]` chunk numbering.
- **Lineage of MultiDoc2Dial not_covered rows** (owner decision): `source` stays `multidoc2dial` (the prompt), `license` is the SPDX expression `Apache-2.0 AND MIT` (the target is an ABCD hold turn); the ABCD turn id is in `grounded/manifest.json` `hold_sources` and in the examples above.
