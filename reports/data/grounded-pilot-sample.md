# Grounded pilot: variants on the 300-turn label sample (tasks G.4, G.5)

Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is real human agent text; Claude only labelled chunks (G.3) and chose where `[n]` markers go in grounded train/dev targets (G.5, section Citations).

> **PROVISIONAL prompt layout** `provisional-last-user-v0` (sha256 `014c28c37862ac12...`): not OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).

## Run notes

- Indicative only: 300 labelled MultiDoc2Dial train turns (the merged G.3 stratified sample, seed 42) out of ~26k eligible; ratios and drop counts on this sample do not predict the full run. The full report (reports/data/grounded-pilot.md) follows the owner-approved full labelling and cite runs.
- Labels: no Claude call; read from the judge store judge-e16652f726ba8e14 (merged G.3 label spec) through a cache-only judge that fails on any miss; all 300 turns were in the store, 0 failures. Retrieval (local MultiDoc2Dial BM25) re-run with main's code.
- Citations: the real G.5 cite stage (claude_cli, subscription, store judge-1718b65845d24cb1) on this sample's grounded train rows only (cite limit 200 > 169 rows); the full cite run (--cite-all) was not run.
- ABCD (filler_source) conversations: the abcd rows of a cached full plain build's de-macro stage (clean, redact, de-macro done; no scores, because the score stage is not cached), read in a scratch script instead of re-running the plain build. In a real build they are the plain build's in-memory list after scoring, so min_score applies there.
- Only train turns are labelled (G.3), so dev and eval have no MultiDoc2Dial grounded or not_covered candidates and the per-split 60/20/20 mix trims them to zero rows. The grounded eval file is therefore empty here.
- min_grounded_share is far below 0.2 only because 300 of ~26k turns are labelled; the pilot build warns instead of refusing.
- Run: variants + cite 121 s (cite 119 s, 169 calls at 4-way concurrency); whole scratch run 180 s wall, 0.61 GB peak RSS, CPU only (no GPU).

## Settings

| setting | value |
|---|---|
| template | `provisional-last-user-v0` sha256 `014c28c37862ac126edb53ab7d5567425b72a7254330d021c805b857576234c9`, provisional True |
| retriever top_k (k per row) | 3 |
| not_covered MultiDoc2Dial min share (module constant) | 0.7 |
| max uses of one hold text per split (module constant) | 10 |
| identical small-talk exchanges kept per split | 3 |
| filler min chars / max target chars / max docs chars | 80 / 1000 / 12000 |
| student system sha256 | `e8e8ea4132f25e02...` |
| eval version | 1 |

## Rows by split and variant

| split | grounded | not_covered | small_talk |
|---|---|---|---|
| train | 169 | 53 | 56 |
| dev | 0 | 0 | 0 |
| eval | 0 | 0 | 0 |
| **all** | 169 | 53 | 56 |

Shares over all splits: grounded 60.8%, not_covered 19.1%, small_talk 20.1%.

Files:

| file | rows | by variant | sha256 |
|---|---|---|---|
| `grounded/eval/eval-grounded-v1.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/opsd/voice.jsonl` | 278 | {'grounded': 169, 'not_covered': 53, 'small_talk': 56} | `d81457dd337e` |
| `grounded/sft/dev.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/sft/train.jsonl` | 278 | {'grounded': 169, 'not_covered': 53, 'small_talk': 56} | `0a65652fface` |

## Domain x variant

Domain = MultiDoc2Dial domain of the conversation (`dmv`, `ssa`, `studentaid`, `va`) or `abcd`. ABCD-native `not_covered` rows show MultiDoc2Dial chunks retrieved for a retail message: **assumed irrelevant** (government docs vs a retail question), not labelled.

| domain (all splits) | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 13 | 51 |
| dmv | 46 | 11 | 2 |
| ssa | 41 | 10 | 0 |
| studentaid | 32 | 9 | 3 |
| va | 50 | 10 | 0 |

train:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 13 | 51 |
| dmv | 46 | 11 | 2 |
| ssa | 41 | 10 | 0 |
| studentaid | 32 | 9 | 3 |
| va | 50 | 10 | 0 |

## Drops by reason

Per turn, first failing rule. `md2d.*`: MultiDoc2Dial turns that are no candidate at all (`no_label`: the label stage did not cover the turn; `label_failed`: sent but no usable verdict; `history_not_user`: another agent turn comes right before). `grounded.*` / `not_covered.*`: why a labelled turn is no candidate of that variant (one turn can count in both). `abcd.*`: ABCD hold / small-talk turns that are no target under the plain rules (macro, short, hard flag, unscored, low score). `*.ratio_trim`: candidates left out to keep `grounded.variants`; `small_talk.duplicate`: identical exchanges over the cap.

| reason | turns |
|---|---|
| abcd.macro_target | 4010 |
| grounded.has_url | 1 |
| grounded.no_factual_claims | 57 |
| grounded.no_supports | 5 |
| grounded.unsupported_claims | 8 |
| md2d.history_not_user | 2069 |
| md2d.no_label | 26928 |
| not_covered.abcd_no_retrieval | 3 |
| not_covered.irrelevant_same_doc_removed | 14 |
| not_covered.nc_not_a_request | 31 |
| not_covered.no_factual_claims | 57 |
| not_covered.no_supports | 5 |
| not_covered.ratio_trim | 1671 |
| small_talk.duplicate | 26 |
| small_talk.ratio_trim | 659 |

## Domain-shortcut checks

| check | value |
|---|---|
| not_covered from MultiDoc2Dial (supports + partial removed) | 40 (75.5%) |
| not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks) | 13 (24.5%) |
| MultiDoc2Dial not_covered with in-domain chunks (labelled irrelevant, from an article other than every gold / supports / partial one) | 21 (52.5%) |
| MultiDoc2Dial not_covered with cross-domain fillers (no such in-domain chunk) | 19 (47.5%) |
| grounded rows topped up with cross-domain fillers (< distractors.min labelled irrelevant) | 57 (33.7%) |
| grounded rows whose supports chunk is a gold section the retriever did NOT return | 131 (77.5%) |
| small_talk from MultiDoc2Dial / ABCD | 5 / 51 |
| shown chunks containing a literal `[n]` in their content | 28 |

Chunks per row (a count that differs by variant would be a shortcut):

| variant | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| grounded | 0 | 0 | 120 | 41 | 5 | 3 |
| not_covered | 0 | 4 | 21 | 28 | 0 | 0 |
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
| `'Yes, I should be able to help with that\nOne moment please'` | 1 |
| `'Okay, let me see if I can help you with that.'` | 1 |
| `'Okay, one moment.'` | 1 |
| `'Oh no let me look into our system.'` | 1 |
| `"Ok, let's look into this for you"` | 1 |
| `"I'll be happy to check and see what we have. One moment please."` | 1 |

## Citations (G.5)

Grounded SFT train/dev targets get `[n]` markers from the G.5 citation stage, run after the final chunk shuffle (every kept row is checked with `cite.assert_matches` against its `rag_context`). Claude picks which sentence cites which `supports` chunk; code inserts the markers, so stripping them gives the real reply back. Eval references and OPSD prompts are not cited. Dropped rows are left out of the files.

|  | value |
|---|---|
| judge | claude_cli claude-opus-5-5 (CLI 2.1.340), spec `1718b65845d24cb1` |
| limit / cite_all | 200 / False |
| grounded train/dev rows / sent / cited / not sent | 169 / 169 / 169 / 0 |
| dropped by reason | none |
| markers per kept row (markers: rows) | {'1': 120, '2': 38, '3': 8, '4': 2, '6': 1} |
| sentences cited (kept rows) | 211 / 230 (91.7%) |
| wall seconds, thinking tokens | 119.3, 422 |

## min_grounded_share

Grounded SFT rows (train + dev) 169 / eligible MultiDoc2Dial agent turns (train + dev; customer message right before; not small talk) 25915 = **0.0065** vs `min_grounded_share` 0.2: UNDER the threshold (a full build refuses; a pilot warns). Of the eligible turns, 272 are labelled: grounded rows / labelled eligible turns = 62.1%.

Reading of spec 3.4 used here (owner decision, no contract change for now): 'a customer message precedes' means the message directly before the agent turn (only those turns can become rows), and the share counts train + dev (eval items are not training rows).

## Examples

Up to 20 seeded picks per variant (seed 1) from the train SFT rows (dev and eval rows when train has none). Shown as trained: the last user message (documents block + customer text) and the target; the system message is the shared student prompt (spec 2.6) and earlier turns are left out here.

### grounded (20)

**`multidoc2dial:87ede072b74cc25d47d964ce03e23aa7#13`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Still have questions?
If you have questions or need help understanding how to change your address and telephone number online , call our toll - free number a 1 - 800 - 772 - 1213 or visit your Social Security office. If you are deaf or hard of hearing , call our toll - free TTY number , 1 - 800 - 325 - 0778, between7 a.m. and 7 p.m. Monday through Friday.

[2] Social Security Credits
You must earn at least 40 Social Security credits to qualify for Social Security benefits. You earn Social Security credits when you work and pay Social Security taxes.
</documents>

yes
```

Target:

```text
call our toll - free number a 1 - 800 - 772 - 1213 or visit your Social Security office [1]
```

**`multidoc2dial:ef954c4adc9980b16b2c32391cb7eef0#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What original documents do I need?
If you do not have one of these specific documents or you cannot get a replacement for one of them within 10 days , we will ask to see other documents. Any documents submitted, including the following, must be current not expired and show your name, identifying information date of birth or age and preferably a recent photograph : Employee identification card ; School identification card ; Health insurance card not a Medicare card ; or U.S. military identification card.

[2] I am a non-U.S. citizen. Can I get federal student aid?
I am a non-U.S. citizen. Can I get federal student aid?
</documents>

I am a U.S. citizen. What documents will I need?
```

Target:

```text
If you don't have the documents required, you can use your employee ID card, but it must not be expired and it must include your date of birth [1].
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
Posttraumatic stress can happen after someone goes through a traumatic event such as combat , an assault , or a disaster  [2].
```

**`multidoc2dial:bef362e34e344b4f0dc496ee710b7f55#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What other ways can I apply?
You can also apply : By phone - Call us at 1 - 800 - 772 - 1213 from 7 a.m. to 7 p.m. Monday through Friday. If you are deaf or hard of hearing , you can call us at TTY 1 - 800 - 325 - 0778. In person - Visit your local Social Security office. Call first to make an appointment.

[2] A child with a disability
Social Security does not yet have an online application for Children s benefits. Visit Apply For Disability Benefits Child Under Age 18 to apply for your child.
</documents>

It's okay. Now, I am having problems with the internet in my house. Are there other ways besides online to apply for disability benefits?
```

Target:

```text
Yes, you can apply by calling us at 1-800-772-1213 from 7am to 7pm Monday through Friday [1].
```

**`multidoc2dial:e5be51029805225f0b5691f463fda9bf#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Order picture and professional plates[1]
You can order picture or professional plates for passenger vehicles, commercial vehicles and motorcycles.

[2] What other convictions might affect my aid?
If you have been convicted of a forcible or nonforcible sexual offense, and you are subject to an involuntary civil commitment upon completion of a period of incarceration for that offense , you cannot receive a Federal Pell Grant.
</documents>

Can you please tell me what other convictions can affect my eligibility for the financial aid?
```

Target:

```text
You cannot receive a Federal Pell Grant if you have been convicted of a forcible or non forcible sexual offense, and you are subject to an involuntary civil commitment upon completion of a period of incarceration for the said offense [2].
```

**`multidoc2dial:72f623274ac0b1c5a88a9e1b6ecb652b#11`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Sign in to your mySocial Security account and update your information
Creating a free my Social Security account takes less than 10 minutes, lets you change and update your information and gives you access to many other online services.

[2] Social Security Should Be Just One Part Of Your Retirement Plan
Social Security Should Be Just One Part Of Your Retirement Plan
</documents>

I know you just said something about it, but specifically what can i do there?
```

Target:

```text
You can change and update your information, besides giving you access to many other online services [1].
```

**`multidoc2dial:ecd4a4f8237745ad230635c00d13b698#1`** (grounded; 2 chunks; 0 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Social Security Should Be Just One Part Of Your Retirement Plan
Social Security Should Be Just One Part Of Your Retirement Plan

[2] Benefits Planner
Social Security can provide you, your spouse, and other eligible members of your family with benefits : when you retire ; if you become disabled ; and when you die.
</documents>

Hello, I need information on how I can Plan benefits?
```

Target:

```text
It is noteworthy that Social Security can provide benefits to several of your relatives [2].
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
Well, certainly there is. IF you have a situation like that, both you and the seller must pass the form DTF-802, in order to get your taxes calculated by the DMV and be issued a payment receipt to you [1].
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
A statement of service signed by your commander , adjutant , or personnel officer showing this information [3]
```

**`multidoc2dial:6de8ba95f233318161bb0a9870870b30#13`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] I have a personalized picture plate, and want to replace it with a different picture plate. Can I keep my current personalized combination and use it on my new picture plate?
If the category of plate you want allows personalized combinations containing the number of characters on your current plates , you may have the combination on your new custom plates. Most picture plates require a $31.25 annual personalized fee in addition to the $31.25 custom plate fee. You must also pay a plate fee for the new plates , but you will get credit for the custom plate fees you already paid on your current registration.

[2] New picture plate developed for a group or organization
New picture plate developed for a group or organization
</documents>

How much is a picture plate per year?
```

Target:

```text
Most picture plates have a $ 31.25 annual personalized fee in addition to the $ 31.25 custom plate fee [1].
```

**`multidoc2dial:dfb09ff88455dbf97be77d1a73ed3f77#8`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Manage your pension benefits
Change your address on file with VAFind out how to change your address and other contact information in your VA.gov profile. This will update your information across several VA benefits and services.

[2] How do I obtain a title if I don't want a registration?
To apply for a title - only because of a, or for a vehicle you will register under the DMV , you may submit a Vehicle Registration / Title Application to any motor vehicle office.
</documents>

That's a start. And should I want to change my address, does it suffice if I do it in my online profile?
```

Target:

```text
Yes, changing your address in your online profile will update your information across several VA benefits and services [1].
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
Good. An don't worry, if we are unable to do that, will send you information to contact us [1].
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
Yes, dependent family members can get counseling services, training, and education benefits [1].
```

**`multidoc2dial:799b012f91059b59930d2dcb11597c4c#4`** (grounded; 3 chunks; 2 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] Order at a DMV office
Yes , but you can save yourself trip. It s faster and easier to do it online.

[2] If I remove a vehicle from the road, can I keep my personalized plates?
Yes. You can store your personalized plates at most DMV offices.

[3] If You Have a Repair Problem
First , attempt to resolve the issue with the management of the business. Keep a written record of all contacts with management in addition to details about the repair. Copies of work orders and invoices are proof of your attempts to resolve the problem . If a satisfactory resolution is not reached and you wish to file a complaint, you must submit a Vehicle Safety Complaint Report PDF [1] [1] along with any supporting documents to the DMV Consumer & Facilities Services Complaint Unit. To submit electronically , download the complaint report available at the link above to your personal device. Attach and then email the completed report as well as any supporting documents to [email protected] [2]. Please note that DMV staff will communicate with you through email.
</documents>

yes i tried
```

Target:

```text
To submit electronically, download the available complaint report at the link above to your personal device [3]. Attach and then email the full report as well as any supporting documents to protected email [3]. Email the entire report, as well as any supporting documents to protected email [3]. Please note that DMV staff will contact you by email [3].
```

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
we may pay you back only to the date we received your claim for additional disability for the dependent or , in some cases , up to a year before before this date  [1].
```

**`multidoc2dial:93500e1148c9612e092d4e6348b37442#5`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] How can I submit a complaint about how my college or career school is administering my financial aid?
IF: your school violated its own policy or federal regulations in its administration of the federal student aid programs for instance, if You believe your school calculated your eligibility for federal student grants, loans, or work - study incorrectly ;

[2] Refund Policies
Find out the school s tuition refund policy. If you enroll but never begin classes , you should get most of your money back. If you begin attending classes but leave before completing your course work , you might be able to get some of your money back. Also find out the school s return - of - aid policy. If you receive federal student aid except for Federal Work - Study and you withdraw from school , some of that money might have to be given back to the source by you or by your school. Even if you don t finish your course work , you ll have to repay the loan funds you received, minus any student loan funds your school has returned to the U.S. Department of Education. Learn more about repaying federal student loans.
</documents>

What is the refund policy if I stop attending classes before completing my course work?
```

Target:

```text
If you begin attending classes but leave before completing your course work, you might be able to get some of your money back [2].
```

**`multidoc2dial:ae63161a1d93c8c2c5d890fbafb44e97#13`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Veterans Affairs
Veterans Affairs

[2] How do I get these benefits?
You ll need to file a claim for disability compensation. When you file , you ll have to provide evidence supporting documents like a doctor s report or medical test results showing that your disability prevents you from holding down a steady job. We ll also review your work and education history. Example : A Veteran has a service - connected heart condition and a 60% disability rating. She was still able to work until last year when she began to get chest pain when doing anything physical, like walking or lifting boxes. Her doctor told her to retire as soon as possible. She filed a claim for more disability compensation. We reviewed her work and education history and agreed that she was individually unemployable because of her service - connected disability. So we increased her disability compensation to the same rate as a 100% disabled Veteran.
</documents>

How do I get these benefits?
```

Target:

```text
You ll need to file a claim for disability compensation [2]. you ll have to provide evidence supporting documents like a doctor s report or medical test results showing that your disability prevents you from holding down a steady job [2]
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
You can read all the information you need on our publications [1][3].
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
If you get stuck on a question you can skip it and go back later [2]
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
Then you could also use a phone bill, electricity/gas bill, water bill or cable bill or divorce papers [2].
```

### not_covered (20)

**`multidoc2dial:d11b9fb52ee340d4abedb77161f4672e#15`** (not_covered; 3 chunks; 14 earlier turns not shown; k 3; distractor ids 0; removed ids 1; target = ABCD hold turn `abcd:8803#10`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] You MUST bring to the office the following original or certified proof documents:
The application process also requires the DMV to take a new photo.

[2] You must renew at a DMV office if you
You must renew at a DMV office if you

[3] You must renew at a DMV office
You must renew at a DMV office
</documents>

The whole process must be done at the office?
```

Target:

```text
Just a minute while I search our system for you.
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

**`abcd:4106#11`** (not_covered; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] How much do I need to pay?
Example 1 : If your insurance lapse is 25 days , you may pay a civil penalty of $200 $8 per day for 25 days and not turn in your plates , or you must surrender your plates and serve a registration suspension of 25 days.

[2] Topic:
More Info [8 ]

[3] How much do I need to pay?
Example 2 : If your insurance lapse is 90 days , you may pay a total penalty of $900 $8 per day for the first 30 days = $240; plus $10 per day for 31 days to 60 = $300; plus $12 per day for days 61 - 90 = $360 and not turn in your plates ; or you must surrender your plates and serve a registration suspension of 90 days
</documents>

I need 8 more days.
```

Target:

```text
No problem. Please give me a moment to set that up for you.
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

**`multidoc2dial:ccbeba9124a93cbda98f238237111037#1`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 3; removed ids 4; target = ABCD hold turn `abcd:7230#11`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] IT Standards Library
The IT Standards Library offers pertinent references for those who do or would like to do business with Federal Student Aid. Documents selected for the library , however , may not encompass all of the documentation or references necessary to perform work for Federal Student Aid. The library includes material in three broad categories : U.S. Department of Education Specific Resources Federal Student Aid Specific Resources Select Federal Standards and Guidelines

[2] What if I have trouble repaying my loan?
If you are unable to make your scheduled loan payments , contact your loan servicer immediately. Your loan servicer can help you understand your options for keeping your loan in good standing. For example , you may wish to change your repayment plan to lower your monthly payment or request a deferment or forbearance that allows you to temporarily stop or lower the payments on your loan. Learn more about deferment or forbearance options.

[3] Can I have my title certificate sent to an address different from my registration?
No. The DMV sends the title certificate to the mailing address on your registration application. The DMV cannot send the title certificate to another address.
</documents>

How do I change my GI Bill school or program?
```

Target:

```text
Sure thing one moment.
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

**`multidoc2dial:8088d751b894f2639cc8573f18226d15#1`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 3; removed ids 4; target = ABCD hold turn `abcd:3696#4`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] How do I access VA services for PTSD?
Once you ve signed up : If you have a VA primary care provider , talk to them about your concerns. Your provider can help you figure out if you have PTSD and can offer treatment and support as needed. If you don t have a VA primary care provider or have never been seen in a VA hospital or clinic : Call our general information hotline at 800 - 827 - 1000, or Contact your local VA medical center , or Contact a VA PTSD program near you

[2] What effect does point reduction have on my license and driving record?
If your license has already been revoked or suspended , the point reduction will not affect that action. If a violation hearing has already been scheduled , the point reduction will not affect that action.

[3] Title Branding
" IMPORTANT : THIS VEHICLE WAS RETURNED TO THE MANUFACTURER OR DEALER BECAUSE IT DID NOT CONFORM TO ITS WARRANTY. "
</documents>

Hello, I wonder what happens if I am already receiving help?
```

Target:

```text
Yes, I should be able to help with that
One moment please
```

**`abcd:10111#8`** (not_covered; 3 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] Creating a MyDMV account[1]
If you already have an NY.gov ID username when you sign up for a MyDMV account , your MyDMV account will be associated with your current NY.gov ID username. You will not need to create a new username.

[2] What is an escrow account?
An escrow account is an alternative to sending a check or money order for each DMV transaction. You deposit money into the escrow account , and then the account is debited to pay for the transaction.

[3] MyDMV Account Terms of Service[1]
In order to unlock your account you must contact NY.gov, as instructed, and provide the necessary information.
</documents>

my account ID is V2PAKNUEGK
and the order # is 9369661415
```

Target:

```text
Thank you!
Let me check the system to see if this was an error.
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

**`abcd:4430#2`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 0; removed ids 0)

Last user message:

```text
<documents>
[1] Hi
Hi

[2] What do I need to know before I apply?
What do I need to know before I apply?

[3] What do I need to know before I apply?
What do I need to know before I apply?
</documents>

Hi! I was planning to make a purchase but before I do that I wanted to know about the return policy
```

Target:

```text
Sure, I'll give you the information
one moment please
```

**`multidoc2dial:9a44a33c1cf3ee36fe59a0b434dfb0c3#9`** (not_covered; 1 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:10553#8`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What if I defaulted on my student loan but now I want to get more federal student aid?
You ll need to get out of default before you can receive aid again.
</documents>

Really, it's kind of obvious. Is there anything else I need to do or fill out before I can get my loan?
```

Target:

```text
Ok, let's look into this for you
```

**`multidoc2dial:555c4544333010bf972eef872bb74fa9#5`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 2; removed ids 4; target = ABCD hold turn `abcd:4965#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What is a TEACH Grant?
Before receiving a TEACH Grant , you must complete : TEACH Grant Initial and Subsequent Counseling and An Agreement to Serve ATS.

[2] Perkins Loan Discharge
Under certain conditions , your Perkins Loan may be discharged. When your loan is discharged , it means that you are no longer obligated to pay back your loan. Conditions that may lead to discharge include the following : Bankruptcy Death School closure Service-connected disability (veterans) Spouse of a victim of the events of 9/11 Total and permanent disability
</documents>

I have another question about protection features. I am deaf, is there a TTY number to call?
```

Target:

```text
not problem
one moment please
```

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

**`multidoc2dial:669ac1ee24e26f7ba26548699c623c70#9`** (not_covered; 1 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 3; target = ABCD hold turn `abcd:2851#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Creating a MyDMV account[1]
You must have your New York State driver license , permit or non - driver ID 1 your Social Security Number SSN the ZIP code currently on your New York State driver license, permit or non - driver ID record 2
</documents>

Is this all new with the signing in and code?
```

Target:

```text
Great, let me look into that for you.
```

**`multidoc2dial:63cd99b14840063d1d8202f306b15186#12`** (not_covered; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 3; removed ids 4; target = ABCD hold turn `abcd:3788#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] Can I drive in New York State with a learner permit, junior learner or junior driver license from another state?
the New York State general learner permit restrictions [2] and , if you are under age 18 , the regional junior learner permit and junior driver license restrictions explained on these pages

[2] Gainful Employment Information
Subpart Q of the Student Assistance General Provisions establishes Debt - to - Earnings rates D / E rates to determine whether a gainful employment GE program prepares students for gainful employment in a recognized occupation. A D / E rate is based on the typical loan debt and earnings of a cohort of the program s former students who completed the program, usually those who completed during a two - year period concluding two years prior to the D / E rate calculation year. This delay is to account for the ramping up of the students earnings upon completion of the program.

[3] Accelerated benefits for terminally ill policyholders
If you re a Veteran , have your doctor fill out their part of the form, then send the completed form to :
</documents>

Can you explain what is the Starter Kit for disabled children?
```

Target:

```text
Well let me look that up for you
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

**`multidoc2dial:7e217b70f052bd3501746d30583169a5#11`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 2; target = ABCD hold turn `abcd:5118#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] What is non-need-based aid and how does my school figure out how much I ll get?
The following are the non - need - based federal student aid programs : Direct Unsubsidized Loan Federal PLUS Loan Teacher Education Access for College and Higher Education TEACH Grant

[2] Are you a student? A parent? An adult thinking about going back to school? Want to know how to prepare for college or career school?
Are you a student? A parent? An adult thinking about going back to school? Want to know how to prepare for college or career school?
</documents>

Oh right, Seem kinda obvious. Lastly, going back to the TEACH counselling, What do need to access that?
```

Target:

```text
Okay, let me see if I can help you with that.
```

**`multidoc2dial:e3fa19f1bd63fd323001a10f9ff04d15#8`** (not_covered; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 3; target = ABCD hold turn `abcd:1888#2`; license `Apache-2.0 AND MIT`)

Last user message:

```text
<documents>
[1] How much funding you ll receive through the program
The school charges $10,000 per year for in - state tuition and fees, but $16,000 per year for out - of - state tuition and fees.

[2] If I can t get VA dental care benefits, can I get help buying dental insurance?
You may be able to buy dental insurance at a reduced cost through the VA Dental Insurance Program VADIP if you meet at least one of the requirements listed below.
</documents>

Is there an annual recertification requirement for my Income-Driven Repayment Plan?
```

Target:

```text
Okay, one moment.
```

### small_talk (20)

**`abcd:5590#22`** (small_talk; 0 chunks; 13 earlier turns not shown)

Last user message:

```text
no, that's it
```

Target:

```text
Thank you and have a good day.
```

**`abcd:8459#10`** (small_talk; 0 chunks; 6 earlier turns not shown)

Last user message:

```text
Ok great thanks
```

Target:

```text
Is there anything else for you today?
```

**`abcd:7794#23`** (small_talk; 0 chunks; 14 earlier turns not shown)

Last user message:

```text
Okay, thank you
```

Target:

```text
you're welcome. can I help with anything else?
Have a great day
```

**`abcd:4613#2`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
Hello
```

Target:

```text
Hello
How may I help you today?
```

**`abcd:2723#16`** (small_talk; 0 chunks; 9 earlier turns not shown)

Last user message:

```text
that is all, thank you for the help
```

Target:

```text
You're welcome, have a great one!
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

**`abcd:8201#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
thats all ! thanks!
```

Target:

```text
Thanks. Have a good day.
```

**`abcd:6815#1`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
Hello
```

Target:

```text
Hi, how are you doing?
```

**`abcd:8703#15`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
That is all. Thank you
Appreciate your help
```

Target:

```text
Have a great day!
You're welcome!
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

**`abcd:3958#25`** (small_talk; 0 chunks; 18 earlier turns not shown)

Last user message:

```text
no that's all hon thanks for being so helpful!
```

Target:

```text
My pleasure, have a great day!
```

**`abcd:8816#9`** (small_talk; 0 chunks; 5 earlier turns not shown)

Last user message:

```text
Okay, that sounds good
```

Target:

```text
Is there anything else you would like to know?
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

**`abcd:2293#1`** (small_talk; 0 chunks; 0 earlier turns not shown)

Last user message:

```text
hi
```

Target:

```text
Hi! thank you for contact us today. How may I help you
```

**`abcd:9650#9`** (small_talk; 0 chunks; 5 earlier turns not shown)

Last user message:

```text
Thank you so much
```

Target:

```text
No problem, is there anything else you need?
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

**`abcd:3884#18`** (small_talk; 0 chunks; 12 earlier turns not shown)

Last user message:

```text
no that was it thanks so much!
```

Target:

```text
Thank you, have a good day
```

**`abcd:1724#23`** (small_talk; 0 chunks; 16 earlier turns not shown)

Last user message:

```text
Have a great idea!
```

Target:

```text
Thank you, you too
```

**`abcd:1352#8`** (small_talk; 0 chunks; 4 earlier turns not shown)

Last user message:

```text
thank you!
```

Target:

```text
You're welcome. Is there anything else?
```

## Train/serve gap (read before trusting any number here)

- **k**: rows show k = 3 retrieved chunks (plus 1-2 distractors on grounded rows); production `/search/mop` returns the top 20 chunks of up to 1,024 tokens each (~20k tokens), and the agentic mode merges per-source sub-agents, so what the answering model sees in production is unknown (ADR-018 open item).
- **Layout**: `provisional-last-user-v0` is PROVISIONAL (docs in the last user message, `[n] title` + content, no url or date). OSCAR's real layout is not known; a change re-renders the rows (raw chunks are kept), never relabels them.
- **Supports beyond top-k**: 131 of 169 grounded rows (77.5%) show a gold section the retriever did not return (kept by owner decision: a grounded row has a supporting chunk by construction). MultiDoc2Dial BM25 recall@3 is ~0.20; production shows only what retrieval returns, so the pilot over-represents 'the answer is in the docs'.
- **Retriever**: MultiDoc2Dial BM25 over gov-services sections, not DevHub; chunk lengths and titles differ from production chunks.

## Open items

- **doc_id overlap train vs dev/eval** (gold articles of MultiDoc2Dial dialogues per split): articles by split {'dev': 262, 'eval': 234, 'train': 451}; dev articles also in train 262 (100.0%), eval articles also in train 234 (100.0%). Splits are by conversation, not by article, so eval measures new conversations over SEEN documents, not unseen documents.
- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + rag team).
- **Labels for dev and eval** (waiting on the owner): G.3 labels train turns only; MultiDoc2Dial dev/eval turns are skipped (`no_label`), and the per-split mix then trims dev and eval to the variants that have candidates. The full labelling run should include dev + eval turns.
- **not_covered chunks** (owner decision): an abstain row shows only chunks labelled `irrelevant` from an article (doc_id) other than every gold section's and every supports / partial chunk's (G.3 labels are about the reply, so a same-article chunk could still answer the question), else cross-domain fillers; customer turns that are no question or request are not used (`not_covered.nc_not_a_request`).
- **`[n]` inside chunk content**: MultiDoc2Dial sections carry their own link markers (`[1]`, `[10]`); they only reach the prompt (targets with a literal `[n]` are dropped), but they can be confused with the `[n]` chunk numbering.
- **Lineage of MultiDoc2Dial not_covered rows** (owner decision): `source` stays `multidoc2dial` (the prompt), `license` is the SPDX expression `Apache-2.0 AND MIT` (the target is an ABCD hold turn); the ABCD turn id is in `grounded/manifest.json` `hold_sources` and in the examples above.
