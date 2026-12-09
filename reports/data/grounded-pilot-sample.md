# Grounded pilot: variants on the 300-turn label sample (task G.4)

Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is real human agent text; Claude only labelled chunks (G.3). Grounded targets carry no `[n]` markers yet (G.5 inserts them through the `cite` hook).

> **PROVISIONAL prompt layout** `provisional-last-user-v0` (sha256 `014c28c37862ac12...`): not OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).

## Run notes

- Indicative only: 300 labelled MultiDoc2Dial train turns (the merged G.3 stratified sample, seed 42) out of ~26k eligible; ratios and drop counts on this sample do not predict the full run. The full report (reports/data/grounded-pilot.md) follows the owner-approved full labelling run.
- No Claude call: labels were read from the judge store judge-e16652f726ba8e14 (the merged G.3 label spec) through a cache-only judge that fails on any miss; all 300 turns were in the store, 0 failures. Retrieval (local MultiDoc2Dial BM25) was re-run with main's code.
- ABCD (filler_source) conversations: the abcd rows of a cached full plain build's de-macro stage (clean, redact, de-macro done; no scores, because the score stage is not cached), read in a scratch script instead of re-running the plain build. In a real build they are the plain build's in-memory list after scoring, so min_score applies there.
- Only train turns are labelled (G.3), so dev and eval have no MultiDoc2Dial grounded or not_covered candidates and the per-split 60/20/20 mix trims them to zero rows. The grounded eval file is therefore empty here.
- min_grounded_share is far below 0.2 only because 300 of ~26k turns are labelled; the pilot build warns instead of refusing. The share over the labelled eligible turns is shown below.
- Run: variants stage 1.8 s; whole scratch run (retrieve + cached labels + variants) 61 s wall, 0.60 GB peak RSS, CPU only (no GPU).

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
| train | 170 | 54 | 57 |
| dev | 0 | 0 | 0 |
| eval | 0 | 0 | 0 |
| **all** | 170 | 54 | 57 |

Shares over all splits: grounded 60.5%, not_covered 19.2%, small_talk 20.3%.

Files:

| file | rows | by variant | sha256 |
|---|---|---|---|
| `grounded/eval/eval-grounded-v1.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/opsd/voice.jsonl` | 281 | {'grounded': 170, 'not_covered': 54, 'small_talk': 57} | `4d76eaf08416` |
| `grounded/sft/dev.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/sft/train.jsonl` | 281 | {'grounded': 170, 'not_covered': 54, 'small_talk': 57} | `c5adbd394520` |

## Domain x variant

Domain = MultiDoc2Dial domain of the conversation (`dmv`, `ssa`, `studentaid`, `va`) or `abcd`. ABCD-native `not_covered` rows show MultiDoc2Dial chunks retrieved for a retail message: **assumed irrelevant** (government docs vs a retail question), not labelled.

| domain (all splits) | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 14 | 52 |
| dmv | 47 | 10 | 2 |
| ssa | 41 | 10 | 0 |
| studentaid | 32 | 10 | 3 |
| va | 50 | 10 | 0 |

train:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 14 | 52 |
| dmv | 47 | 10 | 2 |
| ssa | 41 | 10 | 0 |
| studentaid | 32 | 10 | 3 |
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
| not_covered.no_factual_claims | 57 |
| not_covered.no_supports | 5 |
| not_covered.ratio_trim | 1670 |
| small_talk.duplicate | 26 |
| small_talk.ratio_trim | 658 |

## Domain-shortcut checks

| check | value |
|---|---|
| not_covered from MultiDoc2Dial (supports + partial removed) | 40 (74.1%) |
| not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks) | 14 (25.9%) |
| MultiDoc2Dial not_covered using the cross-domain filler fallback (no chunk labelled irrelevant) | 14 (35.0%) |
| grounded rows topped up with cross-domain fillers (< distractors.min labelled irrelevant) | 61 (35.9%) |
| grounded rows whose supports chunk is a gold section the retriever did NOT return | 131 (77.1%) |
| small_talk from MultiDoc2Dial / ABCD | 5 / 52 |
| shown chunks containing a literal `[n]` in their content | 30 |

Chunks per row (a count that differs by variant would be a shortcut):

| variant | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| grounded | 0 | 0 | 122 | 39 | 6 | 3 |
| not_covered | 0 | 4 | 20 | 30 | 0 | 0 |
| small_talk | 57 | 0 | 0 | 0 | 0 | 0 |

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
| `'Sure thing, just a minute.'` | 1 |
| `'Okay, give me a second.'` | 1 |
| `'certainly\nhold on just a moment'` | 1 |
| `"Sure, I'll give you the information\none moment please"` | 1 |
| `'Yes, I should be able to help with that\nOne moment please'` | 1 |
| `'Okay, let me see if I can help you with that.'` | 1 |
| `'I am checking with the system to see what is going on.'` | 1 |
| `'Okay, one moment.'` | 1 |
| `'Oh no let me look into our system.'` | 1 |

## min_grounded_share

Grounded SFT rows (train + dev) 170 / eligible MultiDoc2Dial agent turns (train + dev; customer message right before; not small talk) 25915 = **0.0066** vs `min_grounded_share` 0.2: UNDER the threshold (a full build refuses; a pilot warns). Of the eligible turns, 272 are labelled: grounded rows / labelled eligible turns = 62.5%.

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
call our toll - free number a 1 - 800 - 772 - 1213 or visit your Social Security office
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

**`multidoc2dial:fa8639448ad94d09d951d98b8e3c4353#6`** (grounded; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] DIC eligibility for survivors of Blue Water Navy Vietnam Veterans
Veterans who served on a Blue Water Navy vessel offshore of the Republic of Vietnam, or on another U.S. Navy or Coast Guard ship operating in the coastal waterways of Vietnam between January 9 , 1962, and May 7 , 1975, are now entitled to a presumption of service connection for illnesses related to Agent Orange exposure. This is a result of Public Law 116 - 23, also known as the Blue Water Navy Vietnam Veterans Act of 2019.

[2] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</documents>

yes
tell me the DIC eligibility information
```

Target:

```text
Veterans who served on a Blue Water Navy vessel offshore of the Republic of Vietnam , or on another U.S. Navy or Coast Guard ship operating in the coastal waterways of Vietnam between January 9 , 1962 , and May 7 , 1975 , are now entitled to a presumption of service connection for illnesses related to Agent Orange exposure . This is a result of Public Law 116 - 23 , also known as the Blue Water Navy Vietnam Veterans Act of 2019 .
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
Yes, you can apply by calling us at 1-800-772-1213 from 7am to 7pm Monday through Friday.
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
You can change and update your information, besides giving you access to many other online services.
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

**`multidoc2dial:f22ac5097725304bb81e22c645d43dd6#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Estimate trailer and boat registration fees
Trailer and boat registration fees are calculated differently. You can t use the online service to estimate them. See register a trailer [6], or register a boat [7] for how to estimate these registration fees. Metropolitan Commuter Transportation District You don t need to pay sales tax when you register if you show DMV acceptable proof that you paid the sales tax when you bought the vehicle, or if the registration is tax exempt. See sales tax information [2].

[2] Number Of Credits Needed For Disability Benefits
The following table shows how many years of work credits you need to meet the duration of work test based on your age when your disability began. For the duration of work test , your work does not have to fall within a certain period. The table only provides an estimate of how many work credits you need. It does not cover all situations. If you are statutorily blind , you must only meet the duration of work test. When statutory blindness is involved , there is not a recent work test requirement.
</documents>

Is there a way to estimate boat registration fees online?
```

Target:

```text
At this time, you are not able to estimate fees online for boats or trailers.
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
Most picture plates have a $ 31.25 annual personalized fee in addition to the $ 31.25 custom plate fee.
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

**`multidoc2dial:32ae0a8871ed16a516fd7930d55e0305#3`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Student loan deferment allows you to temporarily stop making payments.
With deferment , you won t have to make a payment. However , you probably won t be making any progress toward forgiveness or paying back your loan. As an alternative , consider income - driven repayment.

[2] Have you been told you can t get federal student aid any longer?
Have you been told you can t get federal student aid any longer?
</documents>

Are there any other alternatives to consider?
```

Target:

```text
Actually yes, there is an income-driven repayment plan that you should consider.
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
To submit electronically, download the available complaint report at the link above to your personal device. Attach and then email the full report as well as any supporting documents to protected email. Email the entire report, as well as any supporting documents to protected email. Please note that DMV staff will contact you by email.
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
we may pay you back only to the date we received your claim for additional disability for the dependent or , in some cases , up to a year before before this date .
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
If you begin attending classes but leave before completing your course work, you might be able to get some of your money back.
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
You ll need to file a claim for disability compensation. you ll have to provide evidence supporting documents like a doctor s report or medical test results showing that your disability prevents you from holding down a steady job
```

**`multidoc2dial:4051279d4e3340f7e422b18276439549#11`** (grounded; 4 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] How To Apply
Applying online is the easiest way to complete your application at a time that works for you, without a trip to the Social Security office. You can also apply by phone or at a Social Security office. This section will tell you about the different options.

[2] You Can Apply For Retirement Benefits Or Medicare
The easiest and quickest way to apply for retirement, spouse's, ex - spouse's, or Medicare benefits is to apply online.

[3] Summary of what you need
that the NY State sales tax was paid or proof of the purchase price of the ATV 1 proof

[4] You Can Apply For Retirement Benefits Or Medicare
The easiest and quickest way to apply for retirement, spouse's, ex - spouse's, or Medicare benefits is to apply online.
</documents>

Whats the easiest way to apply?
```

Target:

```text
The easiest and quickest way to apply is online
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

**`multidoc2dial:c9f18d4941c996aaefee60a1a2ce4ae2#6`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 2)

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

**`multidoc2dial:a9d55878b5314c1e3d166257dbb581dc#14`** (not_covered; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] Is it true that drug convictions might affect my ability to get federal student aid?
Yes ; your eligibility might be suspended if the offense occurred while you were receiving federal student aid grants, loans, or work - study. When you complete the FAFSA form , you will be asked whether you had a drug conviction for an offense that occurred while you were receiving federal student aid. If the answer is yes , you will be provided a worksheet to help you determine whether your conviction affects your eligibility for federal student aid.

[2] Is it true that drug convictions might affect my ability to get federal student aid?
Is it true that drug convictions might affect my ability to get federal student aid?
</documents>

Yes I might just need to.
```

Target:

```text
Sure thing, just a minute.
```

**`multidoc2dial:c2ce7ec8fd3d271324dfab8245b5cc5b#12`** (not_covered; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 3; removed ids 4)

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

**`multidoc2dial:a9a3fb6863eb980d800732db55b0caef#10`** (not_covered; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 2)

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

**`multidoc2dial:b80a077de8be8e057203d837b9d514dc#3`** (not_covered; 3 chunks; 2 earlier turns not shown; k 3; distractor ids 3; removed ids 3)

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

**`multidoc2dial:7e217b70f052bd3501746d30583169a5#11`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 2)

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

**`multidoc2dial:a098bf471417f21f8a3545498fdf0bb2#8`** (not_covered; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 4)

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

**`multidoc2dial:956caa5d49c13b02c7b8ff303d02536e#1`** (not_covered; 3 chunks; 0 earlier turns not shown; k 3; distractor ids 3; removed ids 4)

Last user message:

```text
<documents>
[1] How do I apply?
First , you ll need to apply for the VET TEC program by filling out an Application for Veteran Employment Through Technology Education Course VA Form 22 - 0994.

[2] Direct PLUS Loan Application for ParentsWilliam D. Ford Federal Direct Loan ProgramFederal Direct PLUS Loan Request for Supplemental Information
Your school will tell you what loans, if any, you are eligible to receive. If you have questions regarding your loan eligibility, the next steps in the processing of your loan, when the loan will be disbursed paid out, or no longer wish to receive the loan , contact your school's financial aid office.

[3] Medical care for volunteers involved in chemical and biological testing
If you have questions or need help getting medical care : Visit the U.S. Army web page , or Call 800 - 984 - 8523
</documents>

Hello, I want to know about county use taxes and supplemental fees.
```

Target:

```text
I'm going to write up a report about the slow loading speeds.
Give me one moment.
```

**`multidoc2dial:456afc173770670e8bd911ac98e882b4#7`** (not_covered; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 2; removed ids 4)

Last user message:

```text
<documents>
[1] Switch my current plan to a new plan
If you are currently enrolled in an income - driven repayment plan and would like to switch to another income - driven repayment plan.

[2] To apply, you must provide proof of an honorable discharge
* If your license or permit was issued before October 30 , 2017 and is not Enhanced , you have a Standard document.
</documents>

When I am working how would I proceed if I need to change my name?
```

Target:

```text
Sure, one moment.
```

**`multidoc2dial:d11b9fb52ee340d4abedb77161f4672e#15`** (not_covered; 3 chunks; 14 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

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

**`multidoc2dial:62b1ec3760e7be9a27ed5aa2ae76e3e9#9`** (not_covered; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] Information for Advocates, Attorneys, and Third Parties
Information for Advocates, Attorneys, and Third Parties

[2] Information for Advocates, Attorneys, and Third Parties
Information for Advocates, Attorneys, and Third Parties
</documents>

Will my information be shared with third parties?
```

Target:

```text
Thanks. One moment while i get you set up.
```

**`multidoc2dial:5c89beaf1d2ae87c1b26e8cdf0798dc6#3`** (not_covered; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] If I remove a vehicle from the road, can I keep my personalized plates?
Yes. You can store your personalized plates at most DMV offices.

[2] Will the DMV accept copies or faxes of my Insurance Identification Card?
Yes. However , the DMV will not accept a card if the DMV barcode reader cannot read scan the barcode.
</documents>

yes
```

Target:

```text
Ok let me check the error.
```

**`multidoc2dial:7860f5d4efeb502acd69ef13b19b5439#11`** (not_covered; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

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

**`multidoc2dial:7d7826a53b6c0432587b577e9959490c#7`** (not_covered; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 3; removed ids 3)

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

**`multidoc2dial:e3fa19f1bd63fd323001a10f9ff04d15#8`** (not_covered; 1 chunks; 6 earlier turns not shown; k 3; distractor ids 0; removed ids 3)

Last user message:

```text
<documents>
[1] What types of federal student loans can I repay under an income-driven repayment plan?
What types of federal student loans can I repay under an income-driven repayment plan?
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

**`abcd:823#13`** (small_talk; 0 chunks; 9 earlier turns not shown)

Last user message:

```text
ok great thanks so much for your help!
```

Target:

```text
Thank you for the quesiton.
```

**`abcd:7564#14`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
okay, thank you for your help
```

Target:

```text
Is there anything else I cna do for you?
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

**`abcd:8869#13`** (small_talk; 0 chunks; 8 earlier turns not shown)

Last user message:

```text
No thank you, have a good day
```

Target:

```text
Thank you, you too!
```

**`abcd:7953#13`** (small_talk; 0 chunks; 7 earlier turns not shown)

Last user message:

```text
No, that's it. Thank you for your kindness.
```

Target:

```text
You're welcome, hope everything works out for you soon.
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

**`abcd:8201#17`** (small_talk; 0 chunks; 11 earlier turns not shown)

Last user message:

```text
thats all ! thanks!
```

Target:

```text
Thanks. Have a good day.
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

**`multidoc2dial:9d5b50793c391af9dfa21cb201c4835d#16`** (small_talk; 0 chunks; 14 earlier turns not shown)

Last user message:

```text
ok thank you
```

Target:

```text
Bye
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
- **Supports beyond top-k**: grounded rows also show gold sections the retriever did not return (count above), because MultiDoc2Dial BM25 recall@3 is ~0.20. Production shows only what retrieval returns, so the pilot over-represents 'the answer is in the docs'.
- **Retriever**: MultiDoc2Dial BM25 over gov-services sections, not DevHub; chunk lengths and titles differ from production chunks.

## Open items

- **doc_id overlap train vs dev/eval** (gold articles of MultiDoc2Dial dialogues per split): articles by split {'dev': 262, 'eval': 234, 'train': 451}; dev articles also in train 262 (100.0%), eval articles also in train 234 (100.0%). Splits are by conversation, not by article, so eval measures new conversations over SEEN documents, not unseen documents.
- **OSCAR `/search/mop` field gap**: production returns only `{title, url, content}`: no tags, `docId`, domain or dates, so the doc_id dedupe, the access-safety tag rules and per-domain reporting cannot run on production chunks (Phase 0 decision, owner + rag team).
- **Labels for dev and eval**: G.3 labels train turns only; MultiDoc2Dial dev/eval turns are skipped (`no_label`), and the per-split mix then trims dev and eval to the variants that have candidates. The full labelling run should include dev + eval turns.
- **'irrelevant' is judged against the reply, not the question** (G.3 rubric): a MultiDoc2Dial not_covered row can keep a chunk that partly answers the customer's question while the real reply used another one, so the model learns to hold when the docs partly cover the question. Options: a question-relevance label in G.3, or cross-domain fillers only for not_covered. Also, the customer turn of such a row is not always a question (e.g. 'Yes I might just need to.').
- **`[n]` inside chunk content**: MultiDoc2Dial sections carry their own link markers (`[1]`, `[10]`); they only reach the prompt (targets with a literal `[n]` are dropped), but they can be confused with the `[n]` chunk numbering.
- **Lineage of MultiDoc2Dial not_covered rows**: the conversation is MultiDoc2Dial (`source`, `license` Apache-2.0) but the target is an ABCD hold turn (MIT); the hold turn's id is in `grounded/manifest.json` `hold_sources` (no row column for it).
