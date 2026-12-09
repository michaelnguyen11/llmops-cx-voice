# Grounded pilot: variants on the 300-turn label sample (task G.4)

Rows built by the variants stage (ADR-018, spec 2.2-2.4, 2.7). Every target is real human agent text; Claude only labelled chunks (G.3). Grounded targets carry no `[n]` markers yet (G.5 inserts them through the `cite` hook).

> **PROVISIONAL prompt layout** `provisional-last-user-v0` (sha256 `014c28c37862ac12...`): not OSCAR's production layout. A layout change re-renders these rows (new `vN`, retrain).

## Run notes

- Indicative only: 300 labelled MultiDoc2Dial train turns (the G.3 stratified sample, seed 42) out of ~26k eligible; ratios and drop counts on this sample do not predict the full run. The full report (reports/data/grounded-pilot.md) follows the owner-approved full labelling run.
- No Claude call: the G.3 cached verdicts (judge spec 10de3b3964a1f4a7, the pre-fix G.3 sample) were read from the G.3 scratch output. G.3 PR #36 is changing candidate order and verdict checks, so this report will be regenerated on the new sample.
- ABCD (filler_source) conversations: the abcd rows of a cached full plain build's de-macro stage (clean, redact, de-macro done; no scores, because the score stage is not cached), read in a scratch script instead of re-running the plain build. In a real build they are the plain build's in-memory list after scoring, so min_score applies there.
- Only train turns are labelled (G.3), so dev and eval have no MultiDoc2Dial grounded or not_covered candidates and the per-split 60/20/20 mix trims them to zero rows. The grounded eval file is therefore empty here.
- min_grounded_share is far below 0.2 only because 300 of ~26k turns are labelled; the pilot build warns instead of refusing. Over the labelled eligible turns the share is shown below.
- Run: 8 s wall, 0.76 GB peak RSS (CPU only, no GPU).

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
| train | 171 | 54 | 57 |
| dev | 0 | 0 | 0 |
| eval | 0 | 0 | 0 |
| **all** | 171 | 54 | 57 |

Shares over all splits: grounded 60.6%, not_covered 19.1%, small_talk 20.2%.

Files:

| file | rows | by variant | sha256 |
|---|---|---|---|
| `grounded/eval/eval-grounded-v1.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/opsd/voice.jsonl` | 282 | {'grounded': 171, 'not_covered': 54, 'small_talk': 57} | `70c078bd1157` |
| `grounded/sft/dev.jsonl` | 0 | {} | `e3b0c44298fc` |
| `grounded/sft/train.jsonl` | 282 | {'grounded': 171, 'not_covered': 54, 'small_talk': 57} | `36e2b5f62f1d` |

## Domain x variant

Domain = MultiDoc2Dial domain of the conversation (`dmv`, `ssa`, `studentaid`, `va`) or `abcd`. ABCD-native `not_covered` rows show MultiDoc2Dial chunks retrieved for a retail message: **assumed irrelevant** (government docs vs a retail question), not labelled.

| domain (all splits) | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 14 | 52 |
| dmv | 48 | 10 | 2 |
| ssa | 41 | 11 | 0 |
| studentaid | 32 | 10 | 3 |
| va | 50 | 9 | 0 |

train:

| domain | grounded | not_covered | small_talk |
|---|---|---|---|
| abcd | 0 | 14 | 52 |
| dmv | 48 | 10 | 2 |
| ssa | 41 | 11 | 0 |
| studentaid | 32 | 10 | 3 |
| va | 50 | 9 | 0 |

## Drops by reason

Per turn, first failing rule. `md2d.*`: MultiDoc2Dial turns that are no candidate at all (`no_label`: the label stage did not cover the turn; `label_failed`: sent but no usable verdict; `history_not_user`: another agent turn comes right before). `grounded.*` / `not_covered.*`: why a labelled turn is no candidate of that variant (one turn can count in both). `abcd.*`: ABCD hold / small-talk turns that are no target under the plain rules (macro, short, hard flag, unscored, low score). `*.ratio_trim`: candidates left out to keep `grounded.variants`; `small_talk.duplicate`: identical exchanges over the cap.

| reason | turns |
|---|---|
| abcd.macro_target | 4010 |
| grounded.has_url | 1 |
| grounded.no_factual_claims | 55 |
| grounded.no_supports | 6 |
| grounded.unsupported_claims | 7 |
| md2d.history_not_user | 2069 |
| md2d.no_label | 26928 |
| not_covered.abcd_no_retrieval | 3 |
| not_covered.no_factual_claims | 55 |
| not_covered.no_supports | 6 |
| not_covered.ratio_trim | 1670 |
| small_talk.duplicate | 26 |
| small_talk.ratio_trim | 658 |

## Domain-shortcut checks

| check | value |
|---|---|
| not_covered from MultiDoc2Dial (supports + partial removed) | 40 (74.1%) |
| not_covered ABCD-native (assumed-irrelevant MultiDoc2Dial chunks) | 14 (25.9%) |
| MultiDoc2Dial not_covered using the cross-domain filler fallback (no chunk labelled irrelevant) | 15 (37.5%) |
| grounded rows topped up with cross-domain fillers (< distractors.min labelled irrelevant) | 65 (38.0%) |
| grounded rows whose supports chunk is a gold section the retriever did NOT return | 132 (77.2%) |
| small_talk from MultiDoc2Dial / ABCD | 5 / 52 |
| shown chunks containing a literal `[n]` in their content | 33 |

Chunks per row (a count that differs by variant would be a shortcut):

| variant | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| grounded | 0 | 0 | 117 | 44 | 7 | 3 |
| not_covered | 0 | 6 | 18 | 30 | 0 | 0 |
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
| `"Ok, let's look into this for you"` | 1 |

## min_grounded_share

Grounded SFT rows (train + dev) 171 / eligible MultiDoc2Dial agent turns (train + dev; customer message right before; not small talk) 25915 = **0.0066** vs `min_grounded_share` 0.2: UNDER the threshold (a full build refuses; a pilot warns). Of the eligible turns, 272 are labelled: grounded rows / labelled eligible turns = 62.9%.

## Examples

Up to 20 seeded picks per variant (seed 1) from the train SFT rows (dev and eval rows when train has none). Shown as trained: the last user message (documents block + customer text) and the target; the system message is the shared student prompt (spec 2.6) and earlier turns are left out here.

### grounded (20)

**`multidoc2dial:814857d03c1f818e72de11046d6cee0a#11`** (grounded; 3 chunks; 10 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] Department of Veterans Affairs (VA) Education Benefits
Department of Veterans Affairs (VA) Education Benefits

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

**`multidoc2dial:eea7bb535383bb0fe04af453e4d59004#4`** (grounded; 3 chunks; 2 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] How to renew
Your application for renewal of a Driving School License must be submitted between 30 and 60 days before the license expires the expiration date is printed on your license. As part of the renewal process , you must provide updated information about your driving school including : Driving School Renewal Application [1] form MV-522 Proof of Worker s Compensation form C-105.2 or U-26.3 and Disability Benefits Insurance Coverage form DB-120.1, OR a Certificate of Attestation of Exemption of Worker s Compensation and Disability Benefits Insurance Coverage form CE-200. Payment of the license fee. You must include a check or money order for the renewal fee as identified on the application, payable to Commissioner of Motor Vehicles. Starter Checks cannot be accepted.

[2] Important reminders
If you fail to maintain current, updated information with the DMV , you will lose your commercial driving privileges.

[3] Will the DMV accept copies or faxes of my Insurance Identification Card?
Yes. However , the DMV will not accept a card if the DMV barcode reader cannot read scan the barcode.
</documents>

Yes, everything is updated.
```

Target:

```text
Then you need your Driving School Renewal Application, Proof of Workers Compensation form, and Disability Benefits Coverage form.
```

**`multidoc2dial:f83693b3940f24e924cad51a76fa8f2a#3`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What is the procedure for course cancellation and/or refunds?
If the sponsor cannot conduct the course or any part of the course , they must give you the option to receive a full refund of all course fees. The sponsor can also offer you the option to reschedule the course, if and when the course is available.

[2] DMV Point System Summary
Your course sponsor : _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
</documents>

Yes, my sponsor did not finish teaching the course.
```

Target:

```text
They will have to give you the option to receive a full refund of all course fees or reschedule the course.
```

**`multidoc2dial:be3d0426d273b85f076149d3d89530a2#14`** (grounded; 2 chunks; 12 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Category III
And one of these is true. You: Were on active duty on September 30 , 1990 , and involuntarily separated not by your choice after February 2 , 1991, or Involuntarily separated on or after November 30 , 1993 , or Chose to voluntarily separate under either the Voluntary Separation Incentive VSI program or the Special Separation Benefit SSB program

[2] If your federal student loan payments are high compared to your income, you may want to repay your loans under an income-driven repayment plan.
If you're seeking Public Service Loan Forgiveness , you should repay your federal student loans under an income - driven repayment plan.
</documents>

Ok, I was told that I qualify for Montgomery Bill under Category III. What does that category mean anyway?
```

Target:

```text
That category is for veterans who were on active duty on September 30, 1990. Does that apply to you?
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

**`multidoc2dial:72ef79b4285cf21e472d7ea32067f21d#11`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] What does an accredited representative or a VSO do?
What does an accredited representative or a VSO do?

[2] What does it cost to use an accredited representative or a VSO?
In general , no individual or organization may charge you a fee to help you file your initial application for benefits. But they may charge you for unusual expenses. It s only after we ve made a decision about your original claim that VA - accredited claims agents and attorneys may charge for their services. Make sure you ask up front what, if any, fees you ll be charged. If you believe a claims agent or attorney charged a fee that s too high , you can challenge it. Find out more in the How to Challenge a Fee guide
</documents>

Does it cost alot to use an accredited representative or a VSO?
```

Target:

```text
Actually, you are not charged a fee to help file your initial application for benefit; but can for unusual expenses.
```

**`multidoc2dial:eabfbbed80c4e1c9d1a1f4814e334249#3`** (grounded; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Will the DMV accept copies or faxes of my Insurance Identification Card?
Yes. However , the DMV will not accept a card if the DMV barcode reader cannot read scan the barcode.

[2] Drivers from other states
If you have a driver license issued in another state, and you meet the other requirements , you can receive a conditional driving privilege or a restricted driving privilege to drive in NY State. The conditions or the restrictions are the same as the conditions or restrictions for a driver with a NY State driver license.
</documents>

Yes, I do.
```

Target:

```text
Yes, you can obtain a restricted driving privilege to drive in NY. The restrictions on your license will be the same as those for a driver with a NY driver's license.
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

**`multidoc2dial:f0158e752639edce6923418a00d16799#7`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] An adult with a disability
You can now file for Supplemental Security Income SSI online but only if you meet certain requirements. You are eligible to file online for SSI if you : Are between the ages of 18 and 65 ; Have never been married ; Aren t blind ; Are a U.S. citizen residing in one of the fifty states, District of Columbia, or the Northern Mariana Islands ; Haven t applied for or received SSI benefits in the past ; and Are applying for Social Security Disability Insurance at the same time as your SSI claim. Find out if you are eligible to receive Social Security Disability Benefits.

[2] Contact Information for Loans Not Owned by ED
If you have Federal Perkins Loans that are not owned by ED , contact the school where you received your Federal Perkins Loan for details about repaying your loan. Your school may be the servicer for your loan.
</documents>

if the person we're helping is disabled is there a way to do all of the application online?
```

Target:

```text
You can file for SSI online but only if you meet certain requirements.
```

**`multidoc2dial:6d0f387013c2b03fbd842b592d36f2e9#8`** (grounded; 2 chunks; 6 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] You, or Your Family Members, May Be Eligible for Increased Benefits
If you are at least age 65 , you may be eligible for cash benefits on your own record. If you are full retirement age or older , you can work and receive your monthly Social Security benefits, no matter how much you earn. Please review this publication for more information.

[2] Are other family members eligible?
Under certain circumstances , the following family members may be eligible : A stepchild, grandchild, step grandchild, or adopted child ; and Parents , age 62 or older , who were dependent on the deceased for at least half of their support.
</documents>

One more concern about the family members eligibility. Could you please inform me what family members would may be eligible?
```

Target:

```text
Do you have a stepchild, grandchild, step grandchild, or adopted child could be eligible.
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

**`multidoc2dial:ddbb9eb2d635b2827deb31c28df9173b#15`** (grounded; 3 chunks; 14 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Information for Advocates, Attorneys, and Third Parties
If you are an Advocate, Attorney, or Third Party Representative and you are helping someone prepare an online Social Security benefit application , there are some things you should know.

[2] Information for Advocates, Attorneys, and Third Parties
If you are an Advocate, Attorney, or Third Party Representative and you are helping someone prepare an online Social Security benefit application , there are some things you should know.

[3] What else should I know about the exam?
What else should I know about the exam?
</documents>

Is there anything else I should know as an advocate?
```

Target:

```text
Yes, there are more things you should know.
```

**`multidoc2dial:3146c63e5c3854d85615c00e565872c5#12`** (grounded; 2 chunks; 10 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] Registering the vehicle if you have a title
Read more about registering a vehicle if you have a title [9]. Your insurance company will: 1) give you 2 barcoded original NY State Insurance ID cards (see a sample [10]) or provide you with access to your digital electronic NY State Insurance ID Card 2) send an electronic notice of insurance coverage to the DMV (your insurance agent or broker cannot file this notice) Your NY State Insurance ID cards and the electronic notice together verify your coverage. We need both. You must register your vehicle within 180 days of the effective date on your Insurance ID Card. Bring one copy or form of your Insurance ID Card with you. The DMV office will keep the paper card. Keep the other paper card with the vehicle as your proof of insurance. Anyone operating your vehicle must be able to provide proof of insurance. Learn more about NY State Insurance Requirements [11].

[2] Next Steps
Even if you do not qualify for benefits on someone else's record , some members of your family may qualify for benefits on your record. If you: never married or had children , go to " How You Apply For Retirement Benefits Or Medicare. "
</documents>

Even if I don't qualify for benefits on someone else's record, can a family member still qualify for benefits on my record?
```

Target:

```text
Yes, they may still be eligible to receive benefits from your record.
```

**`multidoc2dial:03a78ea0b85872e6ab803a60c3105a01#9`** (grounded; 2 chunks; 8 earlier turns not shown; k 3; distractor ids 1; removed ids 0)

Last user message:

```text
<documents>
[1] For family members of service members and Veterans with service-connected disabilities
Dependent family membersFind out if you're eligible for certain counseling services, training, and education benefits.

[2] Divorced or Separated Parents Who Live Together
If your divorced parents live together, you ll indicate their marital status as Unmarried and both legal parents living together , " and you will answer questions about both of them on the FAFSA form.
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

**`multidoc2dial:806a31ad3c6f037115a5b4880e353b9b#10`** (grounded; 3 chunks; 8 earlier turns not shown; k 3; distractor ids 2; removed ids 0)

Last user message:

```text
<documents>
[1] How can I lower the cost of college?
If you live off - campus , consider sharing a house or apartment with multiple housemates to cut down the cost of rent, and carpool to save on gas and parking. Most colleges and universities sponsor resident advisor programs that offer reduced tuition or reduced room and board costs if you work in a residence hall. You may be eligible for health care benefits including the following : Most young adults can stay on their parents family plan until they turn 26, even if they are married or still living with their parents. If you have been uninsured because of a pre - existing condition , you may be eligible to join the Pre - Existing Condition Insurance Plan. If you are in a new insurance plan , insurance companies cannot charge you a deductible or copays for recommended or preventive services such as flu shots or other immunizations. You can work part - time to pay part of your costs. Be sure your work and school schedules don t conflict and that you have enough time for studying. Here are a couple of options : The Federal Work - Study Program provides an opportunity to earn money while going to school. Ask schools if they participate in the program. Cooperative education programs allow students to alternate between working full - time and studying full - time. Most schools have placement offices that help students find employment and personnel offices that hire students to work on campus.

[2] Have you been told you can t get federal student aid any longer?
Have you been told you can t get federal student aid any longer?

[3] Get Temporary Relief
Because of the impact on interest and potential loan forgiveness , it might be worth exploring another repayment plan before you consider deferment or forbearance. For example , your payments could be more affordable if you change to an income - driven repayment plan.
</documents>

Is there a good insurance plan that I could consider if I have been uninsured before because of a condition that I had?
```

Target:

```text
Then you may be eligible to join the Pre-Existing Condition Insurance Plan.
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
[1] Students with criminal convictions have limited eligibility for federal student aid.
Your eligibility for federal student aid can be affected by incarceration and/or the type of conviction you have.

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
[1] Benefits Planner: Disability | How You Apply | Social Security Administration#2
If you wish to help another person apply for disability benefits , please read.

[2] How Early Can I Apply?
Apply four months before you want your Social Security retirement benefits to start. If you want your benefits to start at age 62 , you can apply at age 61 and eight months.

[3] Benefits Planner: Disability | How You Apply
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
[1] How much funding you ll receive through the program
For example : A school could provide $1,000 for undergraduates, $1,500 for graduate students, and $2,000 for doctoral students. The school also could provide $1,800 for students in the school of engineering and $2,500 for students in the school of nursing.

[2] How do I use the online application?
Select the " Apply for Retirement Benefits " button above. You ll be asked to create or sign in to your my Social Security account and then go through a series of screens that will ask you questions about yourself, your family, and your work. Fill out the online application. You can complete your application in a single session or start the application now and finish it sometime later. If you: get stuck on a question , you can skip it and go back later. When you get to the end of the application , we'll let you know if there are any questions you still need to answer. can't complete your online application because you need to look something up, or for any other reason, you can " Return to a Saved Application " later without losing the information you entered. " Sign " the application electronically by clicking on the " Submit Now " button. It will appear on the screen after you have finished filling out the application. The only person who can " sign " the application is the person who is applying for benefits. A legal representative or person helping cannot sign the application. Helping Someone Apply Online.
</documents>

Do I need to complete the application in one session?
```

Target:

```text
If you get stuck on a question you can skip it and go back later
```

### not_covered (20)

**`multidoc2dial:c9f18d4941c996aaefee60a1a2ce4ae2#6`** (not_covered; 2 chunks; 4 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] Does my vehicle need to be authorized for TNC use?
Not by DMV. But TNC companies may have requirements on the vehicles they allow.

[2] Disclaimer
Please note: The Department of Education's link cannot appear on a web page with the primary purposes of marketing or ordering a product or service or on a web page urging readers to contact Congress or state legislators about pending legislation.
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
[1] What if I answered "No" to every question?
If so , then for federal student aid purposes , you re considered to be a dependent student , and you must provide information about your parents on the FAFSA form.

[2] Signing and Submitting the FAFSA Form
Top FAFSA Tips Read all questions and instructions carefully. Meet deadlines. Check your email including spam regularly for any messages from Federal Student Aid or your college.

[3] Schedule and view VA appointments online
With our VA Appointments tools , you can schedule some VA health care appointments online. You can also view details about upcoming appointments and organize your health calendar. Find out if you re eligible, and how to sign up to begin using these tools on our My HealtheVet health management portal.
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

[2] What types of dental care does VADIP cover, and how much will it cost?
The costs for your coverage will depend on the insurance company and plan you choose.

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

[2] What if my parents are in a same-sex marriage?
Same - sex couples must report their marital status as married if they were legally married in a state or other jurisdiction foreign country, without regard to where they live or where the student will be going to school.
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
[1] Veterans Vocational Rehabilitation programs
Reemployment trackYou may have the right to return to the civilian job you held before you deployed. Find out how we can help with this process.

[2] William D. Ford Federal Direct Loan ProgramFederal Direct PLUS Loan Request for Supplemental Information
If you are a parent borrower , the Direct PLUS Loan Request also allows you to : Designate whether the school pays any credit balance to the student or to you. Request a deferment while the student is in school. Request an additional deferment for 6 months after the student ceases to be enrolled at least half time.

[3] Medical care for volunteers involved in chemical and biological testing
Agent OrangeIf you served in the Republic of Vietnam or in or near the Korean Demilitarized Zone DMZ during the Vietnam Era or in certain related jobs you may have had contact with Agent Orange, an herbicide used to clear plants and trees during the war.
</documents>

Hello, I want to know about county use taxes and supplemental fees.
```

Target:

```text
I'm going to write up a report about the slow loading speeds.
Give me one moment.
```

**`multidoc2dial:315b9aff27b95c40e4e62e367e965a8d#15`** (not_covered; 1 chunks; 14 earlier turns not shown; k 3; distractor ids 0; removed ids 3)

Last user message:

```text
<documents>
[1] my Social Security | Security and Protection
my Social Security | Security and Protection
</documents>

Sure, why not.
```

Target:

```text
I am checking with the system to see what is going on.
```

**`multidoc2dial:d11b9fb52ee340d4abedb77161f4672e#15`** (not_covered; 3 chunks; 14 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] You must renew at a DMV office if you
You must renew at a DMV office if you

[2] You must renew at a DMV office
You must renew at a DMV office

[3] You MUST bring to the office the following original or certified proof documents:
The application process also requires the DMV to take a new photo.
</documents>

The whole process must be done at the office?
```

Target:

```text
Just a minute while I search our system for you.
```

**`multidoc2dial:5c89beaf1d2ae87c1b26e8cdf0798dc6#3`** (not_covered; 2 chunks; 2 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] Will the DMV accept copies or faxes of my Insurance Identification Card?
Yes. However , the DMV will not accept a card if the DMV barcode reader cannot read scan the barcode.

[2] Order at a DMV office
Yes , but you can save yourself trip. It s faster and easier to do it online.
</documents>

yes
```

Target:

```text
Ok let me check the error.
```

**`multidoc2dial:53c7b360994751128c70e9407a19ceb9#3`** (not_covered; 3 chunks; 2 earlier turns not shown; k 3; distractor ids 0; removed ids 1)

Last user message:

```text
<documents>
[1] Veterans Affairs
Veterans Affairs

[2] In person
Or get help through your state s Department of Veterans Affairs. Find your state s Department of Veterans Affairs

[3] Follow us
Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube
</documents>

Yes, I have private insurance through my job.
```

Target:

```text
OK. Let me check for you.
```

**`multidoc2dial:772eb987a83561cc68b736050717babe#11`** (not_covered; 1 chunks; 10 earlier turns not shown; k 3; distractor ids 0; removed ids 3)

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

**`multidoc2dial:7d7826a53b6c0432587b577e9959490c#7`** (not_covered; 3 chunks; 6 earlier turns not shown; k 3; distractor ids 3; removed ids 3)

Last user message:

```text
<documents>
[1] What Happens to Your Complaint
A DMV customer service representative will try to resolve the problem by discussing it with you and the shop. About half the complaints received by DMV are resolved through mediation . If the repair problem isn't resolved , your complaint will often be referred to a DMV regional office for investigation. A DMV inspector may contact you to ask questions or discuss your case in detail. These inspectors are experienced automotive technicians trained to investigate and resolve complaints . If the DMV investigation indicates the shop violated the Repair Shop Act or regulations, DMV will either send a warning letter to the shop or schedule a hearing. If a hearing determines there were violations , DMV will take action against the shop. This may include suspending or revoking the shop's registration and/or imposing fines . If you suffer a financial loss due to overcharging or unnecessary or poor quality repairs, the administrative law judge presiding at the hearing may offer the shop the option of paying restitution. The shop may then receive a shorter suspension period and/or a lower fine . DMV cannot force a shop to pay restitution. Restitution is limited to the amount you were overcharged or the cost of proper repairs. Other expenses, such as the cost of renting a replacement car, cannot be included. Filing a complaint with DMV does not prevent you from seeking help from other consumer protection agencies or from taking the shop to court. However , if you receive a court settlement or one is pending , restitution through DMV is not available.

[2] If your federal student loan payments are high compared to your income, you may want to repay your loans under an income-driven repayment plan.
An income - driven repayment plan sets your monthly student loan payment at an amount that is intended to be affordable based on your income and family size. We offer four income - driven repayment plans : Revised Pay As You Earn Repayment Plan REPAYE Plan Pay As You Earn Repayment Plan PAYE Plan Income - Based Repayment Plan IBR Plan Income - Contingent Repayment Plan ICR Plan

[3] Drivers from other countries
You can drive in New York State with a valid driver license from another country. You don t need to apply for a New York State driver license unless you become a New York State resident.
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
