# Grounded label stage: 300-turn sample (task G.3)

Sample run of the `label` stage (ADR-018) on a seeded, stratified sample of MultiDoc2Dial train-split agent turns. Claude only labels the candidate chunks against the REAL agent reply; it never writes a target. This is a pilot sample, not the full run (the full run needs `--label-all`, owner approval).

## Run facts

| | |
|---|---|
| backend | claude_cli |
| model | claude-opus-5-5 |
| claude CLI version | 2.1.340 |
| judge spec digest (model, rubric, schema, effort, max tokens) | 10de3b3964a1f4a7 |
| sample seed | 42 (`split.seed`), train split only |
| eligible train turns in the pool | 26,476 |
| turns sent (`--label-limit`) | 300 |
| calls | 300 |
| labelled | 300 |
| failures | 0 |
| wall time | 4.7 min (0.93 s per turn at 4-way concurrency; the plan assumed 10 s/call) |
| tokens (as reported by the CLI) | input 600, cache read 501,424, cache creation 336,166, output 64,141 |
| API cost | none (subscription); thinking tokens: 4767 |
| retrieval | multidoc2dial BM25, top_k 3; recall@3 of gold sections over all splits 0.201 (G.2) |

## Distribution

Chunk labels, overall (1137 candidate chunks, 3.79 per turn):

| set | chunks | supports | partial | irrelevant |
|---|---|---|---|---|
| all candidates | 1137 | 252 (22.2%) | 449 (39.5%) | 436 (38.3%) |
| gold sections | 302 | 217 (71.9%) | 78 (25.8%) | 7 (2.3%) |
| retrieved-only | 835 | 35 (4.2%) | 371 (44.4%) | 429 (51.4%) |

Per turn (300): has_factual_claims 223 (74.3%); all_claims_supported 286 (95.3%); of the 223 turns with factual claims, all supported: 209 (93.7%).

### By domain

| domain | turns | has claims | all supported | grounded-eligible | supports | partial | irrelevant |
|---|---|---|---|---|---|---|---|
| dmv | 84 | 62 (73.8%) | 78 (92.9%) | 56 (66.7%) | 70 (22.2%) | 117 (37.0%) | 129 (40.8%) |
| ssa | 70 | 54 (77.1%) | 68 (97.1%) | 52 (74.3%) | 68 (25.7%) | 123 (46.4%) | 74 (27.9%) |
| studentaid | 58 | 42 (72.4%) | 56 (96.6%) | 40 (69.0%) | 45 (20.5%) | 76 (34.7%) | 98 (44.7%) |
| va | 88 | 65 (73.9%) | 84 (95.5%) | 61 (69.3%) | 69 (20.5%) | 133 (39.5%) | 135 (40.1%) |

### By dialogue act

| dialogue act | turns | has claims | all supported | grounded-eligible | supports | partial | irrelevant |
|---|---|---|---|---|---|---|---|
| other | 16 | 0 (0.0%) | 16 (100.0%) | 0 (0.0%) | 0 (0.0%) | 24 (38.1%) | 39 (61.9%) |
| query_condition | 69 | 13 (18.8%) | 68 (98.6%) | 12 (17.4%) | 13 (5.0%) | 154 (58.8%) | 95 (36.3%) |
| respond_solution | 215 | 210 (97.7%) | 202 (94.0%) | 197 (91.6%) | 239 (29.4%) | 271 (33.4%) | 302 (37.2%) |

## Derived yield estimate

| quantity | value |
|---|---|
| grounded-eligible turns (at least one `supports` chunk AND all_claims_supported) | 209/300 = 69.7% |
| ... of which the reply has factual claims (the strict reading) | 209/300 = 69.7% |
| turns with at least one retrieved chunk labelled `irrelevant` (distractor available) | 194/300 = 64.7% |
| gold-section precision (gold sections labelled `supports`) | 217/302 = 71.9% |
| turns with gold: at least one gold section labelled `supports` | 217/300 = 72.3% |

Note: eligible includes turns with no factual claim and a `supports` chunk; a reply with no claim is trivially all_claims_supported.

## Examples

Seeded random picks (seed 1) from the 300 labelled turns. Customer message = the last customer turn before the reply; chunk text is cut to ~300 characters.

### Chunk label: supports

- **Customer:** what can i do in a DMV office
  **Reply:** You may pay this fee in person at any DMV office with a certified check , personal check or money order , payable to Commissioner of Motor Vehicles
  **Chunk (gold) `At a DMV office`:** You may pay this fee in person at any DMV office with a certified check, personal check or money order, payable to Commissioner of Motor Vehicles.

- **Customer:** Okay. Now, if I am unable to function and I'm qualified for VA Individual Unemployability. What kind of advantages am I eligible for?
  **Reply:** you can have at least two benefits 1- for health care 2- Indemnity payments
  **Chunk (gold) `What kind of benefits can I get?`:** Health care Compensation payments

- **Customer:** The whole process must be done at the office?
  **Reply:** Yes. You can do this at most, but not all, motor vehicles office. You need to contact your nearest office to find out where you can apply.
  **Chunk (gold) `Conditional and restricted use licenses#3`:** You must apply for a conditional or restricted use license in person at a DMV office. You can do this at most, but not all, Motor Vehicles offices. Contact your nearest office [1] to find out where you can apply.

- **Customer:** Yes i need help understanding self-certification
  **Reply:** To be in compliance with federal regulations, all commercial drivers are required to certify to the DMV the type of driving they perform or expect to perform. If you self-certify to a non-excepted driving type NA or NI are also requited to submit a copy of their USDOT Medical Examiners Certificate.
  **Chunk (gold) `1. Why do I have to self-certify?`:** New federal regulations require all commercial drivers to certify to the Department of Motor Vehicles DMV the type of driving they perform or expect to perform. Drivers that self - certify to a non - excepted driving type NA or NI are also required to submit a copy of their USDOT Medical Examiner s ...

- **Customer:** What if consolidate a defaulted loan?
  **Reply:** In that case the record of the default as well as late payments reported before the loan went into default will remain in your credit history. Late payments will remain on your credit report for seven years from when they were first reported. It's important that you fully understand loan rehabilitat...
  **Chunk (gold) `Don t get discouraged if you're in default on your federal student loan.`:** If you rehabilitate a defaulted loan , the record of the default will be removed from your credit history. However , your credit history will still show late payments that were reported by your loan holder before the loan went into default. If you consolidate a defaulted loan , the record of the def...

- **Customer:** yes
  **Reply:** you will need to go through the states dmv office to get a temporary plate and registration to transport the vehicle to new york
  **Chunk (gold) `To bring a vehicle from another state to register in New York`:** If you purchase a vehicle in another state , you will need to go through that state's DMV office to get a temporary plate and registration to transport the vehicle to New York. Once the vehicle is in New York , you will need to follow the steps to register and title a vehicle [1] here.

- **Customer:** What about if I have a name change
  **Reply:** legal name changes do not count toward limits
  **Chunk (gold) `Replacement Card for a Noncitizen Adult`:** You can replace your Social Security card for free if it is lost or stolen. However , you may not need to get a replacement card, knowing your Social Security number is what's important. You are limited to three 3 replacement cards in a year and 10 during your lifetime. Legal name changes and other ...

- **Customer:** What must Corporations and Limited Liability Companies (LLCs) do?
  **Reply:** If you re a Corporation or LLC you must submit a copy of your Filing Receipt from Department of State and instructions can be found on NY State website.
  **Chunk (retrieved-only) `Proof of Business Name`:** If you do not have your Proof of Business Name yet , do not submit an application with DMV yet! Corporations and LLCs : You must submit a copy of your Filing Receipt from the Department of State. Instructions to file can be found on the NY State Department of State website [10]. Partnerships and Ind...

- **Customer:** can we select a provider or do they make us talk to the next available person?
  **Reply:** You can ask for a provider of a specific gender if that makes you feel more comfortable . If you don't have a VA primary care provider call your nearest VA medical center and ask to speak to the MST coordinator and they will help you.
  **Chunk (gold) `How do I access VA services for MST?`:** Here s how to access VA services for MST : If you have a VA primary care provider , talk to that professional about what you ve been through. All our primary care providers are trained in MST and can help you figure out if you have related issues, like PTSD or depression. Your provider will offer tr...

- **Customer:** and what should I do Before my first loan or TEACH Grant?
  **Reply:** complete the advice.
  **Chunk (gold) `Complete Entrance Counseling`:** Before your first loan or TEACH Grant , complete counseling.

### Chunk label: partial

- **Customer:** where can I get more info on mental health services?
  **Reply:** Get answers to other questions you may have about our services
  **Chunk (retrieved-only) `VA mental health services`:** VA mental health services

- **Customer:** Hi, I want to chat about VA pension benefits.
  **Reply:** Ok, let me tell you a bit about them. VA pension benefits are available to some wartime Veterans and their survivors.
  **Chunk (retrieved-only) `Am I eligible for Veterans Pension benefits from VA?`:** Am I eligible for Veterans Pension benefits from VA?

- **Customer:** Does my state government offer financial aid?
  **Reply:** Yes. Your state government is another source for financial aid.
  **Chunk (retrieved-only) `More Resources for Aid`:** Federal government besides Federal Student Aid

- **Customer:** Hello can I get my letter online?
  **Reply:** You are asking how to get your letter online, correct?
  **Chunk (retrieved-only) `Get your Social Security Benefit Verification Letter online`:** Do you know how to get an income verification letter or benefit verification letter from Social Security? Just log in to my Social Security to get instant access to your benefit verification letter.

- **Customer:** What should I bring to become an escort vehicle driver?
  **Reply:** You need your driver's license and additional ID. The DMV Document Guide shows the whole list of acceptablr ID.
  **Chunk (retrieved-only) `How do I get certified as an escort vehicle driver?`:** To get your escort vehicle driver certification go to a DMV office that offers the escort driver certification test complete the Vehicle Escort Driver Application PDF [2] MV-65 take the written test 3

- **Customer:** I am a U.S. citizen. What documents will I need?
  **Reply:** If you don't have the documents required, you can use your employee ID card, but it must not be expired and it must include your date of birth.
  **Chunk (retrieved-only) `What original documents do I need?`:** If you are not a U.S. citizen , Social Security will ask to see a current DHS document. Acceptable documents include : I-551 Permanent Resident Card ; I-94 Arrival / Departure Record with unexpired foreign passport ; or I-766 Employment Authorization Document , EAD, work permit from DHS.

- **Customer:** Is there an infraction that I can commit that does not deserve points?
  **Reply:** Yes... bicycle violations, pedestrian violations and parking violations.
  **Chunk (retrieved-only) `Violation Points`:** Return to DMV Publications [5 ]

- **Customer:** That's good to know. So what should I do after a board decision?
  **Reply:** Do you disagree with the Board's decision and have new and relevant evidence that supports your case?
  **Chunk (gold) `After a Board decision`:** If you disagree with the Board s decision and have new and relevant evidence that supports your case , you can file a Supplemental Claim. You can also appeal to the U.S. Court of Appeals for Veterans Claims. Learn more about your options after a Board decision

- **Customer:** There's more to passenger class than meets the eye. Okay, that's it. But what if I have a pick-up truck that weighs less than 6,001 pounds empty?
  **Reply:** Then you may register it in the passenger class if it meets our conditions.
  **Chunk (retrieved-only) `My pick-up truck weighs more than 6,000 pounds. Can I still register it as a passenger class?`:** My pick-up truck weighs more than 6,000 pounds. Can I still register it as a passenger class?

- **Customer:** Hello there. I hope you're doing well. I came here to learn more about women's health services for female veterans.
  **Reply:** Of course. Are you a female veteran?
  **Chunk (gold) `VA women s health services`:** As a woman Veteran , you re part of the fastest - growing group within our Veteran population. And we re dedicated to meeting your health care needs. If you qualify for VA health care , you can get access to high - quality women s health services as part of your benefits. Find out more about how to ...

### Chunk label: irrelevant

- **Customer:** Do you have any more info about CHAMPVA?
  **Reply:** Yes, you can get answers to frequently asked questions about CHAMPVA on our page.
  **Chunk (retrieved-only) `Veterans Affairs`:** Veterans Affairs

- **Customer:** Hello, I am here to learn more about the life insurance for veterans.
  **Reply:** Would you like to learn about the services our page offers?
  **Chunk (gold) `On this page`:** On this page

- **Customer:** Yes, I already saw it.
  **Reply:** As you can see on it, more education equals more money.
  **Chunk (retrieved-only) `Study Abroad for a Semester or Year`:** You may receive federal student aid for a study - abroad program, if you meet the aid eligibility criteria. If you aren t already in the habit of filling out a Free Application for Federal Student Aid FAFSA form each year for college , be sure to learn about the federal student aid programs and the ...

- **Customer:** What happens to those who survive me if I am dependent on Social Security as my income?
  **Reply:** You can use our Survivors Planner to learn how your family members will be protected in the event of your passing.
  **Chunk (retrieved-only) `Supplemental Security Income (SSI) Benefits | Social Security Administration#2`:** The Supplemental Security Income SSI program pays benefits to disabled adults and children who have limited income and resources.

- **Customer:** and it's the place to go for disability issues too right?
  **Reply:** Yes, you can do such tasks as check your claim or appeal status, view your payment history, or upload evidence to support your claim
  **Chunk (retrieved-only) `In person`:** Or get help through your state s Department of Veterans Affairs. Find your state s Department of Veterans Affairs

- **Customer:** Can I do my DMV transactions online?
  **Reply:** Yes, you can sign up for MyDMV for all the online transactions needed.
  **Chunk (retrieved-only) `Plate storage`:** The DMV does not store standard vehicle plates. If you surrender standard plates , they will be destroyed. You can apply for reinstatement of the registration at any DMV office that processes registration transactions. The DMV office will issue a new set of vehicle plates and can charge a vehicle pl...

- **Customer:** hi
  **Reply:** hi
  **Chunk (retrieved-only) `Federal Student Aid IT Standards`:** Federal Student Aid IT Standards

- **Customer:** I have another questions about that topic. Is it possible to challenge a fee a VSO charges for a service?
  **Reply:** Yes, you can challenge any fee you are charged with.
  **Chunk (retrieved-only) `Veterans Affairs`:** Veterans Affairs

- **Customer:** Hello, I need information on how I can Plan benefits?
  **Reply:** It is noteworthy that Social Security can provide benefits to several of your relatives.
  **Chunk (retrieved-only) `Social Security Should Be Just One Part Of Your Retirement Plan`:** Social Security Should Be Just One Part Of Your Retirement Plan

- **Customer:** yes
  **Reply:** A company that charges for financial aid advice is not committing fraud unless it does not deliver on what it promises.
  **Chunk (retrieved-only) `Federal Student Aid IT Standards`:** Federal Student Aid IT Standards

### Reply verdict: all claims supported: yes

- **Customer:** Hello can I get my letter online?
  **Reply:** You are asking how to get your letter online, correct?
  **Labels:** Benefit Verification Letter  | Social Se#1_0#t_1=partial, Benefit Verification Letter  | Social Se#2_0#t_0=partial, Benefit Verification Letter  | Social Se#1_0#1=partial, Benefit Verification Letter  | Social Se#2_0#1=partial
  **has_factual_claims:** False

- **Customer:** Hello I need information about what to bring to the DMV office?
  **Reply:** don't have the vehicle title?
  **Labels:** Get a CDL#1_0#t_7=partial, Replace a title certificate#1_0#t_19=partial, How to transfer a registration to anothe#3_0#t_2=partial, Change name on title after lease buyout#3_0#11=partial
  **has_factual_claims:** False

- **Customer:** Hello I need information about how do I get VA medical care?
  **Reply:** About VA health benefits Learn how VA health care works and what veterans health services we cover.
  **Labels:** Family And Caregiver Health Benefits | V#1_0#t_4=partial, Aid for Military Families | Federal Stud#1_0#t_6=irrelevant, VA Benefits For Service Members | Vetera#1_0#29=irrelevant, VA Health Care | Veterans Affairs#1_0#7=supports
  **has_factual_claims:** True

- **Customer:** Hello there, i'm looking for some info about how to remove a lienholder from a title.
  **Reply:** I understand that you want to remove a lienholder from a title certificate?
  **Labels:** Remove a lienholder from a title#1_0#t_0=partial, Remove a lienholder from a title#1_0#t_1=partial, Remove a lienholder from a title#1_0#2=partial
  **has_factual_claims:** False

- **Customer:** Also, for application. After I submit my application, what happens next?
  **Reply:** Once your application is complete and accurate, a repair shop record will be issued to you.
  **Labels:** Total and Permanent Disability Discharge#1_0#t_18=irrelevant, How to Review and Correct Your FAFSA® Ap#1_0#t_2=irrelevant, FAFSA® Help | Federal Student Aid#1_0#9=irrelevant, Open a repair or body shop#3_0#15=supports, Open a repair or body shop#3_0#16=partial
  **has_factual_claims:** True

- **Customer:** No, not in New York.
  **Reply:** Unfortunately, no relevant information is found.
  **Labels:** Surrender (return or turn in) your plate#3_0#3=irrelevant, Register a vehicle when you are out-of-s#1_0#1=irrelevant, Surrender (return or turn in) your plate#3_0#2=irrelevant, Traffic Violations Bureau#3_0#t_0=partial
  **has_factual_claims:** False

- **Customer:** I had a relatively good overall experience, can I mention that?
  **Reply:** Of course, that would be beneficial to all in that department.
  **Labels:** Contracting Information | Federal Studen#1_0#t_4=irrelevant, Contracting Information | Federal Studen#1_0#5=irrelevant, IT Standards Library | Federal Student A#1_0#t_8=irrelevant, Feedback Center#1_0#5=supports
  **has_factual_claims:** True

- **Customer:** There's more to passenger class than meets the eye. Okay, that's it. But what if I have a pick-up truck that weighs less than 6,001 pounds empty?
  **Reply:** Then you may register it in the passenger class if it meets our conditions.
  **Labels:** Register a pick-up truck as 'passenger' #1_0#t_16=partial, Register a pick-up truck as 'passenger' #1_0#1=supports, Register a pick-up truck as 'passenger' #1_0#17=partial
  **has_factual_claims:** True

- **Customer:** Do you know THE MORTGAGE PAYMENT RULES? What should I do if I have trouble paying my mortgage?
  **Reply:** contact your loan servicer right away
  **Labels:** VA Help To Avoid Mortgage Foreclosure | #1_0#t_6=partial, VA Help To Avoid Mortgage Foreclosure | #1_0#6=supports, VA Help To Avoid Mortgage Foreclosure | #1_0#7=partial
  **has_factual_claims:** True

- **Customer:** One more concern about the family members eligibility. Could you please inform me what family members would may be eligible?
  **Reply:** Do you have a stepchild, grandchild, step grandchild, or adopted child could be eligible.
  **Labels:** Explore The Benefits You May Be Due#1_0#3=partial, Explore The Benefits You May Be Due#2_0#3=partial, Explore The Benefits You May Be Due#1_0#6=irrelevant, Benefits Planner: Survivors | If You Are#2_0#12=supports
  **has_factual_claims:** True

### Reply verdict: all claims supported: no

- **Customer:** and what can cause my disability to get taken away if they review?
  **Reply:** Two things can cause us to decide that you are no longer disabled and to stop your benefits. if you work at a level we consider " substantial" or if we decide that your medical condition has improved to the point that you are no longer disabled .
  **Labels:** Disability Benefits | Social Security Ad#2_0#5=partial, Tickets received in New York City#3_0#9=irrelevant, Benefits Planner: Disability | Approval #1_0#18=partial, Benefits Planner: Disability | Are You W#2_0#5=supports
  **Unsupported claims:** ['Benefits can stop if you work at a level considered "substantial"']

- **Customer:** Were can I find a copy of the MPN for a Direct PLUS Loan?
  **Reply:** You can download the PDF for the MPN for Direct PLUS Loans. This can be used for Direct PLUS Loans that are eligible for graduate/professional students.
  **Labels:** PLUS Loan Application | Federal Student #1_0#3=partial, Parent PLUS Loan Application | Federal S#1_0#3=partial, PLUS Loan Application for Graduate Stude#1_0#3=partial, MPN for Graduate Students | Federal Stud#1_0#7=supports
  **Unsupported claims:** ['You can download the PDF for the MPN for Direct PLUS Loans']

- **Customer:** Can I do my DMV transactions online?
  **Reply:** Yes, you can sign up for MyDMV for all the online transactions needed.
  **Labels:** Registrations#3_0#t_5=irrelevant, Temporary surrender of vehicle plates (s#3_0#4=irrelevant, Information about transaction entries#3_0#27=partial, Top 5 DMV Mistakes and How to Avoid Them#3_0#15=partial
  **Unsupported claims:** ['You can do DMV transactions online by signing up for MyDMV for all the online transactions needed']

- **Customer:** How do I get these benefits?
  **Reply:** you ll also need to fill out this additional form: An Application for Annual Clothing Allowance VA Form 10 - 8678 Download VA Form 10 - 8678 PDF
  **Labels:** Aid for Military Families | Federal Stud#1_0#t_6=irrelevant, VA Benefits For Service Members | Vetera#1_0#29=irrelevant, VA Benefits For Service Members | Vetera#1_0#t_28=irrelevant, VA Clothing Allowance | Veterans Affairs#1_0#9=supports
  **Unsupported claims:** ['The additional form is the Application for Annual Clothing Allowance, VA Form 10-8678, available as a PDF download']

- **Customer:** It is, yes
  **Reply:** You will need to get one.
  **Labels:** New York State Insurance Requirements#3_0#10=irrelevant, Order picture and professional plates#1_0#12=irrelevant, Replace or transfer personalized plates#1_0#8=irrelevant, Schedule and take a road test#1_0#28=partial
  **Unsupported claims:** ['You will need to get one (a requirement before scheduling a road test)']

- **Customer:** I see what you mean. Is it okay if I ask a follow-up question? What resources can I use to learn more?
  **Reply:** You can visit our sites to request more information.
  **Labels:** my Social Security | Security and Protec#1_0#t_18=irrelevant, my Social Security | Security and Protec#2_0#t_18=irrelevant, my Social Security | Security and Protec#1_0#18=irrelevant, Benefits Planner | Social Security Admin#2_0#5=partial
  **Unsupported claims:** ['You can visit our sites to request more information.']

- **Customer:** not
  **Reply:** No, you may be able to get the benefits if you do not meet the requirements
  **Labels:** VA Benefits For Service Members | Vetera#1_0#29=irrelevant, VA Benefits For Service Members | Vetera#1_0#t_28=irrelevant, Aid for Military Families | Federal Stud#1_0#t_6=irrelevant, How To Apply For A Veteran ID Card | Vet#1_0#2=partial
  **Unsupported claims:** ['You may be able to get the benefits if you do not meet the requirements']

- **Customer:** So I won't be able to do anything until I get my ID, after which I'll have to wait to make adjustments and then wait for a newer ID? Sounds like a lot of work for a basic task.
  **Reply:** You do not need to order new DMV documents with your new address, so you just have to wait for the ID that is already on the way.
  **Labels:** Eligibility For VA Health Care | Veteran#1_0#t_7=irrelevant, Foreign Programs | Veterans Affairs#1_0#15=irrelevant, After You Apply For An Eligibility Deter#1_0#4=irrelevant, How to change your address#1_0#2=supports
  **Unsupported claims:** ['you just have to wait for the ID that is already on the way']

- **Customer:** Sure, I would also like to know how you determine the amount that is given in the refund?
  **Reply:** for example, you paid 137.50$ to register your vehicle for two years. In the amount of money you paid is included 62.50$ for the two years registration, that is 31.25$ per year, there's also included 50$ for the tittle certification and the final 25$ is for the vehicle registration.
  **Labels:** Manage Your Retirement Benefits | SSA#1_0#7=irrelevant, Escrow accounts#3_0#28=partial, Surrender IRP registration and plates#1_0#7=partial, Refunds and transfer credits for surrend#3_0#4=supports
  **Unsupported claims:** ['the final 25$ is for the vehicle registration (chunk says the $25 is for the vehicle plates)']

- **Customer:** It was a partial denial, by the way.
  **Reply:** You may appeal the denial, indeed. The procedure is simple. Just write to DMV within 30 days from the denial's date. Proper FOIL request number and description of what was denied must accompany your writing.
  **Labels:** File a Freedom of Information Law (FOIL)#1_0#25=supports, Restore license after revocation#1_0#31=irrelevant, After You Apply For An Eligibility Deter#1_0#17=irrelevant
  **Unsupported claims:** ['Appeal must include the FOIL request number (chunk requires the date of the record request)']
## Observations

- The run is clean: 300/300 verdicts parsed, every candidate labelled exactly once, no inconsistent verdicts. Cost on the subscription was 4.7 min wall at 4-way concurrency, far below the 10 s/call planning figure (the full pool of 26,476 train turns would be about 6 h at the same rate, possibly across usage windows).
- Gold sections are labelled `supports` for 72% of the turns that have one and `partial` for 26%; `irrelevant` is rare (2%). The `partial` gold sections are shorter (median 157 characters against 278 for `supports` gold) and come from three patterns: very short heading-like sections ("Sign up or log into MyDMV [6 ]") behind a reply that adds detail, `respond_no_solution` replies ("no relevant information is found") whose reference span holds no claim, and replies that quote a neighbouring span of the same section. These are judged conservatively, which is the safe direction for a "grounded-eligible" filter.
- Retrieved-only chunks are `supports` only 4% of the time (BM25 recall@3 of gold is 0.20 in G.2), so almost all positive evidence comes from gold sections added to the candidates. Retrieval-only grounding would be mostly distractors; the gold union is what makes the labelled set usable. Distractors are plentiful (65% of turns have a retrieved chunk labelled `irrelevant`).
- Dialogue act matters: `respond_solution` turns carry factual claims 98% of the time and are grounded-eligible 92%; `query_condition` replies are mostly clarifying questions (claims 19%, eligible 17%) and `other` replies (greetings, acknowledgements) have no claim and no `supports` chunk. Training grounded rows should come from `respond_solution`; the other two feed `small_talk` / `not_covered` style variants.
- Where the judge looks off or debatable:
  - `has_factual_claims` is true for some near-empty replies ("Of course, that would be beneficial to all in that department." backed by a Feedback Center chunk; "Do you have a stepchild, grandchild ... could be eligible." phrased as a question). The claim test is slightly liberal on short replies, so a `supports` label on such a turn is weak evidence.
  - Some strict unsupported-claim calls: "You can visit our sites to request more information" and "You will need to get one" are flagged although they are generic next steps; and a download claim is flagged when the chunk covers the same form but not the PDF wording. These lower `all_claims_supported` (4.7% of turns), the safe direction.
  - A few `supports` labels rest on a chunk from the right document but whose topic does not match the customer's question (e.g. a repair-shop chunk for a generic "what happens after I apply"), because the real reply itself came from that section: the label is relative to the reply, not to the question. Gold sections come from the reply's own span reference, so this is expected.
  - `all_claims_supported` is high (95%) because replies are paraphrases of their reference spans; the filter will mostly act through the `supports` requirement, not through unsupported claims.
