# Grounded label stage: 300-turn sample (task G.3)

Sample run (second run, after the review fixes) of the `label` stage (ADR-018) on a seeded, stratified sample of MultiDoc2Dial train-split agent turns. Claude only labels the candidate chunks against the REAL agent reply; it never writes a target. This is a pilot sample, not the full run (the full run needs `--label-all`, owner approval).

## Run facts

| | |
|---|---|
| backend | claude_cli |
| model | claude-opus-5-5 |
| claude CLI version | 2.1.340 |
| judge spec digest (model, rubric, schema, effort, max tokens) | e16652f726ba8e14 |
| sample seed | 42 (`split.seed`), train split only |
| eligible train turns in the pool | 26,476 |
| turns sent (`--label-limit`) | 300 |
| calls | 300 |
| labelled | 300 |
| failures | 0 |
| wall time | 4.6 min (0.92 s per turn at 4-way concurrency; the plan assumed 10 s/call) |
| tokens (as reported by the CLI) | input 600, cache read 523,600, cache creation 333,516, output 62,446 |
| API cost | none (subscription); thinking tokens: 2973 |
| retrieval | multidoc2dial BM25, top_k 3; recall@3 of gold sections over all splits 0.199 (G.2 as merged) |
| candidate order shown to the judge | gold first for membership, then seeded shuffle per turn (review fix) |

## Distribution

Chunk labels, overall (1137 candidate chunks, 3.79 per turn):

| set | chunks | supports | partial | irrelevant |
|---|---|---|---|---|
| all candidates | 1137 | 247 (21.7%) | 445 (39.1%) | 445 (39.1%) |
| gold sections | 302 | 216 (71.5%) | 79 (26.2%) | 7 (2.3%) |
| retrieved-only | 835 | 31 (3.7%) | 366 (43.8%) | 438 (52.5%) |

Per turn (300): has_factual_claims 221 (73.7%); all_claims_supported 286 (95.3%); of the 221 turns with factual claims, all supported: 207 (93.7%).

### By domain

| domain | turns | has claims | all supported | grounded-eligible | supports | partial | irrelevant |
|---|---|---|---|---|---|---|---|
| dmv | 84 | 61 (72.6%) | 78 (92.9%) | 55 (65.5%) | 67 (21.2%) | 119 (37.7%) | 130 (41.1%) |
| ssa | 70 | 53 (75.7%) | 68 (97.1%) | 51 (72.9%) | 67 (25.3%) | 115 (43.4%) | 83 (31.3%) |
| studentaid | 58 | 42 (72.4%) | 56 (96.6%) | 40 (69.0%) | 46 (21.0%) | 76 (34.7%) | 97 (44.3%) |
| va | 88 | 65 (73.9%) | 84 (95.5%) | 61 (69.3%) | 67 (19.9%) | 135 (40.1%) | 135 (40.1%) |

### By dialogue act

| dialogue act | turns | has claims | all supported | grounded-eligible | supports | partial | irrelevant |
|---|---|---|---|---|---|---|---|
| other | 16 | 0 (0.0%) | 16 (100.0%) | 0 (0.0%) | 0 (0.0%) | 22 (34.9%) | 41 (65.1%) |
| query_condition | 69 | 11 (15.9%) | 68 (98.6%) | 10 (14.5%) | 11 (4.2%) | 155 (59.2%) | 96 (36.6%) |
| respond_solution | 215 | 210 (97.7%) | 202 (94.0%) | 197 (91.6%) | 236 (29.1%) | 268 (33.0%) | 308 (37.9%) |

## Derived yield estimate

| quantity | value |
|---|---|
| grounded-eligible turns (at least one `supports` chunk AND all_claims_supported) | 207/300 = 69.0% |
| ... of which the reply has factual claims (the strict reading) | 207/300 = 69.0% |
| turns with at least one retrieved chunk labelled `irrelevant` (distractor available) | 198/300 = 66.0% |
| gold-section precision (gold sections labelled `supports`) | 216/302 = 71.5% |
| turns with gold: at least one gold section labelled `supports` | 216/300 = 72.0% |

Note: eligible includes turns with no factual claim and a `supports` chunk; a reply with no claim is trivially all_claims_supported.

## Examples

Seeded random picks (seed 1) from the 300 labelled turns. Customer message = the last customer turn before the reply; chunk text is cut to ~300 characters.

### Chunk label: supports

- **Customer:** What else the benefits of the shared information?
  **Reply:** Without the shared information, traffic safety and commerce would also be impacted negatively.
  **Chunk (gold) `The benefits of sharing DMV information`:** The DMV information shared with bus companies, employers, insurance companies, researchers, and motor vehicle manufacturers, through each of the three sharing methods, makes our lives safer and more convenient. If this information were not made available traffic safety and commerce would be negative...

- **Customer:** Hi, i need information about VA disability compensation for PTSD
  **Reply:** Posttraumatic stress can happen after someone goes through a traumatic event such as combat , an assault , or a disaster .
  **Chunk (gold) `VA disability compensation for PTSD`:** Posttraumatic stress can happen after someone goes through a traumatic event such as combat, an assault, or a disaster. Most people have some stress reactions following trauma. But if the reactions don t go away over time or they disrupt your life , you may have posttraumatic stress disorder PTSD. F...

- **Customer:** Is this for my protection?
  **Reply:** yes it is for your protection
  **Chunk (gold) `Your personal mySocial Security account is for your use only`:** Social Security is dedicated to protecting the information and resources entrusted to us, including your personal information and investment. For your protection , you re the only one who can create your personal my Social Security account for your own exclusive use. No one can create or use an acco...

- **Customer:** If you live in a house, room or other similar place in upstate New York for 90 days, is it considered as 'presumptive evidence'?
  **Reply:** police officer can use this as evidence to issue a traffic ticket if you drive in New York State without a NY State driver license or vehicle registration . A judge considers the law and the evidence of your intent and decides if you are a resident of New York State .
  **Chunk (retrieved-only) `Drivers from other countries`:** The DMV has additional resources for drivers from other countries [7]. To live in a house, a home, an apartment, a room or other similar place in NYS for 90 days is considered " presumptive evidence " that you are a resident of New York State. A police officer can use this as evidence to issue a tra...

- **Customer:** yes, I can't get it
  **Reply:** If you can't get her information the application will be considered rejected and you might not be able to receive any federal student aid. The most you would be able to get would be a loan called an unsubsidized loan.
  **Chunk (gold) `What if my parents aren t going to help me pay for college and refuse to provide information for my FAFSA form?`:** You can t be considered independent of your parents just because they refuse to help you with this process. If you do not provide their information on the FAFSA form , the application will be considered rejected , and you might not be able to receive any federal student aid. The most you would be ab...

- **Customer:** yes
  **Reply:** you will need to go through the states dmv office to get a temporary plate and registration to transport the vehicle to new york
  **Chunk (gold) `To bring a vehicle from another state to register in New York`:** If you purchase a vehicle in another state , you will need to go through that state's DMV office to get a temporary plate and registration to transport the vehicle to New York. Once the vehicle is in New York , you will need to follow the steps to register and title a vehicle [1] here.

- **Customer:** Am I able to use an I-766 Employment Authorization Document as proof of my child's immigration status?
  **Reply:** Yes, that is a document that would suffice for proving their status.
  **Chunk (retrieved-only) `What original documents do I need?`:** Your child : Social Security will ask to see your child's current U.S. immigration document from DHS. Acceptable immigration documents include your child's : I-551 Permanent Resident Card ; I-94 Arrival / Departure Record with unexpired foreign passport or admission stamp in the unexpired foreign pa...

- **Customer:** What if I no linger want a learner permit?
  **Reply:** you can get a non commercial duplicate license online after the effective date on the downgrade notice
  **Chunk (gold) `What will happen if I don't respond to the NOTICE OF NON-COMPLIANCE AND LICENSE DOWNGRADE?`:** If you no longer want a Commercial Driver License/ Commercial Learner Permit , you can get a non - commercial duplicate license online [4] after the Effective Date on the downgrade notice. The commercial class license document in your possession will no longer be valid.

- **Customer:** I just remember to ask about get extended for traditional or technicals. Do you have any information I can read online for someone that just came home from the service? agent :You can visit the Coaching Into Care website
  **Reply:** You can visit the Coaching Into Care website
  **Chunk (gold) `I want to help a Veteran adjust to life at home, but I don t know how. Can I get support?`:** To get tips and resources for spouses, parents, and Veterans , visit the Coaching Into Care website. Visit Coaching into Care

- **Customer:** What is the refund policy if I stop attending classes before completing my course work?
  **Reply:** If you begin attending classes but leave before completing your course work, you might be able to get some of your money back.
  **Chunk (gold) `Refund Policies`:** Find out the school s tuition refund policy. If you enroll but never begin classes , you should get most of your money back. If you begin attending classes but leave before completing your course work , you might be able to get some of your money back. Also find out the school s return - of - aid po...

### Chunk label: partial

- **Customer:** I see, and how do I know if I am eligible for VA vocational rehab and employment?
  **Reply:** Review VA Vocational Rehab and Employment VR&E eligibility requirements for Veterans and active - duty service members
  **Chunk (retrieved-only) `If I m still on active duty, am I eligible for Vocational Rehab and Employment?`:** If I m still on active duty, am I eligible for Vocational Rehab and Employment?

- **Customer:** That's a start. And should I want to change my address, does it suffice if I do it in my online profile?
  **Reply:** Yes, changing your address in your online profile will update your information across several VA benefits and services.
  **Chunk (retrieved-only) `Change your address through your VA.gov profile`:** Find out how to change your address on file with VA

- **Customer:** Does my state government offer financial aid?
  **Reply:** Yes. Your state government is another source for financial aid.
  **Chunk (retrieved-only) `When it comes to paying for college, career school, or graduate school, federal student loans can offer several advantages over private student loans.`:** If you apply for financial aid , your school will likely include student loans as part of your financial aid package. It s important to understand what types of loans you are offered. Generally , there are two types of student loans federal and private. Federal student loans and federal parent loans...

- **Customer:** Hello, I wonder what happens if I am already receiving help?
  **Reply:** If you already receive the help, you can register in the Direct Deposit.
  **Chunk (retrieved-only) `Already receiving benefits`:** It s quick and easy to sign up for the card. Call the toll - free Direct Express hotline at 1 - 800 - 333 - 1795. Also , Social Security can help you sign up.

- **Customer:** What should I bring to become an escort vehicle driver?
  **Reply:** You need your driver's license and additional ID. The DMV Document Guide shows the whole list of acceptablr ID.
  **Chunk (retrieved-only) `How do I get certified as an escort vehicle driver?`:** To get your escort vehicle driver certification go to a DMV office that offers the escort driver certification test complete the Vehicle Escort Driver Application PDF [2] MV-65 take the written test 3

- **Customer:** I am a U.S. citizen. What documents will I need?
  **Reply:** If you don't have the documents required, you can use your employee ID card, but it must not be expired and it must include your date of birth.
  **Chunk (retrieved-only) `What other documents do I need?`:** We require citizenship documentation only if you are a U.S. citizen and you have NOT already established U.S. citizenship with us.

- **Customer:** no, we haven't gotten one but I am helping someone with an active complaint
  **Reply:** Has the complaint not been resolved with the CSR?
  **Chunk (gold) `Complaint process`:** If a complaint has been filed against you , a Consumer Services Rep from the DMV will contact you in an attempt to resolve this complaint. The CSR will explain the nature of the complaint and will also inform you of your rights, responsibilities, and your liability. If the complaint is not resolved ...

- **Customer:** Please tell me how to request a board appeal. I don't quite understand the process.
  **Reply:** Would you like to request a board appeal?
  **Chunk (retrieved-only) `Can I request a Board Appeal?`:** Can I request a Board Appeal?

- **Customer:** I would also like to ask, how can I process the transfer of ownership of a vehicle of someone who has already died?
  **Reply:** Use this checklist to help you transfer the ownership when the vehicle owner is deceased PDF MV-843
  **Chunk (retrieved-only) `Transfer the of a vehicle (buy, sell, or give away)`:** See Buy or sell a vehicle transfer ownership [7 ]

- **Customer:** Hi, I'd like to know how much will my service member pay for dependent coverage?
  **Reply:** Do you want to continue receiving dependent coverage after age 18?
  **Chunk (retrieved-only) `How much will my service member pay for dependent coverage?`:** How much will my service member pay for dependent coverage?

### Chunk label: irrelevant

- **Customer:** Hello, sir or ma'am. I came here to find more information, perhaps you can help me.
  **Reply:** Would you like to learn more about other VA benefits and services?
  **Chunk (retrieved-only) `Veterans Affairs`:** Veterans Affairs

- **Customer:** No. I mean, what can I do if I'm a veteran in need of help?
  **Reply:** In that case you can connect with our caring, qualified Veterans Crisis Line responders for confidential help. Many of them are Veterans themselves. This service is private, free, and available 24/7.
  **Chunk (retrieved-only) `Follow us`:** Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

- **Customer:** No, and I'm not here to read charts.
  **Reply:** Unfortunately, no relevant information is found.
  **Chunk (retrieved-only) `If I m on probation or parole, can I get federal student aid?`:** If I m on probation or parole, can I get federal student aid?

- **Customer:** This reminds me that I have doubts, as I said before, with mediacare services, there are others available, right?
  **Reply:** Correct. We continue to expand the services available online. Visit our online services page to see a complete list, including the newest services to help you manage your information. You can also search our comprehensive FAQs section for help with specific retirement issues.
  **Chunk (retrieved-only) `Additional Information`:** Get Your Social Security Benefit Verification Letter Online Your Right To Question The Decision Made On Your Claim

- **Customer:** I want to open a My Social Security account but I'm not sure if I can
  **Reply:** Do you have a fraud alert or a security freeze on your credit report?
  **Chunk (retrieved-only) `Contacting Social Security`:** We also want to make sure you receive accurate and courteous service. That is why we have a second Social Security representative monitor some telephone calls.

- **Customer:** Can I do my DMV transactions online?
  **Reply:** Yes, you can sign up for MyDMV for all the online transactions needed.
  **Chunk (retrieved-only) `Online Manual Orders`:** Most DMV manuals are available online through the DMV Publications [11] page. This includes the Online Driver's Manual and Study Guide with quizzes [12].

- **Customer:** I don't know what those requirements are.
  **Reply:** Do you know who is considered a teacher?
  **Chunk (retrieved-only) `How do I know if the information on this page applies to me?`:** If you don t know who your loan holder is , you can find out by logging in to My Federal Student Aid.

- **Customer:** If it s been more than one year since you got married or had or adopted a child
  **Reply:** we may pay you back only to the date we received your claim for additional disability for the dependent or , in some cases , up to a year before before this date .
  **Chunk (retrieved-only) `Follow us`:** Veterans Affairs Facebook Veterans Affairs Instagram Veterans Affairs Twitter Veterans Affairs YouTube

- **Customer:** No, I was not able to set that up.
  **Reply:** Were you able to agree to the terms of service agreement?
  **Chunk (retrieved-only) `Set Up or Change Your Direct Deposit of Benefit Payment`:** Do you want to set up or change the direct deposit of your benefit payment? We are constantly expandingand improving our online services, including the ability to set up or change your direct depositinformation. If you already receive Social Security or Supplemental Security Income SSI benefitsand y...

- **Customer:** Yes, unfortunately.
  **Reply:** Then you can recertify early to have your new income taken into account right away.
  **Chunk (retrieved-only) `Federal Student Aid IT Standards`:** The IT Standards Library identifies federal, Department and Federal Student Aid specific IT standards directly pertinent to Federal Student Aid's acquisitions.

### Reply verdict: all claims supported: yes

- **Customer:** Hello can I get my letter online?
  **Reply:** You are asking how to get your letter online, correct?
  **Labels:** Benefit Verification Letter  | Social Se#1_0#t_1=partial, Benefit Verification Letter  | Social Se#2_0#t_0=partial, Benefit Verification Letter  | Social Se#2_0#1=partial, Benefit Verification Letter  | Social Se#1_0#1=partial
  **has_factual_claims:** False

- **Customer:** Hello I need information about what to bring to the DMV office?
  **Reply:** don't have the vehicle title?
  **Labels:** Change name on title after lease buyout#3_0#11=partial, How to transfer a registration to anothe#3_0#t_2=partial, Get a CDL#1_0#t_7=partial, Replace a title certificate#1_0#t_19=partial
  **has_factual_claims:** False

- **Customer:** I've noticed that not all of the documents I sent to VA are visible online. Is it possible that some of them are missing?
  **Reply:** Yes, you can also track the status of an open VA health care appeal.
  **Labels:** Aid for Military Families | Federal Stud#1_0#t_6=irrelevant, VA Health Care | Veterans Affairs#1_0#22=supports, VA Benefits For Service Members | Vetera#1_0#29=irrelevant, VA Benefits For Service Members | Vetera#1_0#t_28=irrelevant
  **has_factual_claims:** True

- **Customer:** Hello there, i'm looking for some info about how to remove a lienholder from a title.
  **Reply:** I understand that you want to remove a lienholder from a title certificate?
  **Labels:** Remove a lienholder from a title#1_0#t_0=partial, Remove a lienholder from a title#1_0#t_1=partial, Remove a lienholder from a title#1_0#2=partial
  **has_factual_claims:** False

- **Customer:** Also, for application. After I submit my application, what happens next?
  **Reply:** Once your application is complete and accurate, a repair shop record will be issued to you.
  **Labels:** How to Review and Correct Your FAFSA® Ap#1_0#t_2=irrelevant, Total and Permanent Disability Discharge#1_0#t_18=irrelevant, FAFSA® Help | Federal Student Aid#1_0#9=irrelevant, Open a repair or body shop#3_0#15=supports, Open a repair or body shop#3_0#16=partial
  **has_factual_claims:** True

- **Customer:** No, not in New York.
  **Reply:** Unfortunately, no relevant information is found.
  **Labels:** Surrender (return or turn in) your plate#3_0#2=irrelevant, Traffic Violations Bureau#3_0#t_0=partial, Surrender (return or turn in) your plate#3_0#3=irrelevant, Register a vehicle when you are out-of-s#1_0#1=irrelevant
  **has_factual_claims:** False

- **Customer:** I had a relatively good overall experience, can I mention that?
  **Reply:** Of course, that would be beneficial to all in that department.
  **Labels:** Feedback Center#1_0#5=supports, IT Standards Library | Federal Student A#1_0#t_8=irrelevant, Contracting Information | Federal Studen#1_0#t_4=irrelevant, Contracting Information | Federal Studen#1_0#5=irrelevant
  **has_factual_claims:** True

- **Customer:** There's more to passenger class than meets the eye. Okay, that's it. But what if I have a pick-up truck that weighs less than 6,001 pounds empty?
  **Reply:** Then you may register it in the passenger class if it meets our conditions.
  **Labels:** Register a pick-up truck as 'passenger' #1_0#17=partial, Register a pick-up truck as 'passenger' #1_0#1=supports, Register a pick-up truck as 'passenger' #1_0#t_16=partial
  **has_factual_claims:** True

- **Customer:** Do you know THE MORTGAGE PAYMENT RULES? What should I do if I have trouble paying my mortgage?
  **Reply:** contact your loan servicer right away
  **Labels:** VA Help To Avoid Mortgage Foreclosure | #1_0#7=partial, VA Help To Avoid Mortgage Foreclosure | #1_0#t_6=partial, VA Help To Avoid Mortgage Foreclosure | #1_0#6=supports
  **has_factual_claims:** True

- **Customer:** One more concern about the family members eligibility. Could you please inform me what family members would may be eligible?
  **Reply:** Do you have a stepchild, grandchild, step grandchild, or adopted child could be eligible.
  **Labels:** Explore The Benefits You May Be Due#1_0#6=partial, Benefits Planner: Survivors | If You Are#2_0#12=supports, Explore The Benefits You May Be Due#2_0#3=partial, Explore The Benefits You May Be Due#1_0#3=partial
  **has_factual_claims:** True

### Reply verdict: all claims supported: no

- **Customer:** and what can cause my disability to get taken away if they review?
  **Reply:** Two things can cause us to decide that you are no longer disabled and to stop your benefits. if you work at a level we consider " substantial" or if we decide that your medical condition has improved to the point that you are no longer disabled .
  **Labels:** Benefits Planner: Disability | Are You W#2_0#5=supports, Disability Benefits | Social Security Ad#2_0#5=partial, Tickets received in New York City#3_0#9=irrelevant, Benefits Planner: Disability | Approval #1_0#18=irrelevant
  **Unsupported claims:** ['Benefits can stop if you work at a level we consider "substantial"']

- **Customer:** Were can I find a copy of the MPN for a Direct PLUS Loan?
  **Reply:** You can download the PDF for the MPN for Direct PLUS Loans. This can be used for Direct PLUS Loans that are eligible for graduate/professional students.
  **Labels:** PLUS Loan Application | Federal Student #1_0#3=partial, Parent PLUS Loan Application | Federal S#1_0#3=partial, MPN for Graduate Students | Federal Stud#1_0#7=supports, PLUS Loan Application for Graduate Stude#1_0#3=partial
  **Unsupported claims:** ['You can download the PDF for the MPN for Direct PLUS Loans']

- **Customer:** Can I do my DMV transactions online?
  **Reply:** Yes, you can sign up for MyDMV for all the online transactions needed.
  **Labels:** Registrations#3_0#t_5=irrelevant, Information about transaction entries#3_0#27=irrelevant, Temporary surrender of vehicle plates (s#3_0#4=irrelevant, Top 5 DMV Mistakes and How to Avoid Them#3_0#15=partial
  **Unsupported claims:** ['You can sign up for MyDMV for all the online transactions needed']

- **Customer:** can we select a provider or do they make us talk to the next available person?
  **Reply:** You can ask for a provider of a specific gender if that makes you feel more comfortable . If you don't have a VA primary care provider call your nearest VA medical center and ask to speak to the MST coordinator and they will help you.
  **Labels:** VA Benefits For Service Members | Vetera#1_0#t_28=irrelevant, VA Benefits For Service Members | Vetera#1_0#29=irrelevant, How To Apply For VA Health Care | Vetera#1_0#16=irrelevant, Military Sexual Trauma (MST) | Veterans #1_0#8=supports
  **Unsupported claims:** ['the MST coordinator will help you']

- **Customer:** It is, yes
  **Reply:** You will need to get one.
  **Labels:** New York State Insurance Requirements#3_0#10=irrelevant, Replace or transfer personalized plates#1_0#8=irrelevant, Order picture and professional plates#1_0#12=irrelevant, Schedule and take a road test#1_0#28=partial
  **Unsupported claims:** ['You will need to get one (schedule/take a road test)']

- **Customer:** I see what you mean. Is it okay if I ask a follow-up question? What resources can I use to learn more?
  **Reply:** You can visit our sites to request more information.
  **Labels:** my Social Security | Security and Protec#2_0#t_18=irrelevant, my Social Security | Security and Protec#1_0#18=irrelevant, my Social Security | Security and Protec#1_0#t_18=irrelevant, Benefits Planner | Social Security Admin#2_0#5=partial
  **Unsupported claims:** ['You can visit our sites to request more information.']

- **Customer:** not
  **Reply:** No, you may be able to get the benefits if you do not meet the requirements
  **Labels:** How To Apply For A Veteran ID Card | Vet#1_0#2=partial, VA Benefits For Service Members | Vetera#1_0#29=irrelevant, Aid for Military Families | Federal Stud#1_0#t_6=irrelevant, VA Benefits For Service Members | Vetera#1_0#t_28=irrelevant
  **Unsupported claims:** ['You may be able to get the benefits if you do not meet the requirements']

- **Customer:** So I won't be able to do anything until I get my ID, after which I'll have to wait to make adjustments and then wait for a newer ID? Sounds like a lot of work for a basic task.
  **Reply:** You do not need to order new DMV documents with your new address, so you just have to wait for the ID that is already on the way.
  **Labels:** After You Apply For An Eligibility Deter#1_0#4=irrelevant, Eligibility For VA Health Care | Veteran#1_0#t_7=irrelevant, Foreign Programs | Veterans Affairs#1_0#15=irrelevant, How to change your address#1_0#2=supports
  **Unsupported claims:** ['you just have to wait for the ID that is already on the way']

- **Customer:** Sure, I would also like to know how you determine the amount that is given in the refund?
  **Reply:** for example, you paid 137.50$ to register your vehicle for two years. In the amount of money you paid is included 62.50$ for the two years registration, that is 31.25$ per year, there's also included 50$ for the tittle certification and the final 25$ is for the vehicle registration.
  **Labels:** Refunds and transfer credits for surrend#3_0#4=supports, Manage Your Retirement Benefits | SSA#1_0#7=irrelevant, Surrender IRP registration and plates#1_0#7=partial, Escrow accounts#3_0#28=irrelevant
  **Unsupported claims:** ['the final 25$ is for the vehicle registration (chunk says $25 is for vehicle plates)']

- **Customer:** It was a partial denial, by the way.
  **Reply:** You may appeal the denial, indeed. The procedure is simple. Just write to DMV within 30 days from the denial's date. Proper FOIL request number and description of what was denied must accompany your writing.
  **Labels:** File a Freedom of Information Law (FOIL)#1_0#25=supports, Restore license after revocation#1_0#31=irrelevant, After You Apply For An Eligibility Deter#1_0#17=irrelevant
  **Unsupported claims:** ['Appeal must include the proper FOIL request number (chunk requires the date of the record request)']

## Order change: before and after (position bias check)

The first run (judge digest `10de3b3964a1f4a7`) showed candidates as retrieved order, then remaining gold; the review fix puts gold first in membership and shows a seeded shuffle (digest `e16652f726ba8e14`). Same 300 turns, same model, new calls.

| set | order | n | supports | partial | irrelevant |
|---|---|---|---|---|---|
| gold sections | old | 302 | 217 (71.9%) | 78 (25.8%) | 7 (2.3%) |
| gold sections | new | 302 | 216 (71.5%) | 79 (26.2%) | 7 (2.3%) |
| retrieved-only | old | 835 | 35 (4.2%) | 371 (44.4%) | 429 (51.4%) |
| retrieved-only | new | 835 | 31 (3.7%) | 366 (43.8%) | 438 (52.5%) |

Grounded-eligible share: old 209/300 = 69.7%, new 207/300 = 69.0%. Turns eligible in both 206, only old 3, only new 1.

Same 300 turns in both runs: True. Turns where any chunk label differs: 46 (the label of a chunk compared by id, whatever its position). Turns where all_claims_supported flipped: 2.

## Observations

- Position bias did not matter: showing gold first in membership with a seeded shuffled order changed gold `supports` from 71.9% to 71.5%, retrieved-only `supports` from 4.2% to 3.7% and grounded-eligible from 69.7% to 69.0% (209 to 207 turns; 206 in both). 46 turns have at least one chunk label that differs, which is ordinary judge noise at this size. The fix is a correctness and safety change, not a numbers change.
- The run is clean after the order change: 300/300 verdicts parsed, every candidate labelled exactly once, no inconsistent verdicts. Cost on the subscription was 4.6 min wall at 4-way concurrency, far below the 10 s/call planning figure (the full pool of 26,476 train turns would be about 6 h at the same rate, possibly across usage windows).
- Gold sections are labelled `supports` for 72% of the turns that have one and `partial` for 26%; `irrelevant` is rare (2%). The `partial` gold sections are shorter (median 157 characters against 278 for `supports` gold) and come from three patterns: very short heading-like sections ("Sign up or log into MyDMV [6 ]") behind a reply that adds detail, `respond_no_solution` replies ("no relevant information is found") whose reference span holds no claim, and replies that quote a neighbouring span of the same section. These are judged conservatively, which is the safe direction for a "grounded-eligible" filter.
- Retrieved-only chunks are `supports` only 4% of the time (BM25 recall@3 of gold is 0.20 in G.2), so almost all positive evidence comes from gold sections added to the candidates. Retrieval-only grounding would be mostly distractors; the gold union is what makes the labelled set usable. Distractors are plentiful (66% of turns have a retrieved chunk labelled `irrelevant`).
- Dialogue act matters: `respond_solution` turns carry factual claims 98% of the time and are grounded-eligible 92%; `query_condition` replies are mostly clarifying questions (claims 16%, eligible 15%) and `other` replies (greetings, acknowledgements) have no claim and no `supports` chunk. Training grounded rows should come from `respond_solution`; the other two feed `small_talk` / `not_covered` style variants.
- Where the judge looks off or debatable:
  - `has_factual_claims` is true for some near-empty replies ("Of course, that would be beneficial to all in that department." backed by a Feedback Center chunk; "Do you have a stepchild, grandchild ... could be eligible." phrased as a question). The claim test is slightly liberal on short replies, so a `supports` label on such a turn is weak evidence.
  - Some strict unsupported-claim calls: "You can visit our sites to request more information" and "You will need to get one" are flagged although they are generic next steps; and a download claim is flagged when the chunk covers the same form but not the PDF wording. These lower `all_claims_supported` (4.7% of turns), the safe direction.
  - A few `supports` labels rest on a chunk from the right document but whose topic does not match the customer's question (e.g. a repair-shop chunk for a generic "what happens after I apply"), because the real reply itself came from that section: the label is relative to the reply, not to the question. Gold sections come from the reply's own span reference, so this is expected.
  - `all_claims_supported` is high (95%) because replies are paraphrases of their reference spans; the filter will mostly act through the `supports` requirement, not through unsupported claims.
