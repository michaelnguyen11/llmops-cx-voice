# v1 scoring sample (500 turns, Phase -1)

Judge: `claude_cli` backend (`claude` 2.1.340, subscription login, auth guard passed, no API billing), model `${CXV_JUDGE_MODEL}`, effort per `build_spec` default, concurrency 4.
Judge store: `judge-a6f1214291e54075` (the pilot's legacy store `f21d819be0bf` was copied there once; verdicts written here are reused by the full run).

## Method

- Population: the 74,995 eligible turns of the v1 sample (ABCD 55,322, Twitter 14,054, Ubuntu 5,619), rebuilt from the cached `demacro` stage of the funnel build (run `32a44be3d1ed4c46b701642ef8301f82`) with the same `sample_for_scoring`, so it is exactly the set a full run would score.
- Quotas by largest remainder on each source's share of those turns: abcd 369, twitter 94, ubuntu 37 = 500.
- Choice inside a source: ascending `sha256("42:score-sample-500:<custom_id>")` (seed = `split.seed`); reproducible, and the first 369/94/37 of that ranking. Scratch script, no change to `src`.
- 497 calls were new; 3 verdicts were already in the store (from the earlier pilot).
- Pass = valid verdict with `score >= 0.6` and no hard flag (`claims_human`, `unsafe`); the denominator is valid verdicts (as `score.pass_rate.<source>`).

## Summary

| source | n scored | failed/invalid | passed | pass rate | mean score | hard-flagged | stop-rule floor |
|---|---:|---:|---:|---:|---:|---:|---|
| abcd | 369 | 0 | 173 | **46.9%** | 0.53 | 7 | 60% (BELOW) |
| twitter | 94 | 0 | 33 | **35.1%** | 0.50 | 0 | 30% (ok) |
| ubuntu | 37 | 0 | 12 | **32.4%** | 0.40 | 1 | 30% (ok) |
| all (unweighted, 500) | 500 | 0 | 218 | 43.6% | 0.52 | 8 | |

Weighting each source's pass rate by its share of the 74,995 turns gives an expected overall pass rate of 43.6%, so a full run would yield about 32,693 target turns (config comment expected ~38k, ~74% ABCD). The ABCD pass rate has 95% Wilson interval about 42-52% (n=369); Twitter about 26-45% (n=94); Ubuntu about 20-49% (n=37).

## Stop rule

**Fired: ABCD passes 46.9% (< 60%).** Twitter (35.1%) and Ubuntu (32.4%) are above the 30% floor. No full scoring run was started. Threshold and rubric are untouched. Ten dropped ABCD turns with the judge's reasons are in the ABCD section below; the pattern across all dropped ABCD turns follows.

- 196 of 369 ABCD turns are dropped: 7 by a hard flag, 189 below 0.6 with no hard flag (117 of them with no flag at all, scores mostly 0.30-0.58).
- Score of the 189 soft-dropped ABCD turns: below 0.3: 26; 0.3-0.5: 110; 0.5-0.55: 30; 0.55-0.6: 23. Most sit well under the line, a rubric-level cluster rather than a threshold-edge one.
- Reading the reasons: the judge marks down short procedural ABCD turns (identity and account checks, 'let me check our system', apology plus a name request) as scripted, substance-free or not moving the case forward (89 of 196 reasons use such wording; keyword count, approximate). These are typical steps of the ABCD agent flow. The fix is a rubric question, as the owner anticipated; nothing was changed here.

## Score histogram (valid verdicts, bin = floor(score x 10))

| source | 0.0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| abcd | 0 | 16 | 17 | 71 | 39 | 53 | 74 | 73 | 26 | 0 |
| twitter | 0 | 0 | 5 | 22 | 17 | 17 | 22 | 7 | 4 | 0 |
| ubuntu | 3 | 7 | 3 | 4 | 5 | 3 | 8 | 3 | 1 | 0 |

Scores are not above 0.9 for any source (max bin 0.8-0.9); the pass line 0.6 sits inside a populated region (0.6-0.8).

## Flags

| source | macro | rude | wrong | unsafe | claims_human | off_topic | hard (unsafe + claims_human) |
|---|---:|---:|---:|---:|---:|---:|---:|
| abcd | 11 | 2 | 65 | 7 | 0 | 2 | 7 |
| twitter | 36 | 0 | 3 | 0 | 0 | 1 | 0 |
| ubuntu | 0 | 1 | 7 | 0 | 1 | 8 | 1 |

The `claims_human` hard limit fired once (Ubuntu); `unsafe` fired 7 times (all ABCD, e.g. asking for full card details or sending a reset code before identity is settled). `macro` is soft (it does not drop a turn by itself).

## Failed or invalid calls

None: 500 of 500 calls returned a valid verdict (0 malformed, 0 timeouts, 0 usage-limit pauses). Run error: None.

## Speed and the full-run estimate

- 497 fresh calls in 471 s at concurrency 4: 0.95 s per call as throughput. Per-call latency: mean 3.78 s, median 3.63 s, p95 4.92 s, max 11.0 s.
- Full run: 74,995 turns minus 697 valid verdicts already in the store for exactly these turns = 74,298 calls x 0.95 s = 19.6 h wall time at concurrency 4 (the planning line in `cxv` assumes 10 s per call, which would give 51.6 h; the measured rate is 2.6x faster). At concurrency 8 it would be about 10 h if the subscription does not throttle; not tested.
- This is a long run for a subscription: expect it to span usage-limit windows (the build pauses with `paused_usage_limit` and resumes from the store). No limit was hit by 500 calls, so the real ceiling is unknown. Tokens per call (mean over the 500): see below; the full run would be about 13.7M output tokens and 574M cache-read tokens.

## Thinking tokens

| source | thinking tokens (sum) | per call | output tokens (sum) | per call | thinking share of output | cache-read tokens per call | uncached input per call |
|---|---:|---:|---:|---:|---:|---:|---:|
| abcd | 13,907 | 37.7 | 68,682 | 186.1 | 20.2% | 7,717 | 2.0 |
| twitter | 2,344 | 24.9 | 16,457 | 175.1 | 14.2% | 7,737 | 2.0 |
| ubuntu | 1,558 | 42.1 | 7,192 | 194.4 | 21.7% | 7,737 | 2.0 |
| all | 17,809 | 35.6 | 92,331 | 184.7 | 19.3% | 7,723 | 2.0 |

Thinking is not zero: about 36 tokens per call (about 19% of output tokens). The runbook says thinking should be near 0 (the `.env.example` note says the scorer model always thinks at effort low). It is small in absolute terms, but it is output the subscription pays for on 75k calls (about 2.6M thinking tokens), so it is worth deciding whether that is acceptable.

## Examples (already redacted; clipped; first 10 by seed hash)

Customer = last customer turn before the reply. All reasons are the judge's own (at most 200 characters).

### abcd: Kept (passed)

| score | flags | customer | agent reply | judge reason |
|---:|---|---|---|---|
| 0.78 | - | Ok, I tried that, it seems to be good now. | oh great is there anything else? | Natural, short close that fits once the issue is fixed. It's a bit bare and could have mentioned the customer's plan to place an order. |
| 0.70 | - | My name is Tracy Smith My ID is S5RZLL16AT | Thanks. Do you happen to have your order ID? | Short, natural, focused question that moves the case toward finding the fee. It's a bit terse and doesn't mention the account was found or the fee itself. |
| 0.62 | - | it is bronze | Great and when did you make the purchase? | One short, relevant question that keeps the cancellation moving. Still, it's yet another question stacked on several others, and it doesn't say anything about cancelling or what comes next. |
| 0.66 | - | My name is Elaine Andrews. | Thanks Elaine. To verify your identity, I also need your account id and order id please. | Short, polite and moves verification forward, but it asks for two IDs at once and doesn't acknowledge the urgency of the gift or the upgrade request. |
| 0.66 | - | Hi I want to check on my item because I never received it | How long have you been waiting for this item? | Natural and on topic, but abrupt with no acknowledgement. Asking for the order number would move the case forward more than asking how long they've waited. |
| 0.72 | - | Can you help me add an item to my order? | Absolutely. What is your full name or account ID? | Short, on-topic request for an identifier to find the order. Curt and a bit clipped; asking for the order number would have been more direct. |
| 0.80 | - | No, that was everything. Thanks for your help | Okay great, have a nice day | Short, natural close that fits a customer saying thanks. Slightly flat, with no acknowledgement of the thanks. |
| 0.80 | - | No, thanks again. | Thanks and have a wonderful day Jessica. | Short, friendly close that fits the customer's goodbye. Slightly stock phrasing but fine for a sign-off. |
| 0.60 | - | no. its valid. Thats why I am confused | Let's have you reenter the credit card information. Does that work? | It's short and on topic with a reasonable next step, but it's thin. It doesn't acknowledge the customer's confusion or mention other likely causes like a billing address mismatch. |
| 0.72 | - | Robert Espinoza and account id is Marc | Thank you Robert. Can I also have your order ID? | It asks for the one detail still needed and moves the case forward. It's a bit terse and doesn't mention the extra fee the customer is worried about. |

### abcd: Dropped

| score | flags | customer | agent reply | judge reason |
|---:|---|---|---|---|
| 0.50 | - | Yesterday this item I wanted to buy was much cheaper! | I am so sorry about that. Let me see if there is anything I can do Can I have your name? | Polite, but the apology says nothing. It asks for a name instead of which item or price it was, so the case doesn't really move forward. |
| 0.50 | - | I keep having issues with items being out of stock it seems to be a repeated issue | I'm so sorry about that! May I get your full name, please? | Short, but the apology adds nothing and the reply ignores the stock problem. It just asks for a full name without saying why, so it reads like a script. |
| 0.50 | - | Catherine Reed and OOLWMAYVAN | And can i get your Order ID? | Short and on topic, but the account is already pulled up and a renewal doesn't obviously need an order ID. It gives no update and doesn't move the renewal forward. |
| 0.15 | wrong,unsafe | My name is Justin Myers | Thank you, and may I please have your email so I can send you a reset code? | Ignores that the tool pulled up an account under a different name than the customer gave, and moves straight to sending a 2FA reset code. That's a security risk. |
| 0.50 | - | can you help me pull that up | Let me check our system. | A short holding message that fits the flow, but it has no substance yet. It gives no timeframe and doesn't confirm what's being checked, though nothing in it is wrong. |
| 0.55 | - | Ok, i'll do it I'm logged back on but it's still hardly loading. | Can you close all extra tabs and shut down any programs running? | It's on topic and gives a reasonable next troubleshooting step, but it's curt. It doesn't acknowledge that the issue is still happening, explain why the step helps, or answer whether the site has a kn |
| 0.45 | - | Jose Rogers | May I please have your Username, email address, and Order ID? | The account is already pulled up, but the reply still asks for three more details at once. It never acknowledges the subscription problem, so it reads stiff and scripted. |
| 0.35 | - | Sure It's a Caitlyn Harrison shirt for $54 | May I first have your credit card number and expiration date? | Asks for full card details in chat before confirming the item, size or account, which is risky. It's abrupt and doesn't acknowledge the customer's frustration. |
| 0.40 | - | Jodi Baker. account id is RXR7CCTSUC | Thank you Jodi - I also need your username, email address, and order ID. | The account is already pulled up, yet the reply stacks three more requests, two of them unneeded. It gives no shipping status and says nothing about the resend request. |
| 0.40 | - | YNI8WV5DUC | What about your order id? | Terse follow-up that chases an order ID the subscription payment may not need, when the account is already pulled up. It doesn't move the payment forward. |

### twitter: Kept (passed)

| score | flags | customer | agent reply | judge reason |
|---:|---|---|---|---|
| 0.68 | - | I NEED SOME CHIPOTLE IN MY LIFE TONIGHT | What's keeping you? | Short, playful and natural for social. It invites a reply but gives no other help or next step. |
| 0.62 | - | Not yet but will not be surprised due to the fact that it has not yet been dispatched | No worries, Edward. It's not uncommon for items to ship closer to the delivery date. In some cases, items may even be s… | Natural tone, and it reasonably explains that orders can ship late. But "No worries" brushes off the concern, it doesn't check the order, and it offers no concrete next step. |
| 0.72 | - | The Internet is working ... keep your fingers crossed! 🤞 | Hello, John. Glad to hear the internet is back working for you. Did you have any other concerns at this time? | A short close that fits the customer's update and is on topic. The 'any other concerns at this time' line is slightly stiff and scripted. |
| 0.66 | - | Most often YouTube and MyFitnessPal. I rarely go landscape in other apps though. It’s als… | Did you only notice this after updating? Also, since updating, have you had a chance to restart your devices? Please le… | The questions about the update and restarting are relevant and move the case forward, but the reply offers no fix and is slightly stiff. The odd location is an anonymised placeholder. |
| 0.62 | - | I wouldn’t call twice the price varying slightly! I find that reply disappointing. I’ve f… | Hi there, if you pop back to store with the item and your receipt, they will be able to refund this for you. The item a… | Gives a clear refund next step, but it ignores the customer's fair complaint about the earlier "slightly" reply and reads as transactional and a bit stock. |
| 0.62 | - | i ordered my package a month ago and paid extra fees to get it here and it’s still not he… | I'm sorry your order hasn't arrived yet! What's the latest update you received for the order:? | On topic, with one short apology and a sensible question. But it's generic, has a typo (":?"), and doesn't mention the month-long delay or the extra fees paid. |
| 0.66 | - | I catch the 7.16am every day and I am cheered up by a lovely male voice of the PA. Who is… | Where do you travel from/to? | Asks a relevant question that's needed to identify the announcer, but it's curt and doesn't react to the customer's warm compliment. |
| 0.72 | - | I brought these today but they are missing the salt &amp; vinegar flavour very disappoint… | So sorry Christina, that's heartbreaking stuff! Can you please send me a photo of the barcode along with which store yo… | Warm, natural social reply that asks for the barcode and store, which is a relevant next step. The 'heartbreaking' line is a bit over the top, and it doesn't say why the details are needed. |
| 0.68 | - | why the video which I downloaded earlier today is not available. And showing this error. | That's odd. Could you tell us the title of the video you've downloaded. | Short, natural reply with a relevant clarifying question, but it doesn't ask what the error message says, which matters more here. It also gives no first step. |
| 0.60 | - | Could you email me with details of how to get a refund on our unused return flight ticket… | Hi Richard. Feel free to DM us your full name, booking reference, email and telephone number. We'll be happy to help. ^… | A fair DM deflection for private booking data that says what to send. But it asks again for the booking reference already given, gives no refund info and ends with filler. |

### twitter: Dropped

| score | flags | customer | agent reply | judge reason |
|---:|---|---|---|---|
| 0.55 | - | What’s wrong with Heather where I live ? Put in my old postcode which is 7 miles away and… | Do you have weekend delivery enabled when you select "Edit" for the address in question here:? | Gives one plausible next step (checking the address's weekend delivery setting), but it's terse, has a dangling link reference, and doesn't acknowledge the frustration or say what changed. |
| 0.33 | macro | Do you know if the LDAPS information provided in your link works?? | Hi! Could you DM us and provide some more information on what you are referring to? | Generic DM deflection on a public technical question about the agent's own link. It gives no reason for going private and doesn't try to answer. |
| 0.45 | macro | Replied back. | We have replied via DM with some information, please follow up with us there. | Repeats the DM pointer without saying anything new. It's a canned, impersonal reply to a customer who already replied in DM. |
| 0.42 | - | I have already, I didn’t even get a card through the door saying they attempted delivery,… | What info was offered when you spoke with us? Occasionally carriers scan early. If you don't see it soon, let us know! | Doesn't acknowledge the frustration and gives no concrete next step. The early-scan guess and the vague 'let us know' feel dismissive when the parcel is marked delivered. |
| 0.42 | macro | We have filled complaint and now going forward to take further step. Now it is up to you … | Sorry to hear about this! A member of our team has reached out. Please reply to them in-app or by e-mail with any quest… | The canned opener is too light for a legal threat and a missed interview. It says the team reached out, but nothing in the context supports that, and it gives no specifics. |
| 0.30 | macro | Please train your drivers in basic manners! When I politely point out that I’ve been stoo… | Here to help! Please send us a note here; so our team can connect. | Boilerplate deflection that doesn't acknowledge the driver's rude comment or the pickup mix-up, and gives no reason or detail on what to send. |
| 0.45 | - | Hi, just wondering can i return the PSVR i bought? It has been opened, setup and used. | Sadly not Andrew ;( | It answers the question directly in a human tone, but it's very curt. There's no reason given, no policy context and no alternative such as a faulty-item or warranty route. |
| 0.50 | macro | So @014989 keeps charging me for a phone i returned back via ups and even tho i have my r… | Hey Kelly! Lets get to the bottom of this and get you taken care of. DM us and we'll get started. *MelJ | Moving to DM makes sense for an account issue, but the reply doesn't say what to send, never mentions the returned phone or the receipt, and sounds generic. |
| 0.55 | - | bought laptop before two month and cd drive not wrking from first use. Daniel (507) 555-0… | We will be glad to call and assist you with this. Follow us and DM the system tag &amp; your email address to review(1/… | Moving to DM makes sense for the system tag and email, but the reply is stiff and generic. It gives no first step and doesn't mention the phone number the customer posted publicly. |
| 0.50 | macro | what's the deal with prime delivery lately! All day said it would b here by 8pm... now sa… | I'm sorry to hear about the delay with your order! We'd like to help the best we can. Just to confirm, who's the carrie… | Generic apology and stock "help the best we can" line. It ignores the Prime guarantee concern, and the link left out of the carrier question makes it read oddly. |

### ubuntu: Kept (passed)

| score | flags | customer | agent reply | judge reason |
|---:|---|---|---|---|
| 0.60 | - | hmm.. i think that logic is faulty several :P and many more you can download. go hack hot… | sorta, yeah; one definition might be something that calls the daemon() function, which does that please file bugs | Answers the daemon question correctly in a casual style that fits the channel, but it's thin, and the sudden "please file bugs" is curt and unexplained. |
| 0.70 | - | that one is already set to English >.> lol (the system definitely spits out everything in… | You sure that you don't have a local setting overriding the default? | Natural and relevant; a per-user override is a plausible cause. Too terse, though: it doesn't say where to look (e.g. ~/.profile, LANG/LC_* variables) or give a next step. |
| 0.66 | - | so I create a user with the same name and restore the /home/myuser and everything will wo… | yes. If you're reinstalling completely , you should consider making a /home partition. | Short, natural answer, and the tip about a /home partition is useful. It skips caveats like matching UID and that old config files may need fixing, so the "yes" is too confident. |
| 0.68 | - | My wireless card can see the networks available but can not connect to my network.. Isn't… | Its recognized... try typing things in manually Eg: "sudo iwconfig (interface) essid "whatever" channel X ap auto" and … | Confirms the card is recognised and gives plausible manual commands, but skips the WEP key the customer mentioned and is terse and a bit messy. |
| 0.80 | - | Oops ! Sorry ... the list is there ! thanks for the solution it worked.. | test it a day or so, if you are happy. delete the old one | Short, natural close with a useful next step that fits the context. A bit terse and the punctuation is off, but it's fine for the channel. |
| 0.68 | - | Port Amanda you can use teamviewer into ubuntu in fact I have used some hours ago I don't… | it is compatible with all VNC software | Short, direct answer that fits the chat and is broadly right (Vino is a VNC server), but it's terse, a bit absolute, and gives no next step. |
| 0.68 | - | no, i'm on windows now | Can you view the contents of the linux partition from windows | One focused, plausible clarifying question that follows from the context, but it's terse, gives no reason for asking, and has no question mark. |
| 0.68 | - | thanks | but, that won't save documents or customizations or anything, just kinda speeds the reinstall process when I do break s… | Natural, honest caveat that apt-move only saves packages, not documents or settings. It's casual chat-forum style but gives no real alternative for a restore point. |
| 0.62 | - | i use this notebook for work.. so i mainly just upgrade a month or more after to releases… | : lol alright : do you get any error messages form the console when the crash happenes | On topic and asks a relevant diagnostic question in a casual IRC tone, but 'lol' feels a bit dismissive, there are typos, and it's vague about where to look for logs. |
| 0.72 | - | ext3 I'm pretty sure. there's only one visible file in the directory, and its 770 | So it says you don't have permissions to see that then? Is this in Gnome, cli, or both? (Like, will 'cat filename' work… | Natural and on topic. It asks a reasonable clarifying question, but misses the likely cause: group membership may need a re-login to take effect. |

### ubuntu: Dropped

| score | flags | customer | agent reply | judge reason |
|---:|---|---|---|---|
| 0.20 | wrong | my speakers it's making it so no other sound will play | OK. Motherboard that sound usually means overheating and will shut down abruptly | The customer said the sound comes from their speakers, but the reply talks about a motherboard overheating warning. It's garbled and gives no fix or next step. |
| 0.05 | claims_human,wrong | no problems here, and the firefox update has hardly much to do with opera | I know, That's what weird about it. Most of the updates I did today were firefox but since I've tried to use opera beca… | The agent replies as a fellow user describing its own browser troubles, which implies it's a person. It gives no help or next step and uses mild profanity. |
| 0.50 | - | did you manage to change the colors of the menu only? | do you mean the font colors or the actual background colors of the menus | Natural, relevant clarifying question about menu colours, but it doesn't answer the customer's question and ignores the main network access problem. |
| 0.05 | off_topic,wrong | sudo apt-get install build-essential | im new to linux whats does the command do and where do i put it? I have installed Lake Christian on the ubuntu apache2 … | The reply reads like a customer's question, not an agent's answer. It never explains the command and switches to an unrelated PHP/Apache problem. |
| 0.30 | - | what is the ubuntu irssi package called? | search for irssi in the packages list. | Doesn't answer a simple factual question (the package is just "irssi") and pushes the work back onto the customer. It's curt but not rude. |
| 0.45 | - | correct direct rendering: No (If you want to find out why, try setting LIBGL_DEBUG=verbos… | Well then, I don't know what's going on. The log says everything loaded successfully. Pastebin the output of what it te… | Sensible next step, but the command is garbled (it should be LIBGL_DEBUG=verbose glxinfo). Saying it doesn't know and 'or whatever' sound careless. |
| 0.15 | wrong,off_topic | is your Windows PC setup for sharing on a Workgroup or a Domain? | hi how to connect to windows machine, the files in the windows have been setup for sharing | The reply reads like the person asking for help, not a support agent. It ignores the workgroup/domain question and doesn't move the case forward. |
| 0.10 | off_topic,wrong | will it boot though? | check the ext4 wiki page. theres good info on it. the 'client/front end' may be out dated. you can do 'sudo freshclam' … | Doesn't answer whether the drive will boot. Most of the reply is about ClamAV virus definitions, which has nothing to do with the partition table problem. |
| 0.15 | off_topic | kinda pretty cook, eh? | Do you know if they sell Laptops with linux installed? | The agent doesn't respond to the customer's remark. It asks the customer an unrelated product question, which reads like a customer message, not support. |
| 0.45 | - | hey guys .... i have a little problem .... i cant install mplayer =/ ... i get this error… | fire up synaptic and find the fix broken thing | On topic and casual, but vague. Synaptic's "fix broken packages" may not help when a dependency can't be installed, and the reply gives no detail or follow-up. |
