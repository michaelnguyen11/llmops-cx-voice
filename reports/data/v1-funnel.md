# v1 funnel report (Phase -1, public data, no scoring)

Build: `cxv data build --config configs/data/phase-minus-1.yaml --no-score --no-publish` at main `c347bc8`
(config hash `5338fd4d123c`, seed 42). Nothing scored, published or trained.
MLflow run: `32a44be3d1ed4c46b701642ef8301f82` (`data-build-20261209T131914Z`, experiment `cx-voice`, FINISHED).
All stage caches were recomputed (`clean`, `redact`, `demacro` cached=false). Stage seconds from MLflow: load 195s, format 10s, clean 208s, redact 1,592s, demacro 177s, sample 9s.

## 1. Conversations per source per stage

| stage | abcd | twitter | ubuntu | xlam | bitext | total |
|---|---:|---:|---:|---:|---:|---:|
| load | 10,042 | 794,330 | 897,785 | 60,000 | 26,872 | 1,789,029 |
| clean | 10,040 | 181,250 | 518,662 | 60,000 | 26,872 | 796,824 |
| redact | 10,040 | 181,250 | 518,662 | 60,000 | 26,872 | 796,824 |
| demacro | 10,037 | 179,708 | 517,610 | 59,625 | 26,872 | 793,852 |
| sample | 10,037 | 5,840 | 1,977 | 59,625 | 26,872 | 104,351 |

The `sample` row is what reaches scoring, format and all output files (SFT, OPSD, eval): ABCD whole; Twitter and Ubuntu sampled by whole conversation (hash-ranked, seed 42). `score` and `format` keep these 104,351 conversations.

### Load

- Loaded 1,789,029 conversations. Loader drops: `load.twitter.empty` 5; `load.ubuntu.collapsed_window` 102,215.

### Clean: drop reasons per source

| source | seen | kept | too_few_agent_turns | no_customer_turn | non_english | no_usable_agent_turn | kept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| abcd | 10,042 | 10,040 | 2 | 0 | 0 | 0 | 100.0 |
| twitter | 794,330 | 181,250 | 599,876 | 3,593 | 9,539 | 72 | 22.8 |
| ubuntu | 897,785 | 518,662 | 376,736 | 16 | 722 | 1,649 | 57.8 |
| xlam | 60,000 | 60,000 | 0 | 0 | 0 | 0 | 100.0 |
| bitext | 26,872 | 26,872 | 0 | 0 | 0 | 0 | 100.0 |
| total | 1,789,029 | 796,824 | 976,614 | 3,609 | 10,261 | 1,721 | 44.5 |

`too_few_agent_turns` is `clean.min_agent_turns: 2` (voice sources only). It dominates: Twitter keeps 22.8% and Ubuntu 57.8% of loaded conversations. `non_english` is 10,261 (Twitter 9,539, Ubuntu 722); `no_usable_agent_turn` is 1,721 (Ubuntu 1,649, Twitter 72, ABCD 0).

### Redact

- In = out = 796,824 (redaction rewrites, never drops). Entity rewrites (all types) in 319,396 conversations. 8 workers.

### De-macro

| source | in | out | conversations dropped | % removed |
|---|---:|---:|---:|---:|
| abcd | 10,040 | 10,037 | 3 | 0.03 |
| twitter | 181,250 | 179,708 | 1,542 | 0.85 |
| ubuntu | 518,662 | 517,610 | 1,052 | 0.20 |
| xlam | 60,000 | 59,625 | 375 | 0.62 |
| bitext | 26,872 | 26,872 | 0 | 0.00 |

- Conversation drops: `all_agent_turns_macro` 2,596, `exact_duplicate` 376 (341 duplicate clusters). `near_duplicate` (MinHash 0.85, verified by exact Jaccard) and `dialogue_key_window` did not fire: 0 each.
- Macro turns are marked, not removed: 131,190 agent turns (abcd 19,706, twitter 21,732, ubuntu 89,752); by kind: template 129,953, seed phrase 1,237. Marked turns are never scoring targets (`score.skipped.macro`).

**Stop check (demacro removes more than 60% of any source): not fired.** Largest removal is twitter at 0.85% of conversations.

Agent-turn view (voice sources, agent turns before and after demacro):

| source | stage | conversations | agent turns | marked macro | eligible for scoring | skipped: macro | skipped: short_target | skipped: no_customer_context |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| abcd | redact out | 10,040 | 77,106 | 0 | 67,279 | 0 | 1,278 | 8,549 |
| abcd | demacro out | 10,037 | 77,098 | 19,698 | 55,322 | 18,571 | 1,278 | 1,927 |
| abcd | sample out | 10,037 | 77,098 | 19,698 | 55,322 | 18,571 | 1,278 | 1,927 |
| twitter | redact out | 181,250 | 458,982 | 0 | 453,694 | 0 | 1,401 | 3,887 |
| twitter | demacro out | 179,708 | 455,812 | 18,564 | 432,797 | 17,875 | 1,388 | 3,752 |
| twitter | sample out | 5,840 | 14,824 | 616 | 14,054 | 593 | 42 | 135 |
| ubuntu | redact out | 518,662 | 1,579,712 | 0 | 1,501,991 | 0 | 77,199 | 522 |
| ubuntu | demacro out | 517,610 | 1,577,566 | 87,606 | 1,463,656 | 36,982 | 76,422 | 506 |
| ubuntu | sample out | 1,977 | 6,053 | 334 | 5,619 | 150 | 282 | 2 |

Share of agent turns marked as macro after demacro: abcd 25.5%, twitter 4.1%, ubuntu 5.6%.

## 2. Sample and turns sent to scoring

| source | mode | conversations available | conversations kept | dropped | turns eligible (before sample) | turns to score | quota |
|---|---|---:|---:|---:|---:|---:|---:|
| abcd | whole | 10,037 | 10,037 | 0 | 55,322 | 55,322 | - |
| twitter | sampled | 179,708 | 5,840 | 173,868 | 432,797 | 14,054 | 14,055 |
| ubuntu | sampled | 517,610 | 1,977 | 515,633 | 1,463,656 | 5,619 | 5,622 |
| **total** | | 707,355 | 17,854 | 689,501 | 1,951,775 | **74,995** | max_turns 75,000 |

Turns sent to scoring: 74,995 (budget 75,000; shares abcd 73.8%, twitter 18.7%, ubuntu 7.5%). Base and negative sources (xlam, bitext) pass through unscored.

`format.skipped.short_target` (agent turn under 2 words kept as context, never a target): 268 total (abcd 151, twitter 19, ubuntu 98). Other format counters: `format.skipped.macro_target` 20,648, `format.skipped.history_not_round_start` 2,064.

## 3. PII canary check

Searched every string in `resources/pii_canaries.txt` (3 canaries), case-insensitive and fixed-string, in `.stages/redact.jsonl`, `.stages/demacro.jsonl`, `.stages/*.meta.json`, `sft/{train,dev}.jsonl`, `opsd/{voice,base}.jsonl`, `eval/eval-v1.jsonl` and `manifest.json`: **0 matches in all 11 files. Pass.** The public datasets contain no planted canaries, so this is a negative check on the real outputs; the planting-and-catching test is the redaction unit test.

## 4. Most frequent agent replies (redacted text, clipped to 70 chars)

Before = agent replies (no tool action) in the redact output, all turns. After = the demacro output excluding turns marked as macro (the replies that can still reach scoring). Counts are exact-string counts over the whole source (before the scoring sample).

### abcd

| # | before demacro | count | after demacro (macros excluded) | count |
|---:|---|---:|---|---:|
| 1 | Hello, how can I help you today? | 671 | Can you please let me know your Account ID and Order ID to verify you… | 20 |
| 2 | Have a great day! | 546 | Thank you and have a great afternoon! | 19 |
| 3 | Hello, how may I help you today? | 497 | Do you have the receipt? | 19 |
| 4 | Hello, how can I help you? | 402 | Anything else you need? | 19 |
| 5 | Hi, how can I help you? | 356 | Good morning, how can I help you today? | 19 |
| 6 | Is there anything else I can help you with? | 321 | What is the shipping status of the order? | 18 |
| 7 | Hello, how may I help you? | 317 | Would this be all for today? | 18 |
| 8 | Have a good day. | 304 | Hello! Thank you for contacting us today. How can I assist you? | 18 |
| 9 | Is there anything else I can help you with today? | 288 | Give me your full name or account id | 18 |
| 10 | Have a nice day! | 253 | May I have your full name? | 17 |
| 11 | Hi! How can I help you today? | 242 | Thank you What is your membership level? | 17 |
| 12 | What is your membership level? | 217 | Hello, how are you doing today? | 17 |
| 13 | Have a great day. | 203 | Hello and welcome to AcmeCorp. With whom do I have the pleasure of sp… | 17 |
| 14 | AcmeBrands, how may I help you? | 198 | Hi, How can I help you today? | 17 |
| 15 | Have a nice day | 196 | Will this be all for today? | 16 |
| 16 | Have a great day | 183 | To continue assisting you, may I please get your Account ID and Order… | 16 |
| 17 | Welcome to AcmeBrands. How may I help? | 174 | Is there anything else you need today? | 16 |
| 18 | Thank you. | 169 | Great! Can I help you with anything else today? | 16 |
| 19 | Thank you for contacting Acme. How may I help you today? | 167 | Great, thank you for contacting AcmeCorp and have a good day! | 16 |
| 20 | Thank you. Have a great day! | 166 | Great, thank you and have a great day! | 15 |
| 21 | Hello, how can i help you today | 158 | Give me your full name | 15 |
| 22 | Thank you and have a great day! | 157 | Can you please try logging out of your account and logging back in? | 15 |
| 23 | Can I help you with anything else? | 138 | You're welcome. Anything else? | 15 |
| 24 | Have a good day! | 137 | To verify your identity, I also need your account id and order id ple… | 15 |
| 25 | Is there anything else I can do for you today? | 132 | Thank you for being an AcmeBrands customer! How may I help you? | 15 |
| 26 | Hello! Thank you for contacting us today. How can I help you? | 126 | Will that be all for today? | 15 |
| 27 | Hello. How may I help you today? | 120 | What's your full name? | 15 |
| 28 | Hello, thank you for contacting AcmeCorp, how may I help you today? | 119 | Hello, this is AcmeBrands customer service. How may I help you? | 15 |
| 29 | Is there anything else I can do for you? | 117 | May I have your full name or your account ID? | 14 |
| 30 | Hi how can I help you | 113 | Thanks for shopping with Acme. Have a great day! | 14 |

### twitter

| # | before demacro | count | after demacro (macros excluded) | count |
|---:|---|---:|---|---:|
| 1 | Here’s what you can do to work around the issue until it’s fixed in a… | 568 | 👍 | 41 |
| 2 | You're welcome. | 493 | :) | 25 |
| 3 | Here to help. Send us a note at so our team can connect. | 411 | Thanks for confirming. We'll reach out to you soon. | 20 |
| 4 | We have sent you a Direct Message via Twitter with further instructio… | 380 | Do you have access to your account online? ^Clarissa | 20 |
| 5 | You're welcome! | 304 | I apologize for the inconvenience. If you are still experiencing an i… | 20 |
| 6 | We're here to help! Send us a DM with your email address so we can co… | 243 | Can you DM us your account's email address? We'll take a look backsta… | 20 |
| 7 | We're here to help! Send us a DM with your email address so we can as… | 243 | Please power cycle your network devices and try again: | 20 |
| 8 | Please check your DM's for more instructions. | 184 | Please try safe mode option 4 Restore Default Settings: | 20 |
| 9 | You are welcome. | 181 | Hey there! We'd like to look into this. Please DM us the phone number… | 20 |
| 10 | We're here to help! Send us a DM with your email address and more det… | 156 | Please send us a DM with your account email address + details and we'… | 20 |
| 11 | We're here to help! Send us a DM with your email address so we can fo… | 144 | and send us a Direct Message with your account information so that I … | 20 |
| 12 | We see your outreach and a member of our team will be following up vi… | 133 | I apologize for the poor experience you've had with us. If there is a… | 20 |
| 13 | Please send us a Direct Message, so that we can further assist you. | 127 | You're most welcome. Do let us know if any further assistance is need… | 20 |
| 14 | It seems a member of our team has reached out to you. Please check yo… | 127 | Sorry for the trouble! Please send us a DM with your email address an… | 20 |
| 15 | We're sorry to hear this was your experience. Contact us via and we'l… | 126 | Hi there, did you get your issue resolved? | 19 |
| 16 | We offer support via Twitter in English. Contact us for help in your … | 125 | We're so sorry about that! Please DM us your email address so we can … | 19 |
| 17 | Please follow us via Twitter and let us know so we can send you a DM … | 110 | You're most welcome, do let us know if any further assistance is need… | 19 |
| 18 | Anytime! | 108 | Please follow and DM us for assistance. | 19 |
| 19 | Please follow and DM us. | 102 | Thanks. We'll check and revert at the earliest. | 19 |
| 20 | Most welcome. | 102 | Would you mind private messaging your Adobe ID(Email) so that we can … | 19 |
| 21 | No problem! | 100 | If you ever have questions in the future, don't hesitate to ask. Have… | 19 |
| 22 | Here to help! Send us a note via so our team can connect. | 99 | Hey there! Fingers crossed we'll be able to have it soon, but there's… | 19 |
| 23 | Sorry for the hassle. Please report this to our support team here: an… | 90 | Let's look into that further. Send us a DM and we'll go from there. | 19 |
| 24 | We would like to help you. Please share your details with us here:. W… | 89 | Hi there. Let's look into that. Please make sure you are following us… | 19 |
| 25 | Thanks for the follow. Please check your DM's for further instruction… | 87 | We're here to help. DM us so we can look into this further with you. | 19 |
| 26 | Sorry to hear about that! Can you please contact us via so our team c… | 87 | Factory reset your router, press and hold the reset button on back fo… | 19 |
| 27 | We're so sorry for the trouble. Send us a note via so we can assist. | 87 | We're here to help! Please send us a note here; so our team can assis… | 19 |
| 28 | Here to help! Send us a note here; and our team will be able to assis… | 87 | Please accept our apology for the unfavorable impression you received… | 19 |
| 29 | We're currently reviewing your email and will be in touch shortly. We… | 85 | We have sent you a DM. | 18 |
| 30 | Here to help! Please send us a note via so our team can connect. | 84 | Hi there! Please reach out to and fill out the boxes at the bottom so… | 18 |

### ubuntu

| # | before demacro | count | after demacro (macros excluded) | count |
|---:|---|---:|---|---:|
| 1 | yes | 7,189 | ? | 1,169 |
| 2 | no | 2,412 | :) | 1,136 |
| 3 | np | 1,682 | ^^ | 211 |
| 4 | ok | 1,657 | ^ | 206 |
| 5 | thanks | 1,184 | ;) | 204 |
| 6 | ? | 1,169 | ?? | 179 |
| 7 | :) | 1,136 | :( | 150 |
| 8 | yep | 1,044 | :-) | 115 |
| 9 | yeah | 991 | ??? | 89 |
| 10 | sure | 768 | ... | 75 |
| 11 | nope | 700 | ^^^ | 73 |
| 12 | yes. | 696 | : | 73 |
| 13 | why? | 656 | =) | 50 |
| 14 | no problem | 616 | :/ | 46 |
| 15 | yup | 540 | - | 38 |
| 16 | lol | 523 | * | 35 |
| 17 | what? | 517 | :\| | 33 |
| 18 | what do you mean? | 494 | ;-) | 30 |
| 19 | Yes. | 466 | >> | 28 |
| 20 | Yes | 460 | ???? | 26 |
| 21 | what are you trying to do? | 392 | ^^^^ | 24 |
| 22 | k | 381 | ) | 21 |
| 23 | cool | 343 | was that to me? | 19 |
| 24 | np :) | 315 | are you on dapper? | 19 |
| 25 | hmm | 310 | :-( | 18 |
| 26 | correct | 305 | yo | 17 |
| 27 | you're welcome | 305 | bugzilla.ubuntu.com | 17 |
| 28 | huh? | 299 | man ln | 17 |
| 29 | yw | 294 | nonsense | 17 |
| 30 | no idea | 277 | yip | 17 |

Reading: the macro rule is working in ABCD and Twitter (greetings, sign-offs and canned DM invitations lead the before list, and the after list tops out at the 20 occurrence threshold). In Ubuntu the after list is led by one-token replies (`?`, `:)`, `^^`); those are under 2 words, so they are `short_target` and are never scored (they stay as context).

## 5. MLflow

- Run id: `32a44be3d1ed4c46b701642ef8301f82`, status FINISHED, tags `cxv.scored=false`, `cxv.publish=false`, `cxv.git_sha=c347bc86...`, `cxv.git_dirty=false`.
- Present on the run (queried with the .env credentials): `stage.<load|clean|redact|demacro|sample|score|format>.out|in|seconds` (e.g. `stage.sample.out` 104351, `stage.demacro.out` 793852), `clean.*` (44), `redact.*` (76), `demacro.*` (14), `format.*` (18) and all 17 `sample.*` metrics (`sample.max_turns` 75000, `sample.turns_to_score` 74995, `sample.<source>.conversations_available|conversations_sampled|turns_eligible|turns_to_score`, `turns_quota` for twitter and ubuntu, `sample.whole_turns` 55322). No `score.*` metrics, as expected for `--no-score`.
- Artifacts: `manifest.json`, `resolved.yaml`, `stage_summary.json`.

## Surprises

- ABCD eligible turns are 55,322, not the 55,471 in the config comment (the earlier figure was computed under older cache keys, before the macro marks of this run; not investigated further). Budget arithmetic is unaffected (74,995 of 75,000).
- Twitter and Ubuntu lose 75.5% and 42.0% of their conversations to `too_few_agent_turns`, before any English or macro rule. The remaining Twitter and Ubuntu pools (179,708 and 517,610) are far larger than the 5,840 and 1,977 sampled, so the sample is sampling, not scarcity.
- 25.5% of ABCD agent turns are marked macro (19,698 of 77,098) after demacro; this is why ABCD scoring turns fall from 67,279 eligible before demacro to 55,322. Ubuntu is 5.6% and Twitter 4.1%.
