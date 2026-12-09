# Grounded citation markers: 50-turn sample (G.5)

Task G.5 (ADR-018, spec 2.2/2.7). Claude chooses which sentence cites which chunk; code inserts the markers. Input: the first 50 grounded-eligible turns (>=1 `supports` chunk and `all_claims_supported`) in the stratified order of the cached G.3 300-turn sample (no relabelling). `rag_context` = the `supports` and `irrelevant` candidates in candidate order (partial chunks left out, as G.4 will). The chunks are in candidate order here; the G.4 builder shuffles supports and distractors BEFORE cite, so real rows will see a different order (cite runs after the final shuffle; results carry `chunk_ids` for the check).

## Run facts

- model `claude-opus-5-5`, backend `claude_cli` (subscription, thinking off), CLI 2.1.340, judge digest `1718b65845d24cb1`
- items 50, sent 50, cited 50, dropped 0 (none)
- wall time 35.2 s (50 CLI calls, concurrency 4)
- markers per kept row (markers -> rows): {1: 43, 2: 6, 3: 1}
- sentences in kept rows 65, cited 58 (89.2%)
- thinking tokens 0.
- hard checks (strip equals original byte for byte; every `n` in 1..len(rag_context); only `supports` chunks cited): all 50 passed; the pilot items were pre-filtered, so zero drops is expected here. Drop paths are covered by unit tests.

## 10 cited examples (original, then cited)

### 1. supports chunks [1] of 1

- original: 'Yes you must inform GI Bill of this information.'
- cited:    'Yes you must inform GI Bill of this information [1].'
- chunks: [1] In what situations do I need to request changes to (supports)

### 2. supports chunks [1] of 1

- original: 'You may qualify if your spouse is a retired worker.'
- cited:    'You may qualify if your spouse is a retired worker [1].'
- chunks: [1] Spouse's Benefits (supports)

### 3. supports chunks [2] of 2

- original: "In that case the record of the default as well as late payments reported before the loan went into default will remain in your credit history. Late payments will remain on your credit report for seven years from when they were first reported. It's important that you fully understand loan rehabilitation and loan consolidation before making your decision."
- cited:    "In that case the record of the default as well as late payments reported before the loan went into default will remain in your credit history [2]. Late payments will remain on your credit report for seven years from when they were first reported [2]. It's important that you fully understand loan rehabilitation and loan consolidation before making your decision [2]."
- chunks: [1] What if I defaulted on my student loan but now I w (irrelevant); [2] Don t get discouraged if you're in default on your (supports)

### 4. supports chunks [3] of 3

- original: 'You can look for our Veteran copayment video posted on Youtube.'
- cited:    'You can look for our Veteran copayment video posted on Youtube [3].'
- chunks: [1] Veterans Affairs (irrelevant); [2] In person (irrelevant); [3] Will I need to pay for any of my care, tests, or m (supports)

### 5. supports chunks [1] of 1

- original: 'Then you may register it in the passenger class if it meets our conditions.'
- cited:    'Then you may register it in the passenger class if it meets our conditions [1].'
- chunks: [1] Can I register my pick-up truck as a 'passenger' c (supports)

### 6. supports chunks [1] of 1

- original: 'Yes, they may still be eligible to receive benefits from your record.'
- cited:    'Yes, they may still be eligible to receive benefits from your record [1].'
- chunks: [1] Next Steps (supports)

### 7. supports chunks [4] of 4

- original: 'As you can see on it, more education equals more money.'
- cited:    'As you can see on it, more education equals more money [4].'
- chunks: [1] Is it true that drug convictions might affect my a (irrelevant); [2] Federal Student Aid IT Standards (irrelevant); [3] Study Abroad for a Semester or Year (irrelevant); [4] Check Out Reasons to Attend a College or Career Sc (supports)

### 8. supports chunks [1] of 1

- original: 'That category is for veterans who were on active duty on September 30, 1990. Does that apply to you?'
- cited:    'That category is for veterans who were on active duty on September 30, 1990 [1]. Does that apply to you?'
- chunks: [1] Category III (supports)

### 9. supports chunks [4] of 4

- original: 'They will have to give you the option to receive a full refund of all course fees or reschedule the course.'
- cited:    'They will have to give you the option to receive a full refund of all course fees or reschedule the course [4].'
- chunks: [1] DMV Point System Summary (irrelevant); [2] Is my personal information kept after I finish the (irrelevant); [3] Is my personal information kept after I finish the (irrelevant); [4] What is the procedure for course cancellation and/ (supports)

### 10. supports chunks [1] of 1

- original: 'you should still use our online retirement benefit application to sign up for just Medicare three months before your 65th birthday'
- cited:    'you should still use our online retirement benefit application to sign up for just Medicare three months before your 65th birthday [1]'
- chunks: [1] You Can Apply For Retirement Benefits Or Medicare (supports)

## Observations

- Single-sentence replies dominate (43 of 50 rows get one marker); multi-sentence replies are cited per sentence, with a chunk reused across sentences (example 3).
- Example 3: the last sentence is advice ("It's important that you fully understand...") rather than a checkable claim and still got `[2]`; Claude is slightly generous on sentences that restate the topic. The rubric says no marker on non-claims; if the full run shows this often, tighten the rubric (the digest change invalidates the cache).
- Example 10 has no terminal punctuation: the marker goes at the end of the sentence.
- Sentence splitting is deliberately coarse (no split after initials, `U.S.`, `Dr.`, list numbers), so a few sentences carry two claims.
