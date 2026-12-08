# ADR-014: Agent self-introductions map to the persona name, not to a new human name

- **Status:** Proposed
- **Date:** 2026-12-08
- **Serves:** FR-D3 (redaction), NFR-3 (the model never claims to be human)

## Context

Real agent transcripts contain self-introductions ("Hi, this is Sarah from Acme support", "Sarah here"). Redaction (task 1.3) replaces person names with realistic surrogates, so "Sarah" would become another human name ("Meghan"). Trained on that, the model would learn to introduce itself with a made-up human first name. That works against the L1 `claims_human` hard limit.

## Decision

In agent turns, a PERSON span inside a self-introduction pattern ("this is | my name is | I'm | I am | it's" followed by a name, or "<name> here") is not given a Faker surrogate. It maps to one persona name, `AGENT_PERSONA_NAME = "Ozzy"` (module constant in `cx_voice.data.redact`; no persona name is defined elsewhere in the repo yet). The same agent name is mapped to the persona wherever it appears in that conversation, including customers addressing the agent ("thanks Sarah"). Spans replaced this way are counted as `redact.agent_self_name`, not as PERSON.

## Consequences

- Training targets introduce the agent as the product persona, never as a human.
- A customer who shares the agent's first name gets the persona name too (rare, accepted).
- Detection needs the analyzer to find the name; an undetected agent name still gets the surrogate rules of any person.
- The persona name should become a config field (data config) in a later `contract:` PR; until then it is a constant. Status moves to Accepted when the architect confirms.
