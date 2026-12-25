# CX Voice — Product Vision

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review |
| Last updated | 2026-12-08 |
| Related | [PRD](prd.md) · [Architecture](../architecture/architecture.md) · [Specification](../specs/specification.md) · [Implementation plan](../plans/implementation-plan.md) |

## Vision

**Customers talking to Ozzy should feel they are talking to a good OPSWAT support agent, not a chatbot.**

CX Voice is the AI Platform team's LLMOps loop that produces and keeps improving the open-weight "voice" model behind Ozzy. It runs on one Dell Pro Max GB10 and turns real support conversations into a model that writes short, natural, correct replies, without the "Great question! I'd be happy to help…" style of generic assistants.

## The problem

- **Assistant slop.** Off-the-shelf chat models over-explain, hedge, apologise, add bullet lists and close every reply with "Let me know if…". Customers notice it at once, and it lowers trust in the answer.
- **Prompting is not enough.** A persona prompt changes the tone for a few turns, then the default assistant style comes back.
- **No owned model.** We depend on general-purpose hosted models for customer-facing replies, with no way to shape their voice or keep customer data in-house.

## Who it is for

| Who | What they get |
|---|---|
| OPSWAT customers | Fast, natural replies that read like a skilled human agent |
| CX agents | Drafts they can send as-is or lightly edit; their edits teach the next model |
| CX leads | A measurable, reviewable voice that follows support policy |
| AI Platform engineers | A repeatable, versioned loop from data to a served model on hardware we own |

## What success looks like

1. In blind side-by-side reviews, CX agents prefer or tie the CX Voice reply with a real agent reply.
2. An LLM judge, calibrated against humans, mistakes CX Voice replies for a human agent's far more often than the stock model's.
3. No drop in correctness, policy compliance or tool-calling compared with the stock base model.
4. Every model version can be traced back to its data, config and gate results, and rolled back in minutes.

## How we get there

We fine-tune an open-weight model in two stages with [ms-swift](https://github.com/modelscope/ms-swift). First, SFT trains a **voice LoRA** on real agent replies. Then **on-policy self-distillation (OPSD)** trains the model on its own replies, graded token by token by itself reading hidden context (a persona and good agent replies) that the student never sees. The model learns to sound like it does when it knows how a good agent writes. Tool and policy rows are anchored to the stock model so facts and tool calls don't drift.

| Phase | Data | Model | Outcome |
|---|---|---|---|
| −1 Public-data dry run | Public B2B support data (Jira tickets of software vendors, xLAM tool rows) | Qwen3.5-4B | The full loop works end to end on the GB10 |
| 0–3 Proof of concept | Real CX conversations | Qwen3.5-4B | A champion that passes every gate and UAT |
| Target | Same loop | Qwen4-35B-A3B (MoE, 3B active) | The production voice model, once it fits and passes on the GB10 |

## Principles

- **Human-like tone, never a claim to be human.** Ozzy always discloses that it is a bot.
- **Behaviour from fine-tuning, facts from tools.** Product knowledge comes from retrieval and tools at inference time, not from model weights.
- **Gates before people.** No model reaches reviewers or customers without passing automated, judge and human gates.
- **Proven open source over custom code.** ms-swift trains, exports and serves; Hugging Face Hub versions; MLflow tracks. We write only what they don't do.
- **Start small, scale on evidence.** The 4B model proves the recipe; the 35B target uses the same configs once memory and gates check out.

## Non-goals

- Production serving for customers (handled outside this repo).
- The decision model that routes or resolves cases.
- Teaching the model product facts through fine-tuning.
