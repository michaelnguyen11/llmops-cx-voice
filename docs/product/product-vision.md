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

We fine-tune a small open-weight model in two stages: SFT trains a **voice teacher** on real agent replies, then **on-policy distillation (OPD)** trains the final student on its own replies, graded token by token by the voice teacher and by the stock model (which protects facts, tools and policy). This is the recipe behind public human-like chat models, applied to CX.

| Phase | Data | Outcome |
|---|---|---|
| −1 Public-data dry run | Public support datasets (ABCD, Twitter support, Ubuntu, xLAM) | The full loop works end to end on the GB10 |
| 0–3 4B proof of concept | Real CX conversations | A 4B champion that passes every gate and UAT |
| Scale-up | Same loop | 27–35B models (Gemma 4, Qwen4) once the 4B gate passes |

## Principles

- **Human-like tone, never a claim to be human.** Ozzy always discloses that it is a bot.
- **Behaviour from fine-tuning, facts from tools.** Product knowledge comes from retrieval and tools at inference time, not from model weights.
- **Gates before people.** No model reaches reviewers or customers without passing automated, judge and human gates.
- **Proven open source over custom code.** Unsloth, Hugging Face TRL, MLflow and Ollama do the heavy lifting.
- **Start small, scale on evidence.** 4B first; larger models only when the 4B results justify them.

## Non-goals

- Production serving for customers (handled outside this repo).
- The decision model that routes or resolves cases.
- Teaching the model product facts through fine-tuning.
