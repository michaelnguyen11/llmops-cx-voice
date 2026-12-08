# UAT app (M6)
FastAPI app with login: blind review and draft-edit modes. Talks to the OpenAI-compatible `cx-voice-serve` endpoint (model `cx-voice-uat`, `swift deploy`), logs every decision as an MLflow trace with the reviewer decision attached as human feedback. See docs/specs/specification.md section 2.5 and docs/plans/implementation-plan.md M6.
