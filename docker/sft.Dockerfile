FROM cx-voice-base:latest
RUN uv pip install -e ".[data,eval,sft]"
