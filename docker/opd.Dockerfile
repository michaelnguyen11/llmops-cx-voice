# No Unsloth here: importing it patches TRL classes.
FROM cx-voice-base:latest
RUN uv pip install -e ".[data,eval,opd]"
