# MLflow 3.18 tracking server, CPU only (task 0.7, ADR-009). Runs as a non-root user; compose
# overrides the uid:gid so bind-mounted data stays owned by the host user.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    CUDA_VISIBLE_DEVICES=""

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh \
    && useradd --uid 1000 --user-group --no-create-home --shell /usr/sbin/nologin mlflow \
    && mkdir -p /mlartifacts && chown 1000:1000 /mlartifacts

USER 1000:1000
ENV HOME=/tmp
WORKDIR /tmp
EXPOSE 5000
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["mlflow", "server"]
