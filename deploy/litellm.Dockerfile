FROM ghcr.io/berriai/litellm:1.110.3@sha256:1050d2c9ca58399de9cd51df6eb503812af697717f54d2f08c1c30589c75e1f7
COPY litellm/ /opt/codebench-litellm/
ENTRYPOINT ["python", "/opt/codebench-litellm/serve.py"]
