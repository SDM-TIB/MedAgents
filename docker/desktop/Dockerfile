FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
COPY requirements.lock.txt .
RUN pip install --no-cache-dir --no-deps -r requirements.lock.txt && python -c "from qwen_agent.agents import FnCallAgent; import uvicorn,starlette"
COPY runtime/ ./
COPY --from=harness /AGENTS.md /agent_prompt.py /guideline_policy.py ./
COPY web/ ./web/
USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=4s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3)"
CMD ["uvicorn","server:app","--host","0.0.0.0","--port","8080","--no-access-log","--no-proxy-headers"]
