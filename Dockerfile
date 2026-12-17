FROM python:3.12-slim-bookworm
WORKDIR /audit
COPY demo/audit/audit.html index.html
COPY demo/audit/abstract.png abstract.png
USER 1000:1000
EXPOSE 8080
CMD ["python", "-m", "http.server", "8080"]
