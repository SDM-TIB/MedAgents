# Demonstrations

* [Offline audit](audit/audit.html) opens locally and requires no credentials. The root Dockerfile packages this static audit. Build with `docker build -t cardiocite-audit .` and run with `docker run --rm -p 127.0.0.1:8080:8080 cardiocite-audit`.
* [Desktop](desktop/) runs with a local text index, a small open excerpt or an authorized local corpus, and your own model. No Google, Modal or Tavus account is required.
* [Web app](app/) contains the research service, tool loop, chat frontend and optional video integration. The public bundle uses an SVG instead of the hosted portrait and background. The runtime source manifest identifies the study files from which the service was adapted.
* [Cloud Run](cloud/) describes the optional deployment of [the live demo](https://cardiocite-492516556185.europe-west3.run.app/). The cloud overlay selects Vertex AI. The hosted configuration uses Frankfurt for Cloud Run, the global Vertex endpoint and external services for retrieval and video. Do not send sensitive information.

The portable service reads CC_MODEL and CC_ENDPOINT and uses the API key mounted at /run/secrets/router. The desktop launcher configures these for you. The web service also requires a retrieval socket and authorized corpus. To rebuild the portable web UI, run `npm ci`, `npm run build` and `npm test` from app/chat with Node.js 22.
