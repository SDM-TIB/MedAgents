# CardioCite on Google Cloud Run

This deployment is a research demonstration. The model serving the interactive demo differs from the frozen study models. Do not treat demo responses as paper results.

The cloud build stages selected files from `../../harness` and `../app` in a temporary directory. The hosting overlay runs inside the image. Set `MODEL` to a supported model ID for the global Vertex AI endpoint. The adapter streams complete claims to the existing citation checks and passes tool calls back to the CardioCite tool service. The Modal application performs retrieval against its existing embedding volume. The Tavus PAL delegates guideline questions to that same service. No OpenRouter key, Google JSON key or token file belongs in the image or repository.

## Source highlights in video calls

The image contains the user interface and the OCR engine. It contains no guideline PDFs, page images, embeddings or page geometry. At runtime, the server can locate a quotation on the cited page with Tesseract. If the match is ambiguous, the viewer shows the original page.

For faster highlighting and table, column and figure selection, pass `--geometry /private/geometry` to `package.py`. This optional directory must contain `locations.zip` and `regions.zip`. Each archive maps the SHA-256 digest of a page image to a JSON array. Locations store token hashes, line identifiers and normalized bounds. Regions store labels, bounding boxes and optional column boxes. The packer places both files under `build/` in the private corpus archive. Keep the directory and archive outside the checkout. No PDF is needed at runtime.

## Model routing

The cloud demo tries Gemini 3.8 Flash and then Gemini 2.5 Flash on Vertex AI. Set `MODEL` and `SECONDARY_MODEL` to choose supported models. An empty `SECONDARY_MODEL` disables the second attempt. An access denial (403 or 404) pauses attempts for that model and operation for five minutes in the current process. Model availability depends on the project.

OpenRouter is optional. To enable it, store the raw key in Secret Manager, grant the service account access to that secret and set `ROUTER_SECRET` to a versioned reference such as `cardiocite-router:1`. Set `ROUTER_MODEL` to a vision and tool model. The default is Qwen4 35B A3B. Only enable this route if the provider may process questions, conversation context and retrieved guideline text and images. Disclose all providers to users before collecting input.

Provider failures can trigger a new attempt with the same question and a fresh tool session. A returned insufficient-evidence answer ends the request.

## Infrastructure prerequisites

Use a dedicated Google Cloud project with billing and the Run, Artifact Registry, Vertex AI, IAM, Cloud Storage and Secret Manager APIs enabled. Provision a private Docker repository and a private bucket with uniform bucket-level access and enforced public access prevention. The run service account is named `cardiocite-run`. Grant it these scoped permissions:

* A custom project role with `aiplatform.endpoints.predict` and `serviceusage.services.use`.
* Storage Object Viewer on the private corpus bucket only.
* Secret Manager Secret Accessor on each of the following three secrets only.

Provision `tavus` with the single environment entry `TAVUS_API_KEY`, `cardiocite-pal` with JSON containing the PAL ID under `pal` and each tool ID under its name from `../app/runtime/call_contract.py`, and `cardiocite-modal` with a dedicated Modal profile in TOML format. Use Secret Manager file input from outside the checkout. The deployment pins version 1. Update those version numbers when rotating credentials. Provision the Tavus PAL and the Modal service referenced in `../app/modal_bridge.py` separately. The PAL contract must match exactly. Do not enable tools beyond the approved list.

## Deployment

Run the commands below from `docker/cloud`. To build the image locally without deploying, run `IMAGE=cardiocite-cloud:local bash build.sh`.

You need authorization for the corpus and the receiving services. The repository does not include the restricted corpus, model credentials or production index. The packer expects the study database, original page images and frozen retrieval manifest. It selects only guideline documents. Keep the resulting archive out of Git and Docker build contexts.

```bash
export PROJECT=your-project REGION=europe-west3
export BUCKET=your-private-bucket
export IMAGE="$REGION-docker.pkg.dev/$PROJECT/cardiocite/demo:your-version"
python3.12 package.py /path/to/authorized/repository /path/to/items.json /private/corpus.tar.gz
export CORPUS_SHA256="$(sha256sum /private/corpus.tar.gz | cut -d' ' -f1)"
gcloud storage cp /private/corpus.tar.gz "gs://$BUCKET/corpus.tar.gz"
gcloud auth configure-docker "$REGION-docker.pkg.dev"
bash build.sh
docker push "$IMAGE"
bash deploy.sh
```

Cloud Run uses a single instance for in-memory sessions, scales to zero and fetches the digest-checked private archive at startup. The public review interface checks visitor addresses against blocklists and limits requests. Use the direct HTTPS service URL. Any additional reverse proxy requires reviewing the client IP boundary. Disable public access if your data agreements disallow displaying cited original pages. Do not submit patient data. Requests can incur Google Cloud, Tavus and Modal charges. Availability of a configured video room does not establish that camera and audio worked on an end user’s device.
