#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT:?}" "${IMAGE:?}" "${BUCKET:?}" "${CORPUS_SHA256:?}"
mounts='/run/secrets/tavus=tavus:1,/run/tavus/cardiocite-pal=cardiocite-pal:1,/run/modal/config.toml=cardiocite-modal:1'
if [[ -n "${ROUTER_SECRET:-}" ]]; then
  mounts+=",/run/router/api-key=$ROUTER_SECRET"
fi
gcloud run deploy cardiocite --project="$PROJECT" --region="${REGION:-europe-west3}" \
  --image="$IMAGE" --service-account="cardiocite-run@$PROJECT.iam.gserviceaccount.com" \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=$PROJECT,CC_MODEL=${MODEL:-gemini-3.8-flash},CC_SECONDARY=${SECONDARY_MODEL-gemini-2.5-flash},CC_ROUTER_MODEL=${ROUTER_MODEL:-qwen/qwen4-35b-a3b},CC_BUCKET=$BUCKET,CC_CORPUS_SHA256=$CORPUS_SHA256,CC_HTTPS=1" \
  --set-secrets="$mounts" \
  --allow-unauthenticated --ingress=all --cpu=2 --memory=4Gi --min=0 --max=1 --max-instances=1 --concurrency=40 \
  --session-affinity --timeout=900s --cpu-boost --execution-environment=gen2 --quiet
