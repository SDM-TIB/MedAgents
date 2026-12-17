#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT:?}" "${IMAGE:?}" "${BUCKET:?}" "${CORPUS_SHA256:?}"
gcloud run deploy cardiocite --project="$PROJECT" --region="${REGION:-europe-west3}" \
  --image="$IMAGE" --service-account="cardiocite-run@$PROJECT.iam.gserviceaccount.com" \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=$PROJECT,CC_MODEL=${MODEL:-gemini-4-argon},CC_BUCKET=$BUCKET,CC_CORPUS_SHA256=$CORPUS_SHA256,CC_HTTPS=1" \
  --set-secrets='/run/secrets/tavus=tavus:1,/run/tavus/cardiocite-pal=cardiocite-pal:1,/run/modal/config.toml=cardiocite-modal:1' \
  --allow-unauthenticated --ingress=all --cpu=2 --memory=4Gi --min=0 --max=1 --max-instances=1 --concurrency=40 \
  --session-affinity --timeout=900s --cpu-boost --execution-environment=gen2 --quiet
