# Operations Runbook

## Service recovery

If the document search service is unavailable, check the readiness endpoint first. A ready response means the vector store and model provider are reachable. If readiness fails, inspect the service logs using the request ID returned in the response header.

## Backups

Vector data and downloaded local models are stored in named Docker volumes. Back up those volumes before destructive maintenance. Running `docker compose down` preserves the volumes; `docker compose down -v` deletes them.

## Incident escalation

Page the on-call engineer when readiness fails for more than ten minutes or when answer latency remains above the agreed service objective for three consecutive checks.
