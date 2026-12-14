# Integrations and API Access

API keys are created under Settings > Developers. Each key can be scoped to read-only or read-write. Keys should be stored in environment variables, never committed to source control. The API rate limit is 600 requests per minute per workspace; exceeding it returns HTTP 429 with a Retry-After header. Webhooks retry failed deliveries up to 5 times with exponential backoff. Revoking an API key takes effect immediately.
