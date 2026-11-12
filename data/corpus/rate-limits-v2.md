# Rate Limits (API v2)

The Nimbus Billing v2 API applies rate limits per API key, and the ceiling depends on your plan. Keys on the Standard plan may send up to 1,200 requests per minute. Keys on the Enterprise plan may send up to 4,000 requests per minute. Usage is measured over a rolling one-minute window.

When a key exceeds its limit, the API responds with HTTP status 429 and the error code NB-4291. The response includes a Retry-After header set to 20 seconds. Well-behaved clients should pause, wait for that interval, and then resume with exponential jitter rather than all retrying at the same instant.

Requests that fail authentication do not count toward the limit in v2. If you regularly approach your ceiling, batch your calls or contact sales about a higher tier.
