# Rate Limits (API v1)

The Nimbus Billing v1 API protects shared capacity with a per-key rate limit. Every API key may send up to 600 requests per minute, and this ceiling is the same for all plans. Usage is counted over a rolling one-minute window, so a burst at the end of one minute still counts against the start of the next.

When a key goes over the limit, the API rejects the call with HTTP status 429 and the error code NB-4290. The response carries a Retry-After header with the value 60, meaning the client should stop sending requests for 60 seconds before trying again. Requests that fail authentication are counted too, so a misconfigured client can lock itself out quickly.

The v1 API is in maintenance mode. It receives security fixes only, and new integrations should use the current version instead. Limits for the current version are documented separately.
