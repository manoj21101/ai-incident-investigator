# Idempotency

To make POST requests safe to retry, send a unique Idempotency-Key header. If Nimbus has already processed a request with the same key, it returns the original response instead of creating a second object.

Keys are remembered for 48 hours. After that window a reused key is treated as a brand new request. A key can be at most 64 characters long; a random UUID is a good default.

Generate the key once per logical operation and reuse it for every retry of that operation. Do not generate a fresh key inside your retry loop.
