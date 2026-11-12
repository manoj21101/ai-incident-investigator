# Webhooks (v1)

Nimbus v1 webhooks deliver event notifications to your endpoint over HTTPS. Your endpoint must answer with a 2xx status promptly; otherwise the delivery is treated as failed.

A failed delivery is retried 3 times at fixed intervals of 10 minutes. After the third retry the event is dropped from the delivery queue and remains visible only in the event log.

Each delivery is signed so that you can verify its origin. The signature is an HMAC-SHA1 digest of the raw request body, sent in the X-Nimbus-Sig header. Verify it with your endpoint secret before trusting the payload. The v1 webhook system is in maintenance mode.
