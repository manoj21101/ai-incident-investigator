# Webhooks (v2)

Nimbus v2 webhooks deliver event notifications to your endpoint over HTTPS. Your endpoint must answer with a 2xx status promptly; otherwise the delivery is treated as failed.

A failed delivery is retried 5 times using exponential backoff. The first retry happens after 30 seconds, and each following delay doubles. Events that still fail after the final retry are parked in the dashboard, where you can replay them manually.

Each delivery is signed so that you can verify its origin. The signature is an HMAC-SHA256 digest of the raw request body, sent in the Nimbus-Signature-V2 header. Verify it with your endpoint secret before trusting the payload.
