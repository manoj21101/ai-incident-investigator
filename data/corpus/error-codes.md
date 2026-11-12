# Error Codes

Nimbus Billing returns a JSON body with a code and a message for every failed request. The most common codes are listed below.

- NB-4010: the API key is missing, malformed, or has been revoked.
- NB-4040: no customer exists with the identifier supplied in the request.
- NB-4090: the request reused a replay-protection key with a different payload than the original call.
- NB-4220: the currency code in the request is not recognised.
- NB-5030: the service is temporarily unavailable; retry with backoff.

Codes beginning with 4 indicate a problem the caller can fix. Codes beginning with 5 indicate a problem on the Nimbus side. Always log the code together with the request ID header so that support can trace the call.
