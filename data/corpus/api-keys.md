# API Keys

Nimbus issues two kinds of key. Live keys start with nb_live_ and move real money. Test keys start with nb_test_ and only touch sandbox data.

You can rotate a key at any time from the dashboard. After rotation, the previous key keeps working for 24 hours so that you can deploy the new one without downtime, and then it stops. An account can hold at most 5 active keys at once; once you reach that cap, revoke an old key before creating another.

Store keys in a secret manager and never commit them to source control. If a key leaks, revoke it immediately instead of waiting for it to expire.
