# SDK and API Defaults

The official Nimbus SDKs ship with conservative defaults. The default request timeout is 45 seconds. After that, the call fails and surfaces a timeout error to your code.

The SDKs retry failed requests 2 times automatically when the cause is a network error or a server-side failure. You can raise or lower this in the client constructor.

The maximum request payload size is 1 MB. Larger bodies are rejected before processing, so upload large files through the file service and reference them by id.
