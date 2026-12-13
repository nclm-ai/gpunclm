# Security and privacy boundary

- Input is local-only. No network client or telemetry is included.
- Image bytes are represented in records by a path reference and SHA-256; images are not copied into the records file.
- A path can still reveal local usernames or directory names. Review records before sharing them.
- Do not put secrets in configuration or commit `.env` files.
- Do not use personal or sensitive images without consent and a lawful basis.
- Learning records are append-only in this starter. There is no authenticated multi-user deletion or retention manager yet; do not use it as a production personal-data store.
- Model parameters are not modified by prediction, record writes or working-memory updates.
- No external tool execution, autonomous action, account access or network transmission is implemented.
