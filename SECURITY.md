# Security

Fieldnotes is a local-first, single-workspace application. It has no
authentication, authorization, or tenant isolation, and must not be exposed
directly to the public internet. Published Compose ports bind to localhost
by default.

Document text is treated as untrusted reference material in prompts, uploads
are size- and parser-bounded, and secrets belong in a local `.env` that must
never be committed. Hosted model providers receive query text and retrieved
passages; review their data policies before indexing sensitive documents.

If you find a security issue, please open a private report through GitHub
security advisories for this repository if available, or contact the
repository owner directly. Please do not include real credentials or private
documents in reports.
