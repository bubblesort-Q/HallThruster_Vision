# Security Policy

Do not open a public issue for vulnerabilities involving private data, credentials,
model weights, or deployment infrastructure.

Report security concerns privately to the repository maintainers. Include:

- affected version or commit;
- minimal reproduction;
- impact and required privileges;
- whether private experimental data may have been exposed.

The project does not load arbitrary Python model files from untrusted sources.
PyTorch checkpoints should only be obtained from trusted locations.
