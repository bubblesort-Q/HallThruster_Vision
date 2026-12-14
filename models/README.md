# Model assets

Model binaries are excluded from Git. Create this local layout:

```text
models/
├── checkpoints/
│   ├── axial-endface-unet.pt
│   └── axial-endface-dinov2-decoder.pt
├── pretrained/
│   └── dinov2_vits14_pretrain.pth
├── upstream/
│   └── dinov2/
└── engines/
    └── <target-device>/axial-endface-unet.engine
```

Use `.env.example` as the source of environment-variable names.

## Model release manifest

Every released checkpoint should include:

- task and supported view mode;
- training and validation data versions;
- preprocessing contract;
- class definitions and threshold defaults;
- trained epoch and selection metric;
- PyTorch version used to save the file;
- SHA-256 checksum;
- known limitations.

## Trust

Only load PyTorch checkpoints from trusted sources. `torch.load` compatibility is
backend-specific and checkpoint files must not be treated as safe data files.
