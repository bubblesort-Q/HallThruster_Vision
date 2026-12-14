# Data directory

Raw and processed experimental data are intentionally excluded from Git.

Suggested layout:

```text
data/
├── raw/
│   └── <campaign>/<capture>.mp4
├── annotations/
│   └── <dataset-version>/
├── manifests/
│   └── <dataset-version>.csv
└── processed/
    └── <dataset-version>/
```

## Minimum dataset record

- camera and lens model;
- distance, angle, exposure, gain, resolution, and frame rate;
- thruster operating conditions;
- view mode: `axial_endface` or `side_plume`;
- ROI definition and calibration file;
- annotation protocol and label version;
- ignition-cycle identifiers.

## Splitting rule

Split data by independent ignition cycle or capture campaign, never by random
adjacent frames from the same recording. Adjacent frames are strongly correlated
and produce misleading test metrics.

## Sensitive data

Do not commit videos or annotations without explicit permission from the data
owner. Check whether metadata, timestamps, laboratory identifiers, or equipment
details must be removed before public release.
