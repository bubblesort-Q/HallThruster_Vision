# Data contract

## Input

Supported sources:

- OpenCV-readable video;
- directory of `bmp/jpg/jpeg/png/tif/tiff` images;
- camera index.

Images are processed as BGR uint8 frames. Color order and normalization are owned
by each model adapter.

## ROI contract

The ROI must identify the field of view used during model training. For fixed
cameras, use absolute coordinates and enforce `source_size`.

For normalized coordinates, `x`, `y`, `width`, and `height` are fractions of the
source frame. Normalization does not guarantee physical scale consistency.

`letterbox` content must be removed before feature extraction so padding does not
bias area, intensity, or future angular measurements.

## Annotation contract

Current axial classes:

- ring outer boundary;
- ring inner hole, converted into a semantic ring mask;
- facula cores.

Do not include dust, reflections, cathode spots outside the ROI, or the outer halo
unless the annotation protocol explicitly changes.

## Splitting contract

At minimum, hold out independent ignition cycles. For cross-device studies, also
hold out entire device or camera domains.

## Validation contract

Each released dataset/checkpoint pair should report:

- ring Dice and facula Dice per held-out cycle;
- centroid, area, and ellipse error for geometry-sensitive uses;
- small-facula recall and false-positive rate;
- intensity and color statistics by camera/exposure;
- annotation provenance and human-review fraction.
