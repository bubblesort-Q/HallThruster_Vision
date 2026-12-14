# Configuration

The files in `examples/` are version-controlled templates. Copy one outside the
repository or create a local `configs/local/` directory and replace environment
variables with a local environment file or deployment-specific settings.

Paths are resolved relative to the configuration file unless they are absolute.
`${VARIABLE}` and `%VARIABLE%` forms are expanded from the current environment.

## Schema

| Section | Purpose |
| --- | --- |
| `view.mode` | Must match the trained model: currently `axial_endface` |
| `roi` | Crop coordinates, source-size guard, resize strategy |
| `model` | Backend, checkpoint, input size, device and class thresholds |
| `features` | Connected-component and mask-cleaning parameters |
| `diagnosis` | Operating-state thresholds and optional reference profile |
| `runtime` | Frame stride, preview cadence, mask cadence and display behavior |

## Source-size guard

Keep `roi.require_source_size=true` for a calibrated fixed camera. Remove or disable
the guard only when intentionally running the same model on a different camera,
and revalidate scale-sensitive features first.

## Resize modes

- `stretch`: exact model input size, appropriate for an already square ROI.
- `letterbox`: preserves ROI aspect ratio and removes padding before feature
  extraction, appropriate for side-view plume geometry.
