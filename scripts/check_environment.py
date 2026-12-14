#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from hallvision.environment import environment_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    print(json.dumps(environment_report(args.config), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
