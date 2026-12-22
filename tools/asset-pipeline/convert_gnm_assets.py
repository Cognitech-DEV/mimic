#!/usr/bin/env python3
"""Convert upstream GNM head assets to Mimic's runtime format.

Not yet implemented (ROADMAP v0.3.0). This stub exists so the pipeline
interface is fixed and reviewable before the conversion lands; it refuses
to produce output rather than emitting a placeholder asset.
"""

import sys


def main() -> int:
    print(
        "convert_gnm_assets: not implemented yet (see ROADMAP.md v0.3.0).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
