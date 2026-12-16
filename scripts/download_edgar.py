"""Download SEC EDGAR 10-K excerpts into data/edgar/.

Usage:
    python scripts/download_edgar.py [--companies JPM GS TRV AFL]
                                     [--max-chars 20000] [--out data/edgar]

Requires network access to sec.gov. Raw filing HTML is cached under
data/edgar/cache/ (gitignored); the bounded Markdown excerpts and
manifest.json are the committed artifacts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrag.edgar import COMPANIES, download_corpus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--companies",
        nargs="+",
        default=["TRV", "AFL", "MET", "ALL"],
        choices=sorted(COMPANIES),
        help="tickers to download (default: TRV AFL MET ALL)",
    )
    parser.add_argument("--max-chars", type=int, default=20000,
                        help="maximum prose characters kept per section")
    parser.add_argument("--out", default=str(ROOT / "data" / "edgar"))
    args = parser.parse_args()
    try:
        manifest = download_corpus(args.companies, args.out, max_chars=args.max_chars)
    except Exception as exc:  # network, lookup or extraction failure
        print(f"EDGAR download failed: {exc}", file=sys.stderr)
        return 1
    for row in manifest:
        print(
            f"{row['ticker']}: {row['file']} "
            f"({row['excerpt_chars']} chars, accession {row['accession_number']}, "
            f"filed {row['filing_date']})"
        )
    print(f"Wrote {len(manifest)} excerpts + manifest.json to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
