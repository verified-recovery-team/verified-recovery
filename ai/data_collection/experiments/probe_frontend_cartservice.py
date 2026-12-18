#!/usr/bin/env python3

import argparse
import csv
import time

from datetime import datetime, timezone
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPCookieProcessor,
    Request,
    build_opener,
)


def main():
    parser = argparse.ArgumentParser(
        description="Measure frontend CartService-backed HTTP latency."
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=181)
    parser.add_argument("--interval-seconds", type=float, default=5)
    parser.add_argument("--timeout-seconds", type=float, default=5)

    args = parser.parse_args()

    if args.samples < 1 or args.interval_seconds <= 0:
        raise SystemExit("Invalid sampling configuration.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    start = time.monotonic()

    with output.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "timestamp_utc",
            "http_status",
            "duration_seconds",
            "transport_error",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for index in range(args.samples):
            scheduled = start + index * args.interval_seconds
            time.sleep(max(0, scheduled - time.monotonic()))

            timestamp = datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )

            request = Request(
                args.url,
                headers={"User-Agent": "VerifiedRecovery-HTTP-Probe"},
            )

            request_start = time.monotonic()
            status = "000"
            error = ""

            try:
                with opener.open(
                    request,
                    timeout=args.timeout_seconds,
                ) as response:
                    status = str(response.status)
                    response.read()

            except HTTPError as exc:
                status = str(exc.code)
                exc.read()

            except (URLError, TimeoutError, OSError) as exc:
                error = str(exc.reason if isinstance(exc, URLError) else exc)

            duration = time.monotonic() - request_start

            writer.writerow({
                "timestamp_utc": timestamp,
                "http_status": status,
                "duration_seconds": f"{duration:.6f}",
                "transport_error": error,
            })
            file.flush()

            print(
                f"[{index + 1}/{args.samples}] "
                f"HTTP={status} duration={duration:.4f}s",
                flush=True,
            )

    print(f"Probe completed: {args.samples} samples")
    print(f"CSV: {output}")


if __name__ == "__main__":
    main()
