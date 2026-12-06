"""CLI entrypoint for s4000-opt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from s4000_opt.doctor import run_doctor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="s4000-opt",
        description="Moore Threads MTT S4000 (mp_22) diagnostic & optimization toolkit",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect 8xS4000 hardware, MUSA SDK, topology, P2P, and VMM")
    p_doc.add_argument("--json", action="store_true", help="Print full report as JSON")
    p_doc.add_argument("-o", "--output", type=str, default=None, help="Save JSON report to file")

    p_prof = sub.add_parser("profile", help="Run PrivateUse1/MUPTI kernel hotspot profile on MTT S4000")
    p_prof.add_argument("--device", default="musa:0")
    p_prof.add_argument("--tokens", type=int, default=128)
    p_prof.add_argument("--hidden-size", type=int, default=5120)
    p_prof.add_argument("-o", "--output", type=str, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "doctor":
        report = run_doctor()
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(f"=== s4000-opt doctor ({report['hostname']} | kernel {report['kernel']}) ===")
            for chk in report["checks"]:
                print(f"[{chk['status']:4s}] {chk['name']:20s}: {chk['summary']}")
            if args.output:
                print(f"\nSaved full JSON report to {args.output}")
        return 0

    if args.cmd == "profile":
        from s4000_opt.profile import run_builtin_profile

        report = run_builtin_profile(
            device=args.device,
            hidden_size=args.hidden_size,
            tokens=args.tokens,
            output=args.output,
        )
        print(report["table"])
        if args.output:
            print(f"Saved profile JSON to {args.output}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
