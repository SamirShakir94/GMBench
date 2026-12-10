"""Small CLI around dataset validation, execution, resume, and offline rescoring."""

import argparse
import asyncio
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from jsonschema.exceptions import SchemaError, ValidationError

from .data import load_dataset, read_json, strict_json, write_json
from .parsing import PARSERS, RESPONSE_PARSER
from .runner import create_run, load_run, run_session
from .scoring import rescore


def parser():
    cli = argparse.ArgumentParser(prog="gmbench")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("check", "list", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", type=Path, default=Path("manifest.json"))
        sub.add_argument("--tracks", nargs="+")
        sub.add_argument("--stories", nargs="+")
        if name == "run":
            sub.add_argument("--output", type=Path)
            sub.add_argument("--temperature", type=float, default=0)
            sub.add_argument("--max-output-tokens", type=int, default=2048)
            sub.add_argument("--timeout", type=float, default=180)
            sub.add_argument("--retries", type=int, default=2)
            sub.add_argument("--extra-body", type=strict_json, default={})
            sub.add_argument(
                "--extra-body-file",
                type=Path,
                help="Request options as JSON; convenient in PowerShell",
            )
            sub.add_argument(
                "--server-info",
                type=Path,
                help="Optional non-secret serving/version metadata JSON",
            )
    resume = commands.add_parser("resume")
    resume.add_argument("run_dir", type=Path)
    resume.add_argument(
        "--server-info", type=Path, help="Updated non-secret hosting metadata, e.g. a larger context limit"
    )
    score = commands.add_parser("score")
    score.add_argument("run_dir", type=Path)
    score.add_argument(
        "--response-parser",
        choices=PARSERS,
        help="Explicitly rescore with a different parser; original scores stay unchanged",
    )
    for sub in (commands.choices["run"], resume):
        sub.add_argument(
            "--connection-file",
            type=Path,
            help="Private JSON containing base_url, model, api_key",
        )
        sub.add_argument("--base-url")
        sub.add_argument("--model")
        sub.add_argument("--api-key-env", default="OPENAI_API_KEY")
        sub.add_argument(
            "--concurrency",
            type=int,
            help="Default: all selected tracks; turns within a track stay sequential",
        )
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("resume", "score"):
            dataset, metadata = load_run(args.run_dir)
            if args.command == "score":
                filename = (
                    f"rescored-{args.response_parser}.json" if args.response_parser else "rescored.json"
                )
                output = args.run_dir / filename
                write_json(output, rescore(dataset, args.run_dir, args.response_parser))
                print(f"Saved offline scores: {output}")
                return 0
        else:
            dataset = load_dataset(args.manifest, args.tracks, args.stories)
        if args.command in ("check", "list"):
            for track in dataset.tracks:
                print(f"{track.story_id} / {track.track_id}: {len(track.turns)} turns")
            print(
                f"Validated {len(dataset.tracks)} tracks, {sum(len(t.turns) for t in dataset.tracks)} turns"
            )
            return 0

        connection = read_json(args.connection_file) if args.connection_file else {}
        base = args.base_url or connection.get("base_url") or os.environ.get("OPENAI_BASE_URL")
        model = args.model or connection.get("model") or os.environ.get("OPENAI_MODEL")
        key = connection.get("api_key") or os.environ.get(args.api_key_env, "")
        if args.command == "resume":
            settings, output = dict(metadata["settings"]), args.run_dir
            if model and model != settings["model"]:
                raise ValueError("Resume cannot change the tested model; start a new run")
            settings["base_url"] = base or settings["base_url"]
            settings["concurrency"] = (
                args.concurrency if args.concurrency is not None else settings["concurrency"]
            )
            if args.server_info:
                settings["server_info"] = read_json(args.server_info)
        else:
            if not base or not model:
                raise ValueError(
                    "Provide a connection file or --base-url and --model (or their environment variables)"
                )
            extra = read_json(args.extra_body_file) if args.extra_body_file else args.extra_body
            if not isinstance(extra, dict):
                raise ValueError("extra-body must be a JSON object")
            settings = {
                "base_url": base,
                "model": model,
                "temperature": args.temperature,
                "max_output_tokens": args.max_output_tokens,
                "timeout": args.timeout,
                "retries": args.retries,
                "concurrency": args.concurrency if args.concurrency is not None else len(dataset.tracks),
                "extra_body": extra,
                "server_info": read_json(args.server_info) if args.server_info else None,
                "response_parser": RESPONSE_PARSER,
            }
            label = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
            output = args.output or Path("runs") / label
        if (
            settings["concurrency"] < 1
            or settings["max_output_tokens"] < 1
            or settings["timeout"] <= 0
            or settings["retries"] < 0
        ):
            raise ValueError(
                "Concurrency, output limit and timeout must be positive; retries must be nonnegative"
            )
        if args.command == "run":
            create_run(dataset, settings, output)
        summary = asyncio.run(run_session(dataset, settings, output, key))
        print(
            f"{summary['status']}: {summary['correct_turns']}/{summary['authored_turns']} correct; "
            f"story accuracy {summary['average_story_accuracy']:.1%}; records: {output / 'summary.json'}"
        )
        return 0 if summary["status"] == "complete" else 2
    except KeyboardInterrupt:
        print("Interrupted. Saved checkpoints can be resumed.", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, SchemaError, ValidationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
