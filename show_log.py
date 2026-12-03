"""Pretty-print a run log so a person can follow it step by step.

    python show_log.py logs/run_XXXX.jsonl       # one run
    python show_log.py --latest                  # most recent run
    python show_log.py --latest --full           # include prompts and full outputs
    python show_log.py logs/run_XXXX.jsonl --output   # what the traveller saw, as main.py printed it
"""
import argparse
import sys
import glob
import json
import os


def short(value, n=300):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= n else text[:n] + f"... ({len(text)} chars)"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # non-Latin place names on Windows consoles
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?")
    p.add_argument("--latest", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--output", action="store_true", help="reprint the traveller's output, no network")
    args = p.parse_args()

    path = args.path
    if args.latest or not path:
        logs = sorted(glob.glob("logs/run_*.jsonl"), key=os.path.getmtime)
        if not logs:
            raise SystemExit("no logs yet")
        path = logs[-1]
    n = 100_000 if args.full else 300

    if args.output:
        from main import print_result
        with open(path, encoding="utf-8") as f:
            final = [json.loads(l) for l in f if '"final_output"' in l][-1]
        print_result(final["output"])
        return

    print(f"Log: {path}\n")
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            head = f"#{r['step']:>2} +{r['elapsed_ms']:>6}ms  {r['event'].upper()}"
            ev = r["event"]
            if ev == "input":
                print(f"{head}  {short(r['request'], n)}")
            elif ev == "plan":
                print(f"{head}  categories={r['categories']}\n          why: {r['reasoning']}"
                      f"\n          steps: {r['steps']}")
            elif ev == "tool_call":
                status = "ok" if r["ok"] else f"ERROR {r['error']}"
                print(f"{head}  {r['tool']} ({r['duration_ms']}ms, {status})"
                      f"\n          in:  {short(r['input'], n)}")
                if r["ok"]:
                    print(f"          out: {short(r['output'], n)}")
            elif ev == "llm_call":
                status = "ok" if r["ok"] else f"ERROR {r['error']}"
                print(f"{head}  {r['step_name']} via {r['model']} ({r['duration_ms']}ms, {status})")
                if args.full:
                    print(f"          system: {r['system']}\n          prompt: {r['prompt']}")
                if r["ok"]:
                    print(f"          tokens: {r['usage']}\n          response: {short(r['response'], n)}")
            elif ev == "decision":
                print(f"{head}  {r['what']}: {r['chosen']}  ({r['why']}; {r['alternatives']} alternatives)")
            elif ev == "check":
                print(f"{head}  passed={r['passed']}")
                for v in r["violations"]:
                    print(f"          - {v}")
            elif ev == "error":
                print(f"{head}  {r['error']}\n{r['traceback']}")
            elif ev == "final_output":
                o = r["output"]
                print(f"{head}  status={o['status']}  cost={o['cost']}")
            else:
                print(f"{head}  {short(r, n)}")


if __name__ == "__main__":
    main()
