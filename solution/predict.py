"""Ask a VLM about meal photos and store the raw answers.

    python predict.py --prompt v1,v2,v3,v4 --split heldout --n 150      # several prompts in one go
    python predict.py --prompt v2 --temperature 1.0 --split heldout --n 150
    python predict.py --prompt v2 --split val                             # all 974 leaderboard meals

All (prompt x meal) calls go into ONE thread pool, so several prompts run concurrently.
Writes runs/<run>/answers.jsonl and appends this invocation's settings, timing, tokens and cost to
runs/<run>/meta.json (needed for the report: model, version, settings, dates of calls).
Every call is cached (solution/cache/calls): re-running only pays for new or failed calls.
"""
import argparse
import datetime
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import image_path, load_model, load_prompt, render_prompt, run_dir, source_of, split_ids


def run_name(model, prompt, temperature, effort):
    name = "%s__%s" % (model, prompt)
    if temperature != 0.0:
        name += "__t%g" % temperature
    if effort:
        name += "__r" + effort
    return name


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="g35fl")
    ap.add_argument("--prompt", default="v1", help="one prompt or a comma-separated list")
    ap.add_argument("--split", default="heldout", choices=["heldout", "fit", "val", "test"])
    ap.add_argument("--n", type=int, default=None, help="random subset of the split (fixed seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default=None, help="e.g. low | medium | high (default: not set)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--run", default=None, help="run name (only with a single prompt)")
    a = ap.parse_args()

    prompts = [p.strip() for p in a.prompt.split(",") if p.strip()]
    if a.run and len(prompts) > 1:
        raise SystemExit("--run only works with a single prompt")
    vlm = load_model(a.model, a.temperature, a.reasoning_effort)
    ids = split_ids(a.split, a.n, a.seed)
    runs = {p: a.run or run_name(a.model, p, a.temperature, a.reasoning_effort) for p in prompts}
    templates = {p: load_prompt(p) for p in prompts}
    files = {p: open(os.path.join(run_dir(runs[p]), "answers.jsonl"), "a", encoding="utf-8") for p in prompts}
    stats = {p: {"ok": 0, "errors": 0} for p in prompts}

    def one(p, m):
        try:
            return p, m, vlm.ask(image_path(m), render_prompt(templates[p], m), max_new_tokens=a.max_tokens), None
        except Exception as e:  # keep going; failed meals are retried on the next run
            return p, m, "", str(e)[:300]

    started, t0 = now(), time.time()
    jobs = [(p, m) for m in ids for p in prompts]
    with ThreadPoolExecutor(a.workers) as ex:
        futures = [ex.submit(one, p, m) for p, m in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            p, m, text, err = fut.result()
            stats[p]["errors" if err else "ok"] += 1
            files[p].write(json.dumps({"meal_id": m, "source": source_of(m), "text": text, "error": err},
                                      ensure_ascii=False) + "\n")
            if err:
                print("  %s %s failed: %s" % (p, m, err))
            if i % 100 == 0 or i == len(jobs):
                print("  %d/%d calls  (%.0fs)" % (i, len(jobs), time.time() - t0), flush=True)
    for f in files.values():
        f.close()

    # Usage is shared across prompts in this invocation; recorded once per run with that note.
    for p in prompts:
        path = os.path.join(run_dir(runs[p]), "meta.json")
        meta = json.load(open(path)) if os.path.exists(path) else {"invocations": []}
        meta["invocations"].append({
            "started_utc": started, "finished_utc": now(), "seconds": round(time.time() - t0, 1),
            "prompt": p, "prompt_sha1": hashlib.sha1(templates[p].encode()).hexdigest()[:12],
            "split": a.split, "n": len(ids), "seed": a.seed, "max_new_tokens": a.max_tokens,
            "workers": a.workers, **vlm.settings(), **stats[p],
            "invocation_usage_all_prompts": dict(vlm.usage, cache_hits=vlm.cache_hits, prompts=prompts),
        })
        json.dump(meta, open(path, "w"), indent=1)
    print("done in %.0fs: %s | usage %s" % (time.time() - t0, stats, vlm.usage))


if __name__ == "__main__":
    main()
