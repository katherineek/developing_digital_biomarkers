"""Shared paths and helpers. Every script imports this first.

Reuses the workshop package `foodlab` (VLM wrappers with a disk cache, the leaderboard's
scoring code, the USDA food database). Keys come from group_project/.env, which foodlab loads.
"""
import json
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, "workshop_s10"))

import foodlab  # noqa: E402,F401  (loads .env)
from foodlab import vlm as _vlm  # noqa: E402
from foodlab.data import Benchmark  # noqa: E402

# Keep our own call cache inside solution/ so the repo is self-contained.
_vlm.CACHE_DIR = os.path.join(HERE, "cache", "calls")

RUNS = os.path.join(HERE, "runs")
PROMPTS = os.path.join(HERE, "prompts")

# Short names -> OpenRouter model slugs (paid, no free-tier rate limits).
MODELS = {
    "g38f": "openrouter:google/gemini-3.8-flash",
    "g35fl": "openrouter:google/gemini-3.5-flash-lite",
    "g3f": "openrouter:google/gemini-3-flash-preview",
    "gemma31": "openrouter:google/gemma-4-31b-it",
    "qwen235": "openrouter:qwen/qwen3-vl-235b-a22b-instruct",
}

_bench = None


def bench():
    global _bench
    if _bench is None:
        _bench = Benchmark()
    return _bench


class OpenRouterModel(_vlm.VLM):
    """OpenRouter chat model with our own settings, built for many parallel calls.

    Differences to foodlab's OpenRouterVLM: configurable temperature / reasoning effort,
    more robust retries (exponential backoff with jitter), and token/cost accounting.
    Settings other than the defaults get their own cache file, so answers never mix.
    """

    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, name, model_id, temperature=0.0, reasoning_effort=None, max_image_side=1024,
                 timeout=180, retries=6):
        tag = "" if (temperature == 0.0 and not reasoning_effort) else \
            "@t%g%s" % (temperature, "_r" + reasoning_effort if reasoning_effort else "")
        super().__init__(name, model_id, cache_as=model_id + tag)
        self.slug = model_id.split(":", 1)[1]
        self.temperature, self.reasoning_effort = temperature, reasoning_effort
        self.max_image_side, self.timeout, self.retries = max_image_side, timeout, retries
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0,
                      "api_calls": 0, "retries": 0}
        self._ulock = threading.Lock()

    def settings(self):
        return {"model_id": self.model_id, "openrouter_slug": self.slug, "temperature": self.temperature,
                "reasoning_effort": self.reasoning_effort or "provider default (not set)",
                "max_image_side_px": self.max_image_side, "image_format": "JPEG q90",
                "max_tokens_param": "max_new_tokens + 600"}

    def _generate(self, messages, max_new_tokens):
        import base64
        import urllib.error
        import urllib.request
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (expected in group_project/.env)")
        msgs = []
        for m in messages:
            parts = []
            for p in m["content"]:
                if p["type"] == "image":
                    img = p["image"].copy()
                    img.thumbnail((self.max_image_side, self.max_image_side))
                    url = "data:image/jpeg;base64," + base64.b64encode(_vlm._jpeg(img)).decode()
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    parts.append({"type": "text", "text": p["text"]})
            msgs.append({"role": m["role"], "content": parts})
        payload = {"model": self.slug, "messages": msgs, "temperature": self.temperature,
                   "max_tokens": max_new_tokens + 600, "usage": {"include": True}}
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        body = json.dumps(payload).encode()
        last = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                if "error" in data:
                    raise RuntimeError("OpenRouter error: %s" % data["error"])
                self._account(data.get("usage") or {})
                return (data["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                last = "HTTP %d: %s" % (e.code, e.read().decode(errors="replace")[:200])
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(last)
            except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as e:
                last = str(e)[:200]
            with self._ulock:
                self.usage["retries"] += 1
            time.sleep(min(60, 2 ** attempt) + random.random())
        raise RuntimeError("OpenRouter failed after %d attempts: %s" % (self.retries, last))

    def _account(self, u):
        with self._ulock:
            self.usage["api_calls"] += 1
            self.usage["prompt_tokens"] += u.get("prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += u.get("completion_tokens", 0) or 0
            self.usage["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            self.usage["cost_usd"] += float(u.get("cost", 0) or 0)


def load_model(name, temperature=0.0, reasoning_effort=None):
    """Short name from MODELS, or any 'openrouter:<slug>'. Always via OpenRouter, cached on disk."""
    return OpenRouterModel(name, MODELS.get(name, name), temperature, reasoning_effort)


CLASS_TEST = os.path.join(PROJECT, "class_test")


def image_path(meal_id):
    b = bench()
    if meal_id.startswith("TEST-"):
        return os.path.join(CLASS_TEST, "test", "images", meal_id + ".jpg")
    if meal_id.startswith("VAL-"):
        return os.path.join(b.dir, "validation", "images", meal_id + ".jpg")
    return b.image(meal_id)


def validation_ids():
    import pandas as pd
    return list(pd.read_csv(os.path.join(bench().dir, "validation_template.csv")).meal_id)


def test_ids():
    """The 522 class-test photos (added 09.12), in template order."""
    import pandas as pd
    return list(pd.read_csv(os.path.join(CLASS_TEST, "test_template.csv")).meal_id)


_sources = None


def source_of(meal_id):
    """'n5k' or 'january'; known for training, validation AND class-test meals.

    Class-test photos (home-cooked ScaleSnap meals, groups 1-3) go down the 'january'
    (everyday home/restaurant photo) path, the closest match in our training data.
    """
    global _sources
    if _sources is None:
        import pandas as pd
        b = bench()
        v = pd.read_csv(os.path.join(b.dir, "validation_template.csv"))
        _sources = {**dict(zip(b.meals.meal_id, b.meals.source)), **dict(zip(v.meal_id, v.source))}
        t = os.path.join(CLASS_TEST, "test_template.csv")
        if os.path.exists(t):
            _sources.update({m: "january" for m in pd.read_csv(t).meal_id})
    return _sources[meal_id]


# Filled into a prompt's {source_hint} placeholder (numbers from the training labels).
SOURCE_HINTS = {
    "n5k": "a cafeteria plate photographed from directly above. Servings are small (typically "
           "100-300 g in total). The recipes usually contain olive oil and salt, often also garlic, "
           "pepper, vinegar, onions or lemon juice, in small amounts.",
    "january": "an everyday phone photo of a home or restaurant meal. Portions are normal full "
               "servings (typically 200-450 g in total). Only list hidden ingredients such as oil or "
               "butter when the food is clearly cooked or dressed with them.",
}


def render_prompt(template, meal_id):
    if "{source_hint}" in template:
        return template.replace("{source_hint}", SOURCE_HINTS[source_of(meal_id)])
    return template


def split_ids(split, n=None, seed=0):
    """heldout: local_val_ids (our test set, ~583) | fit: rest of training | val: the 974 leaderboard meals."""
    b = bench()
    ids = {"heldout": b.heldout_ids, "fit": b.fit_ids, "val": validation_ids(), "test": test_ids()}[split]
    ids = sorted(ids)
    if n and n < len(ids):
        ids = sorted(random.Random(seed).sample(ids, n))
    return ids


def load_prompt(name):
    with open(os.path.join(PROMPTS, name + ".txt"), encoding="utf-8") as f:
        return f.read().strip()


def run_dir(run):
    d = os.path.join(RUNS, run)
    os.makedirs(d, exist_ok=True)
    return d


def read_answers(run):
    """{meal_id: raw model text} from runs/<run>/answers.jsonl (last line per meal wins)."""
    out = {}
    path = os.path.join(RUNS, run, "answers.jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("text"):
                out[r["meal_id"]] = r["text"]
    return out
