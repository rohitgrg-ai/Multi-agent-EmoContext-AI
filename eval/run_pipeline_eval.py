"""Phase 6, tiers T2/T3: the full six-agent pipeline on eval/eval_dataset.csv (no production code changes).

    python eval/run_pipeline_eval.py --out eval/results/pipeline_eval.json            # all 110 posts
    python eval/run_pipeline_eval.py --out eval/results/pipeline_dry.json --limit 5   # dry run

Runs every post through the production graph with the production OllamaClient, then once more with
NullClient (Ollama-off timing). Records the full state (including the P2 response/critic histories),
per-call timing, Ollama memory, and the label tier of each row (human-reviewed vs assistant-drafted).

Interruption-safe: each finished post is saved to <out>_checkpoint/{llm,fallback}/<id>.json. Rerunning the
same command resumes and processes only missing posts; <out> is written only when every post has both results.
"""
import argparse, csv, hashlib, json, os, subprocess, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "eval"))
warnings.filterwarnings("ignore")
from agents.graph import analyse, build_graph, state_to_dict          # noqa: E402
from agents.llm import NullClient, OllamaClient                        # noqa: E402
from baseline import load_keyword_model, load_sentiment_baseline       # noqa: E402
from model import Predictor                                            # noqa: E402
from run_context_experiment import environment                         # noqa: E402

DATASET = ROOT / "eval" / "eval_dataset.csv"
FROZEN_MD5 = "7fafa3bb3d99b5cf4737c99637f68139"


def memory():
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    free = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip().splitlines()
    return {"swap_used_mb": float(swap.split("used = ")[1].split("M")[0]), "free_pct": int(free.split(": ")[1].rstrip("%")),
            "ollama_ps": ps[1] if len(ps) > 1 else ""}


class Counting:
    """Wraps the real client to time each call; behaviour is unchanged."""
    def __init__(self, inner):
        self.inner, self.calls = inner, []
        self.provider, self.model, self.reason = inner.provider, inner.model, inner.reason

    @property
    def last_error(self):
        return self.inner.last_error

    def ask_json(self, system, user, schema):
        t = time.perf_counter(); result = self.inner.ask_json(system, user, schema)
        call = {"schema": schema.__name__, "seconds": time.perf_counter() - t, "ok": result is not None}
        if result is None:
            error = self.inner.last_error or "unknown"
            call["error"] = error
            call["infrastructure"] = not error.startswith("invalid JSON for")
        self.calls.append(call)
        return result


LLM_KEYS = {"row", "tier", "seconds", "calls", "state", "memory"}
FALLBACK_KEYS = {"id", "seconds", "final_emotion"}
ENV_MUST_MATCH = ("git_commit", "model", "model_digest", "llm_options", "dataset_md5", "frozen_dataset_md5")


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text); handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_done(directory, ids, keys, check):
    """Return {id: record} for valid checkpoint files; report and ignore invalid ones."""
    done = {}
    for pid in ids:
        path = directory / f"{pid}.json"
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            assert keys <= set(record), f"missing keys {keys - set(record)}"
            assert check(record) == pid, "id mismatch"
            assert not any(c.get("infrastructure") for c in record.get("calls", [])), "infrastructure failure"
        except Exception as error:
            print(f"checkpoint {path.name} ignored ({error}); will rerun", flush=True)
            continue
        done[pid] = record
    return done


def warm_up(ollama):
    """Untimed load of the model before timing starts (the previous run did this with curl)."""
    payload = {"model": ollama.model, "messages": [{"role": "user", "content": "hi"}], "stream": False,
               "think": False, "keep_alive": "30m", "options": {"num_predict": 5}}
    ollama.http.post("/api/chat", json=payload).raise_for_status()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-dir", type=Path, help="default: <out without .json>_checkpoint/")
    args = parser.parse_args()
    ckpt = args.checkpoint_dir or args.out.with_name(args.out.stem + "_checkpoint")
    if hashlib.md5(DATASET.read_bytes()).hexdigest() != FROZEN_MD5:
        sys.exit("eval_dataset.csv does not match the frozen hash; stopping")
    rows = list(csv.DictReader(open(DATASET, encoding="utf-8")))
    if args.limit:
        rows = rows[::len(rows) // args.limit][:args.limit]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)), "duplicate post ids in the dataset"
    start = time.perf_counter()

    ollama = OllamaClient()
    if not ollama.is_available():
        sys.exit(f"Ollama is not usable: {ollama.reason}")
    env = {**environment(ollama), "frozen_dataset_md5": FROZEN_MD5}
    env_path = ckpt / "environment.json"
    if env_path.exists():
        first = json.loads(env_path.read_text())
        changed = [k for k in ENV_MUST_MATCH if first.get(k) != env.get(k)]
        if changed:
            sys.exit(f"cannot resume: {changed} differ from the first session in {env_path}")
        if first.get("post_ids") != ids:
            sys.exit("cannot resume: the post list differs from the first session (different --limit?)")
    else:
        atomic_write(env_path, json.dumps({**env, "post_ids": ids, "memory_start": memory()}, indent=1, default=str))
    sessions = json.loads((ckpt / "sessions.json").read_text()) if (ckpt / "sessions.json").exists() else []
    sessions.append({"started_at": env["started_at"], "pid": os.getpid()})
    atomic_write(ckpt / "sessions.json", json.dumps(sessions, indent=1))

    llm_done = load_done(ckpt / "llm", ids, LLM_KEYS, lambda r: r["row"]["id"])
    fb_done = load_done(ckpt / "fallback", ids, FALLBACK_KEYS, lambda r: r["id"])
    print(f"session {len(sessions)} | checkpoint {ckpt} | already done: llm {len(llm_done)}/{len(ids)}, "
          f"fallback {len(fb_done)}/{len(ids)}", flush=True)

    predictor, eb, sb = Predictor(), load_keyword_model(), load_sentiment_baseline()
    failures = 0
    todo = [row for row in rows if row["id"] not in llm_done]
    if todo:
        warm_up(ollama)
        print(f"warm-up done {time.strftime('%H:%M:%S')}", flush=True)
    for row in todo:
        client = Counting(ollama)
        t = time.perf_counter(); state = analyse(build_graph(predictor, client, eb, sb), row["text"]); seconds = time.perf_counter() - t
        tier = "assistant-drafted" if "not human-reviewed" in row["label_source"] else "human-reviewed"
        infra = [c for c in client.calls if c.get("infrastructure")]
        status = (f"calls={len(client.calls)} ok={sum(c['ok'] for c in client.calls)} rev={state['revision_count']} "
                  f"{seconds:5.1f}s")
        if infra:
            failures += 1
            print(f"FAILED llm {row['id']} {status} infrastructure error: {infra[0]['error']} | done {len(llm_done)}/{len(ids)} "
                  f"failures {failures} elapsed {time.perf_counter() - start:6.0f}s", flush=True)
            if not ollama.is_available():
                sys.exit(f"stopping: Ollama is no longer usable ({ollama.reason}); rerun the same command to resume")
            continue
        path = ckpt / "llm" / f"{row['id']}.json"
        atomic_write(path, json.dumps({"row": row, "tier": tier, "seconds": seconds, "calls": client.calls,
                                       "state": state_to_dict(state), "memory": memory()},
                                      ensure_ascii=False, indent=1, default=str))
        llm_done[row["id"]] = json.loads(path.read_text(encoding="utf-8"))
        print(f"llm {row['id']} {tier[:5]} {status} | done {len(llm_done)}/{len(ids)} failures {failures} "
              f"elapsed {time.perf_counter() - start:6.0f}s", flush=True)

    graph = build_graph(predictor, NullClient("evaluation: Ollama off"), eb, sb)
    for row in rows:
        if row["id"] in fb_done:
            continue
        t = time.perf_counter(); state = analyse(graph, row["text"]); seconds = time.perf_counter() - t
        record = {"id": row["id"], "seconds": seconds, "final_emotion": state["final"].emotion}
        atomic_write(ckpt / "fallback" / f"{row['id']}.json", json.dumps(record))
        fb_done[row["id"]] = record
        print(f"fallback {row['id']} {seconds:5.2f}s | done {len(fb_done)}/{len(ids)} elapsed {time.perf_counter() - start:6.0f}s", flush=True)

    missing = {"llm": [i for i in ids if i not in llm_done], "fallback": [i for i in ids if i not in fb_done]}
    if missing["llm"] or missing["fallback"]:
        sys.exit(f"incomplete, not writing {args.out}: missing {missing}; rerun the same command to resume")
    first = json.loads(env_path.read_text())
    report = {"environment": {k: v for k, v in first.items() if k not in ("post_ids", "memory_start")},
              "memory_start": first["memory_start"],
              "llm": [llm_done[i] for i in ids], "fallback": [fb_done[i] for i in ids], "memory_end": memory()}
    atomic_write(args.out, json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print(f"wrote {args.out} ({len(ids)} posts; {len(sessions)} session(s), see {ckpt / 'sessions.json'})", flush=True)


if __name__ == "__main__":
    main()
