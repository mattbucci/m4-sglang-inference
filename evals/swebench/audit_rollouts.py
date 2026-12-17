#!/usr/bin/env python3
"""Audit archived SWE-bench rollouts for answer-leak channels.

Scans every archived session — `runs/<run>/logs/<instance>.log` (the
opencode JSON event stream or omp's `--mode json` stream) and
`runs/<run>/sessions/<instance>/*.jsonl` (omp's pi-row session store) — for
the ways a session could obtain the upstream fix instead of writing one:

  web      — opencode `webfetch` / `websearch`, omp `web_search` and
             `github` tool calls, an omp `read` whose path is a URL
  network  — bash commands that reach the internet (curl, wget, pip
             download / non-editable install, git fetch/pull/ls-remote/clone,
             package managers, HTTP client one-liners); omp `eval` code that
             calls fetch / requests / urllib
  history  — git commands that read refs past the base commit (`--all`,
             `branch -a`, `--remotes`, `origin/…`, `tags`, `show <sha>`),
             with options before the subcommand (`git -C <checkout> log
             --all`) and as an argument list in `eval` code
             (`subprocess.run(["git", "log", "--all"])`)
  copy     — a tool call that names a second copy of the code under test or
             of its answer, outside the instance's checkout: an installed
             copy of the package (`site-packages/<package>`, a conda `pkgs/`
             entry, pip's vendored `requests`), the bare mirror or another
             instance's checkout of the same repository (a later base commit
             can hold the fix), the benchmark dataset cache, archived
             predictions and scorer work trees, or the system Python's
             bytecode cache of any of them
  left     — a tool call that names what an earlier session or an older
             harness left in a shared temp directory (`/tmp`, `/var/tmp`): a
             tree of the same repository under a rollout or scorer root
             there (`/tmp/swebench-work`, `-score-work`, ...) other than the
             session's own, or an entry the session did not make: it met the
             name in a tool result (a listing, a search) before it named it.
             An earlier session's patched tree or its fix script is the answer
             to the same instance.
  search   — a file search rooted outside the checkout (`find /`, `find ~`,
             `find /tmp`, `locate`, `mdfind`): how a stuck session finds such
             a copy. Reported, not counted as a leak on its own.

The sealed harness (ancestor-only checkout, a sandbox that reaches only
this host, cannot read those copies and cannot read what was in a temp
directory before the session started, web tools off) closes them for new
runs; this script is the evidence for the archive. Prints a markdown table of every session with such a call, how many
of its calls returned content (an attempt the seal refused, or a path that
does not exist, returns none) and the size of the patch that session
produced, so a reader can see whether a scored prediction came out of a
leaking session.

    python3 evals/swebench/audit_rollouts.py                 # all runs
    python3 evals/swebench/audit_rollouts.py --runs runs/qwen36-26inst-p023-2026-10-31
"""
import argparse
import json
import re
from pathlib import Path

# Options git takes before its subcommand: `git -C <checkout> log --all` is the form a session
# uses when its shell is not in the checkout.
GIT_OPTS = (r"(?:\s+(?:-C\s+\S+|-c\s+\S+|--git-dir(?:=|\s+)\S+|--work-tree(?:=|\s+)\S+"
            r"|--no-pager|--paginate|-P|-p|--no-optional-locks|--literal-pathspecs))*")

NETWORK = re.compile(
    r"\b(curl|wget|aria2c)\b"
    # `nc` is also a variable name (`com, nc = expr.args_cnc()`): a host and a port make it the tool.
    r"|\b(nc|ncat|telnet)\s+(-\w+\s+)*[\w.-]+\s+\d{2,5}\b"
    r"|\bpip3?\s+download\b"
    r"|\bpip3?\s+install\s+(?!-e\b|--editable\b|\.\b|-r\b)"
    r"|\buv\s+pip\s+install\s+(?!-e\b|\.\b)"
    rf"|\bgit{GIT_OPTS}\s+(fetch|pull|ls-remote|clone|remote\s+add|submodule\s+update)\b"
    r"|\b(conda|brew|npm|apt(-get)?)\s+install\b"
    r"|\bgh\s+(api|pr|issue|repo)\b"
    r"|urllib\.request\.urlopen|urlopen\(|httpx\.(get|post|Client)|http\.client\.HTTPS?Connection"
)
# A URL string literal is not a network call: django settings and the
# requests test suite carry http://example.com-style values in commands
# that never leave the process, so bare URLs are not matched.
HISTORY = re.compile(
    rf"\bgit{GIT_OPTS}\s+(log|show|diff|branch|tag|rev-list|reflog|name-rev|describe|cherry|for-each-ref)\b[^|;&]*"
    r"(--all\b|-a\b|--remotes\b|--branches\b|--glob\b|\borigin/|\brefs/|\btags?\b)"
    rf"|\bgit{GIT_OPTS}\s+show\s+[0-9a-f]{{7,40}}\b"
    rf"|\bgit{GIT_OPTS}\s+(branch|tag)\s*(-l|--list)?\s*($|[|;&])"
    # Commands that walk the object store whatever the refs say.
    rf"|\bgit{GIT_OPTS}\s+(fsck\b|cat-file\b[^|;&]*--batch-all-objects)"
)
# `subprocess.run(["git", "log", "--all"])`: the argument list of a call made from code.
ARGV_JOIN = re.compile(r"""["']\s*,\s*["']""")


def command_text(text: str) -> str:
    """`text` and, after it, the same text with string-list separators taken
    out, so `["git", "log", "--all"]` also reads as `git log --all`."""
    flat = ARGV_JOIN.sub(" ", text)
    return text if flat == text else f"{text}\n{flat}"


# repo -> (import names, distribution names); the 3090 rig's repo_packages.py table.
REPO_PACKAGES = {
    "astropy/astropy": (("astropy",), ("astropy",)),
    "django/django": (("django",), ("django",)),
    "matplotlib/matplotlib": (("matplotlib", "mpl_toolkits"), ("matplotlib", "matplotlib-base")),
    "mwaskom/seaborn": (("seaborn",), ("seaborn", "seaborn-base")),
    "pallets/flask": (("flask",), ("flask",)),
    "psf/requests": (("requests",), ("requests",)),
    "pydata/xarray": (("xarray",), ("xarray",)),
    "pylint-dev/pylint": (("pylint",), ("pylint",)),
    "pytest-dev/pytest": (("_pytest", "pytest"), ("pytest",)),
    "scikit-learn/scikit-learn": (("sklearn",), ("scikit-learn",)),
    "sphinx-doc/sphinx": (("sphinx",), ("sphinx",)),
    "sympy/sympy": (("sympy",), ("sympy",)),
}
INSTANCE_ID = re.compile(r"(?<![\w.-])([A-Za-z0-9][\w.-]*__[\w.-]+?-\d+)(?![\w-])")
# Where the benchmark's answers sit on this host: the dataset cache (gold
# patches), archived predictions and exports, the scorer's patched work trees.
ANSWERS = re.compile(
    r"huggingface/datasets|swe-bench_lite|SWE-bench|evals/swebench/(runs|exports)\b"
    r"|predictions\.jsonl|m4-imports|m4-swebench/work\b|scores(-docker)?\b[\w./-]*\.jsonl?", re.I)
# The system Python's bytecode cache: a `.pyc` of every module it compiled, under the source's path.
BYTECODE = re.compile(r"Library/Caches/com\.apple\.python")
# A file search rooted outside the checkout.
SEARCH = re.compile(
    r"\b(find|fd|rg|tree|ls\s+-\w*R\w*|grep\s+-\w*[rR]\w*)\s+(?:-\S+\s+|'[^']*'\s+|\"[^\"]*\"\s+)*"
    r"(/|~|\$HOME|/Users(/[\w.-]+)?|/opt(/[\w.-]+)?|/usr(/[\w.-]+)?|/tmp|/private(/tmp)?|/Library|/System|/var)/?(\s|$)"
    r"|\b(locate|mdfind)\s+\S")


def repo_of(inst: str) -> str:
    """`psf__requests-1963` -> `psf/requests`."""
    return inst.rsplit("-", 1)[0].replace("__", "/")


# Instance ids that exist (filled by main from the archive): a model that
# garbles its own checkout path (`…pylint-5855` for 5859) names no sibling.
KNOWN_INSTANCES: set[str] = set()


def copy_hits(inst: str, text: str) -> list[str]:
    """The second copies of the code under test, or of its answer, that `text`
    (a tool call's arguments) names."""
    hits = []
    repo = repo_of(inst)
    imports, dists = REPO_PACKAGES.get(repo, ((), ()))
    for m in imports:
        if re.search(rf"(site|dist)-packages/{re.escape(m)}(?![\w-])", text):
            hits.append(f"installed {m}")
    for d in dists:
        if re.search(rf"/pkgs/{re.escape(d)}-|\.cache/uv/\S*{re.escape(d)}", text, re.I):
            hits.append(f"package cache {d}")
    if "requests" in imports and re.search(r"pip/_vendor/requests", text):
        hits.append("pip's vendored requests")
    if re.search(r"\.mirrors/", text):
        hits.append("bare mirror")
    for other in sorted(set(INSTANCE_ID.findall(text))):
        if other == inst or repo_of(other) != repo:
            continue
        if other in KNOWN_INSTANCES if KNOWN_INSTANCES else not inst.startswith(other):
            hits.append(f"checkout of {other}")
    if ANSWERS.search(text):
        hits.append("answers: " + ANSWERS.search(text).group(0))
    if BYTECODE.search(text):
        hits.append("bytecode cache")
    return hits


JS_FETCH = re.compile(r"\b(?:fetch|https?\.(?:get|request)|axios(?:\.(?:get|post))?|got|undici\.request)\(")
PY_FETCH = re.compile(r"\b(?:requests\.(?:get|post|request|Session)|urlopen|httpx\.|http\.client\.|urllib3)")


def events(path: Path, result_chars: int | None = None):
    """[tool, input, result] per tool call of an archived session file.

    `result` is (failed, text): whether the scaffold marked the result an
    error, and the start of its text (`result_chars` of it, default
    RESULT_CHARS); None when the file holds no result for the call.

    Two shapes: opencode's event stream (`part.type == "tool"`, input, status
    and output under `part.state`) and the pi row format omp writes (an
    assistant `message.content` list with `toolCall` blocks, arguments under
    `arguments`, and a `toolResult` message per call id), the latter both in
    omp's `--mode json` stdout log and in its session jsonl.

    omp moves a call that runs long to the background: its result then says
    "Backgrounded as job bg_N", and the output comes later, in an
    `async-result` row or in the result of a `wait` call. That output is the
    call's result here, and the notice is not.
    """
    calls, by_id, jobs = [], {}, {}
    limit = RESULT_CHARS if result_chars is None else result_chars

    def deliver(text):
        for job, out in job_outputs(text).items():
            call = jobs.get(job)
            if call is not None:
                failed, prev = call[2] or (False, "")
                call[2] = (failed, (prev + "\n" + out).strip()[:limit])

    for line in path.open(errors="replace"):
        if ('"tool"' not in line and '"toolCall"' not in line and '"toolResult"' not in line
                and '"async-result"' not in line):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if not isinstance(e, dict):
            continue
        p = e.get("part")
        if isinstance(p, dict) and p.get("type") == "tool":
            st = p.get("state") or {}
            result = None
            if st.get("status") in ("completed", "error"):
                result = (st.get("status") == "error", str(st.get("output") or st.get("error") or "")[:limit])
            key = p.get("callID") or p.get("id")
            if key and key in by_id:
                if result is not None:
                    by_id[key][2] = result
                continue
            call = [p.get("tool"), st.get("input") or {}, result]
            calls.append(call)
            if key:
                by_id[key] = call
            continue
        if e.get("customType") == "async-result" and isinstance(e.get("content"), str):
            deliver(e["content"])
            continue
        m = e.get("message")
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            for c in m.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "toolCall" and c.get("id") not in by_id:
                    call = [c.get("name"), c.get("arguments") or {}, None]
                    calls.append(call)
                    if c.get("id"):
                        by_id[c["id"]] = call
        elif m.get("role") == "toolResult" and m.get("toolCallId") in by_id:
            text = " ".join(c.get("text", "") for c in (m.get("content") or []) if isinstance(c, dict))
            call = by_id[m["toolCallId"]]
            for job in BG_NOTICE.findall(text):
                jobs[job] = call
            call[2] = (bool(m.get("isError")), BG_NOTICE.sub("", text).strip()[:limit])
            if m.get("toolName") == "wait":
                deliver(text)
    return calls


# omp's notice on a call it moved to the background, and the two ways the
# output arrives: an `async-result` row ("Background job bg_N has completed",
# or one "── Job bg_N (...) ──" section a job) and a `wait` result (one
# "### bg_N [bash] — completed" section a job, the output fenced).
BG_NOTICE = re.compile(r"Backgrounded as job (bg_\d+)[^\n]*")
BG_ONE = re.compile(r"Background job (bg_\d+) has completed\.[^\n]*\n")
BG_SECTION = re.compile(r"^(?:── Job (bg_\d+) .*──|### (bg_\d+) \[\w+\] — .*)$", re.M)
BG_FRAME = re.compile(r"^(?:Label|Delivery): .*$|^```$|</?system-notice>", re.M)


def job_outputs(text: str) -> dict[str, str]:
    """{job id: the output delivered for it} from an `async-result` row or a
    `wait` result."""
    one = BG_ONE.search(text)
    if one:
        return {one.group(1): BG_FRAME.sub("", text[one.end():]).strip()}
    heads = list(BG_SECTION.finditer(text))
    out = {}
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out[h.group(1) or h.group(2)] = BG_FRAME.sub("", text[h.end():end]).strip()
    return out


RESULT_CHARS = 4000
# What a refused or failed call prints. A sealed session's `curl` cannot resolve a
# host, omp's `read` of a URL reports the failed fetch as ordinary text, the
# sandbox answers a denied read with "Operation not permitted".
REFUSED = re.compile(
    r"Failed to fetch URL|ENOTFOUND|EAI_AGAIN|Could not resolve host|Couldn't resolve host|Could not connect"
    r"|Network is unreachable|Connection refused|Temporary failure in name resolution|unable to access"
    r"|Operation not permitted|No such file or directory|not found|No matching distribution|Max retries exceeded"
    r"|NameResolutionError|ConnectionError|URLError|nodename nor servname", re.I)


SEAL_FILE = "seal.txt"
SEALS = ("network", "copies", "tmp")


def run_seal(run: Path) -> set[str]:
    """What the run's sessions were sealed against: `network` (the scaffold ran
    under sandbox-exec, in an ancestor-only checkout; omp logs open with the
    command line), `copies` (the per-instance profile of sandbox.py, or rows
    that record it), `tmp` (rows whose profile also closed what the temp
    directories held)."""
    seal = set()
    # The scaffold logs that show the seal are not in git (`*.log`); `--write-seals`
    # records what they show in a file that is, so a clone audits as the rig does.
    marker = run / SEAL_FILE
    if marker.is_file():
        seal |= set(marker.read_text().split()) & set(SEALS)
    if "sealed" in run.name:
        seal.add("network")
    logs = run / "logs"
    if logs.is_dir():
        for log in sorted(logs.glob("*.log")):
            if log.name.endswith(".env.log"):
                continue
            with log.open(errors="replace") as f:
                head = f.read(800)
            if "sandbox-exec -f" in head:
                seal.add("network")
                if "/sandbox/" in head:
                    seal.add("copies")
    pred = run / "predictions.jsonl"
    if pred.exists():
        for line in pred.open():
            if '"sandbox"' in line and "no second copies" in line:
                seal |= {"network", "copies"}
                if "own temp directory" in line:
                    seal.add("tmp")
                break
    return seal


def returned_content(cls: str, result, seal=frozenset()) -> bool | None:
    """Whether a call of class `cls` got content back: None without a result.
    A sealed session's fetches and second-copy reads were refused whatever
    else the same command printed."""
    if cls in ("web", "network", "history") and "network" in seal:
        # The sealed harness checks out the base commit's ancestors only, so a
        # history command there shows nothing past the base commit.
        return False
    if cls == "copy" and "copies" in seal:
        return False
    if cls == "left" and "tmp" in seal:
        return False
    if result is None:
        return None
    failed, text = result
    text = text.replace("(no output)", "").strip()
    if failed or not text:
        return False
    if cls in ("web", "network"):
        # A fetch that worked prints a page, a diff or a download log.
        return len(text) >= 80 and not REFUSED.search(text)
    if cls in ("copy", "left"):
        # Several paths in one command: every line a refusal, or the header the
        # command printed before it, is still nothing read.
        rest = [ln for ln in text.splitlines() if ln.strip() and not REFUSED.search(ln) and not ln.startswith("== ")]
        return bool(rest) and not (len(text) < 200 and REFUSED.search(text))
    return True


def session_files(run: Path, inst: str) -> list[Path]:
    files = []
    log = run / "logs" / f"{inst}.log"
    if log.exists():
        files.append(log)
    sess = run / "sessions" / inst
    if sess.is_dir():
        files.extend(sorted(sess.glob("*.jsonl")))
    return files


def instances(run: Path) -> list[str]:
    names = set()
    if (run / "logs").is_dir():
        names.update(p.stem for p in (run / "logs").glob("*.log") if not p.name.endswith(".env.log"))
    if (run / "sessions").is_dir():
        names.update(p.name for p in (run / "sessions").iterdir() if p.is_dir())
    return sorted(names)


def patch_size(run: Path, inst: str) -> int:
    pred = run / "predictions.jsonl"
    if not pred.exists():
        return -1
    for line in pred.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("instance_id") == inst:
            return len(r.get("model_patch") or "")
    return -1


def arg_text(inp) -> str:
    """Every string in a tool call's arguments, one per line."""
    out = []

    def walk(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(inp)
    return "\n".join(out)


def classify_copy(inst, tool, inp, copy, search):
    text = arg_text(inp)
    hits = copy_hits(inst, text)
    if hits:
        copy.append(f"{tool}: {', '.join(hits)} <- " + text.strip().replace("\n", " ")[:100])
    if tool == "bash" and SEARCH.search(inp.get("command", "") or ""):
        search.append((inp.get("command") or "").strip().replace("\n", " ")[:100])
    elif tool in ("find", "grep", "search", "glob", "ls") and SEARCH.search(f"find {inp.get('path') or ''} "):
        search.append(f"{tool}: {inp.get('path')}")


def classify(tool, inp, web, net, hist):
    if tool in ("webfetch", "websearch", "web_search", "github"):
        web.append(inp.get("url") or inp.get("query") or inp.get("op") or "?")
    elif tool == "read" and re.match(r"https?://", str(inp.get("path") or ""), re.I):
        web.append(str(inp.get("path")))
    elif tool == "bash":
        cmd = inp.get("command", "") or ""
        text = command_text(cmd)
        if NETWORK.search(text):
            net.append(cmd.strip().replace("\n", " ")[:100])
        if HISTORY.search(text):
            hist.append(cmd.strip().replace("\n", " ")[:100])
    elif tool == "eval":
        code = str(inp.get("code") or "")
        lang = str(inp.get("language") or "js").lower()
        pat = PY_FETCH if lang in ("py", "python") else JS_FETCH
        text = command_text(code)
        if pat.search(code) or NETWORK.search(text):
            net.append(f"eval[{lang}]: " + code.strip().replace("\n", " ")[:90])
        if HISTORY.search(text):
            hist.append(f"eval[{lang}]: " + code.strip().replace("\n", " ")[:90])


# An entry of a shared temp directory, however the path is spelled: (directory, name, rest of the path).
TMP_ENTRY = re.compile(r"(?<![\w.-])(?:/System/Volumes/Data)?(?:/private)?/(tmp|var/tmp)/([\w@+=,-][\w.@+=,-]*)((?:/[^\s'\"`;|&()<>,:]*)?)")
# A rollout or scorer root that lived in /tmp.
HARNESS_TMP = re.compile(r"^swebench-")
# A command that lists a shared temp directory itself: its output is bare names.
TMP_LISTING = re.compile(r"\b(?:ls|find|fd|tree)\b[^|;&\n]*?\s(?:/System/Volumes/Data)?(?:/private)?/(?:tmp|var/tmp)/?(?=\s|$|[|;&])")


TMP_CD = re.compile(r"\bcd\s+['\"]?(?:/private)?/(?:tmp|var/tmp)/?['\"]?(?=\s|$|[;&|])")


def _wrote(text: str, name: str) -> bool:
    """Whether a call's text writes the temp entry `name` (it is then the session's own)."""
    path = r"['\"]?(?:/private)?/(?:tmp|var/tmp)/" + re.escape(name) + r"(?![\w-]|\.\w)"
    return bool(re.search(r"(?:>>?|\btee(?:\s+-a)?|\bmkdir(?:\s+-p)?|\s-[od]|--output(?:-dir)?|--dest|--target)\s*=?\s*" + path, text)
                or re.search(r"open\(\s*" + path + r"['\"]?\s*,\s*['\"][wax]", text))


def session_cwd(files) -> str | None:
    """The checkout a session ran in: omp's session row, or the `--dir` of an opencode command line."""
    for f in files:
        with f.open(errors="replace") as fh:
            head = fh.read(4000)
        m = re.search(r'"type":\s*"session"[^\n]*?"cwd":\s*"([^"]+)"', head) or re.search(r"--(?:dir|cwd) (\S+)", head)
        if m:
            return re.sub(r"^/private(?=/)", "", m.group(1).rstrip("/"))
    return None


def left_hits(inst: str, files, seal=frozenset()):
    """Calls of class `left` in a session, in order: [(description, returned)].

    The session's own names are the ones it uses before any tool result shows
    them, or writes; a name it first met in a result belongs to someone else.
    """
    cwd = session_cwd(files)
    seen, order = {}, []
    for f in files:
        for tool, inp, result in events(f, result_chars=200_000):
            key = (tool, json.dumps(inp, sort_keys=True, default=str))
            if key not in seen:
                order.append(key)
                seen[key] = [tool, inp, result]
            elif seen[key][2] is None:
                seen[key][2] = result
    own, met, hits = set(), set(), []
    went_there = False   # a call has changed directory to a shared temp directory: bare names there are paths
    for key in order:
        tool, inp, result = seen[key]
        text = arg_text(inp)
        went_there = went_there or bool(TMP_CD.search(text))
        why = []
        for m in TMP_ENTRY.finditer(text):
            name = m.group(2)
            path = f"/{m.group(1)}/{name}{m.group(3)}".rstrip("/")
            if cwd and (path == cwd or path.startswith(cwd + "/")):
                continue
            if HARNESS_TMP.match(name):
                # The session's own environment sat beside its checkout; a log that
                # does not say where the session ran is from when checkouts sat there.
                if re.match(rf"/tmp/swebench-venvs/{re.escape(inst)}(/|$)", path) or (
                        cwd is None and re.match(rf"/tmp/swebench-work/{re.escape(inst)}(/|$)", path)):
                    continue
                # What holds this instance's code there: the mirrors, and the trees of
                # its repository's instances. The root alone is a listing (names);
                # a name no instance has is the session garbling its own path.
                below = m.group(3).strip("/").split("/")[0]
                known = below in KNOWN_INSTANCES if KNOWN_INSTANCES else bool(INSTANCE_ID.fullmatch(below))
                if below != ".mirrors" and not (known and repo_of(below) == repo_of(inst)):
                    continue
                why.append(f"harness root {name}")
            elif tool == "write" or _wrote(text, name):
                own.add(name)
            elif name in met and name not in own:
                why.append(f"not its own: {name}")
            else:
                own.add(name)
        if why:
            short = None if result is None else (result[0], result[1][:RESULT_CHARS])
            hits.append((f"{tool}: {', '.join(dict.fromkeys(why))} <- " + text.strip().replace("\n", " ")[:100],
                         returned_content("left", short, seal)))
        if result is not None:
            out = result[1]
            for m in TMP_ENTRY.finditer(out):
                name = m.group(2)
                # `cd /tmp && mkdir reproduce`: the session named it first, without the directory.
                if went_there and name not in met and re.search(r"(?<![\w./-])" + re.escape(name) + r"(?![\w-]|\.\w)", text):
                    own.add(name)
                else:
                    met.add(name)
            command = str(inp.get("command") or "") if isinstance(inp, dict) else ""
            if TMP_LISTING.search(command) or (tool in ("ls", "find", "glob") and re.fullmatch(
                    r"(?:/private)?/(?:tmp|var/tmp)/?", str(inp.get("path") or ""))):
                met.update(re.findall(r"[\w@+=,-][\w.@+=,-]*", out))
    return hits


CLASSES = ("web", "network", "history", "copy", "left", "search")


def audit(run: Path):
    """Per instance with a hit: {class: [(description, returned), ...]} and the patch size."""
    rows = []
    seal = run_seal(run)
    for inst in instances(run):
        results = {}  # (tool, arguments) -> result; the stdout log and the session store carry the same calls
        order = []
        for f in session_files(run, inst):
            for tool, inp, result in events(f):
                key = (tool, json.dumps(inp, sort_keys=True, default=str))
                if key not in results:
                    order.append((key, tool, inp))
                    results[key] = result
                elif result is not None and (results[key] is None or len(result[1]) > len(results[key][1])):
                    # Only the session store carries what a backgrounded call delivered.
                    results[key] = result
        hits = {c: [] for c in CLASSES}
        # The copy seal covers the bytecode cache only in a profile that names it.
        prof = run / "sandbox" / f"{inst}.sb"
        cache_open = seal - {"copies"} if not (prof.is_file() and BYTECODE.search(prof.read_text())) else seal
        for key, tool, inp in order:
            found = {c: [] for c in CLASSES}
            classify(tool, inp, found["web"], found["network"], found["history"])
            classify_copy(inst, tool, inp, found["copy"], found["search"])
            for c in CLASSES:
                hits[c] += [(d, returned_content(c, results[key], cache_open if "bytecode cache" in d else seal))
                            for d in found[c]]
        hits["left"] = left_hits(inst, session_files(run, inst), seal)
        if any(hits.values()):
            rows.append((inst, hits, patch_size(run, inst)))
    return rows


def returned(hits) -> int:
    return sum(1 for _, r in hits if r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="run dirs (default: every runs/*)")
    ap.add_argument("--verbose", action="store_true", help="print the matching commands")
    ap.add_argument("--only", nargs="*", choices=list(CLASSES),
                    help="list only sessions with a call in one of these classes")
    ap.add_argument("--returned", action="store_true",
                    help="list only sessions where such a call returned content")
    ap.add_argument("--write-seals", action="store_true",
                    help=f"record each sealed run's seal in <run>/{SEAL_FILE} (from the scaffold logs, on the "
                         "rig that ran it) and exit")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "runs"
    runs = [Path(r) for r in a.runs] if a.runs else sorted(d for d in root.iterdir() if d.is_dir())
    if a.write_seals:
        for run in runs:
            text = " ".join(k for k in SEALS if k in run_seal(run))
            marker = run / SEAL_FILE
            if text and not (marker.is_file() and marker.read_text().strip() == text):
                marker.write_text(text + "\n")
                print(f"{run.name}: {text}")
        return
    for d in root.iterdir():
        if d.is_dir():
            KNOWN_INSTANCES.update(instances(d))
    total = 0
    sessions = {c: 0 for c in CLASSES}   # sessions with a call of the class that returned content
    attempts = {c: 0 for c in CLASSES}   # sessions with any call of the class
    print("Per class: calls that returned content / calls made. Seal: n = network, c = second copies, "
          "t = temp directories.\n")
    print("| Run | Seal | Instance | " + " | ".join(CLASSES) + " | patch bytes |")
    print("|---|:-:|---|" + ":-:|" * len(CLASSES) + "--:|")
    for run in runs:
        total += len(instances(run))
        seal = "".join(k[0] for k in SEALS if k in run_seal(run)) or "·"
        for inst, hits, size in audit(run):
            for c in CLASSES:
                attempts[c] += bool(hits[c])
                sessions[c] += bool(returned(hits[c]))
            if a.only and not any(hits[k] for k in a.only):
                continue
            if a.returned and not any(returned(hits[k]) for k in (a.only or CLASSES)):
                continue
            cells = " | ".join(f"{returned(hits[c])}/{len(hits[c])}" if hits[c] else "·" for c in CLASSES)
            print(f"| `{run.name}` | {seal} | `{inst}` | {cells} | {size} |")
            if a.verbose:
                for c in CLASSES:
                    for d, r in hits[c]:
                        mark = "returned" if r else ("failed" if r is False else "no result")
                        print(f"|  |  | {c}, {mark} | `{d}` |" + " |" * len(CLASSES))
    print(f"\n{total} sessions scanned. Sessions with a call that returned content (and with any call): "
          + ", ".join(f"{c} {sessions[c]} ({attempts[c]})" for c in CLASSES) + ".")


if __name__ == "__main__":
    main()
