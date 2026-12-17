# -*- coding: utf-8 -*-
"""Gradio UI for anima_merger.py."""
import html as _html
import json
import os
import re
import subprocess
import sys
import threading
import time
from task_queue import TaskQueue
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# Local addresses must not go through a proxy/VPN (otherwise Gradio fails with 503)
for _k in ("NO_PROXY", "no_proxy"):
    _v = os.environ.get(_k, "")
    os.environ[_k] = ",".join(x for x in [_v, "localhost", "127.0.0.1", "0.0.0.0", "::1"] if x)

import gradio as gr

from amutil import scale_auto_m, t, LANG, discover, guess_base, file_kind, check_outputs

VERSION = "1.5"
LOGO = """<svg class="euler" viewBox="0 0 70 64" role="img" aria-label="A B C">
<g stroke="#111116" stroke-width="2.6">
<circle cx="35" cy="20" r="18" fill="#ffda46"/>
<circle cx="20" cy="44" r="18" fill="#bba3ff"/>
<circle cx="50" cy="44" r="18" fill="#85dfbb"/>
<circle cx="35" cy="20" r="18" fill="none"/>
<circle cx="20" cy="44" r="18" fill="none"/>
</g>
<g text-anchor="middle" fill="#111116" style="font:900 19px Arial,sans-serif;letter-spacing:0">
<text x="35" y="23">A</text><text x="16" y="52">B</text><text x="54" y="52">C</text>
</g></svg>"""
# Newer Gradio takes css/theme in launch() and warns when they are passed to Blocks(); older ones only accept Blocks().
import warnings
warnings.filterwarnings("ignore", message=r".*parameter in the Blocks constructor will be removed.*",
                        category=DeprecationWarning)
try:
    import inspect as _inspect
    STYLE_AT_LAUNCH = "css" in _inspect.signature(gr.Blocks.launch).parameters
except Exception:
    STYLE_AT_LAUNCH = False
ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "anima_merger.py"
MAP_DIR = ROOT / "maps"
MAP_DIR.mkdir(exist_ok=True)
SETTINGS_FILE = ROOT / "settings.json"

DEFAULTS = {"models_dir": str(ROOT / "models"), "lora_dir": str(ROOT / "loras"), "out_dir": str(ROOT / "output"),
            "lang": "en", "device": "auto"}


def load_settings():
    s = dict(DEFAULTS)
    try:
        s.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    except Exception:
        pass
    return s


SET = load_settings()
for _d in ("models_dir", "out_dir"):
    try:
        Path(SET[_d]).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def write_settings():
    try:
        SETTINGS_FILE.write_text(json.dumps(SET, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


def save_settings(models_dir, lora_dir, out_dir):
    SET.update(models_dir=models_dir.strip(), lora_dir=lora_dir.strip(), out_dir=out_dir.strip())
    write_settings()


_queue = None
_queue_lock = threading.Lock()
_closing = threading.Event()


# ------------------------------------------------------------- utilities ----

def scan_files(folder, kind=None, blocks=None):
    folder = Path(folder or "").expanduser()
    if not str(folder) or not folder.is_dir():
        return []
    files = sorted(folder.rglob("*.safetensors"), key=lambda p: str(p).lower())
    out = []
    for p in files:
        if kind or blocks:
            info = file_kind(str(p))
            if kind and info["kind"] != kind:
                continue
            if blocks and info["blocks"] != blocks:
                continue
        out.append((str(p.relative_to(folder)), str(p)))
    return out


def scan_maps():
    return [(p.name, str(p)) for p in sorted(MAP_DIR.glob("*.json"))]


def stem(path):
    return Path(path).stem if path else "model"


def out_dir():
    d = Path(SET.get("out_dir") or DEFAULTS["out_dir"]).expanduser()
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise gr.Error(t(f"Не могу создать папку вывода {d}: {e}", f"Can't create the output folder {d}: {e}"))
    return d


def out_path(name, default, folder=None, ext=".safetensors"):
    name = (name or "").strip() or default
    if not name.lower().endswith(ext):
        name += ext
    p = Path(name)
    return str((p if p.is_absolute() else (folder or out_dir()) / p).absolute())


def parse_ms(text):
    vals = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip().replace(" ", "")
        if part:
            vals.append(float(part))
    if not vals:
        raise gr.Error(t("Укажи M (например 0.5 или 0.3,0.5,0.7).", "Set M (e.g. 0.5 or 0.3,0.5,0.7)."))
    return vals


def fmt_m(m):
    return f"{m:g}".replace(".", "p").replace("-", "neg")


def need(*pairs):
    for value, label in pairs:
        if not value:
            raise gr.Error(t("Не выбрано: ", "Not selected: ") + label)


def strip_ext(base):
    return base[:-12] if base.lower().endswith(".safetensors") else base


def mult_args(m, m_adaln, m_nonblock, block_m, deep=""):
    a = ["--m", str(m)]
    if deep and deep.strip():
        a += ["--deep", " ".join(deep.replace("{M}", f"{m:g}").split())]
    if m_adaln is not None and str(m_adaln) != "":
        a += ["--m-adaln", str(m_adaln)]
    if m_nonblock is not None and str(m_nonblock) != "":
        a += ["--m-nonblock", str(m_nonblock)]
    if block_m and block_m.strip():
        a += ["--block-m", block_m.strip()]
    return a


def expert_args(out_pat, adaln_pat):
    a = []
    if out_pat and out_pat.strip():
        a += ["--out-patterns", *out_pat.split()]
    if adaln_pat and adaln_pat.strip():
        a += ["--adaln-patterns", *adaln_pat.split()]
    return a


def dtype_args(dtype):
    return [] if dtype in (None, "", "same") else ["--save-dtype", dtype]


# --------------------------------------------------------------- running ----

PROG_RE = re.compile(r"^@@PROGRESS ([\d.]+) ?(.*)$")
REP_RE = re.compile(r"^@@REPORT (.+)$")


def prog_html(frac=None, label="", state="run"):
    if frac is None:
        return ""
    pct = max(0.0, min(1.0, frac)) * 100
    col = {"run": "#2a78d6", "ok": "#0ca30c", "err": "#d03b3b"}[state]
    return (f'<div style="margin:4px 0 2px;font-size:13px;opacity:.85">{_html.escape(label)} — {pct:.0f}%</div>'
            f'<div style="height:10px;border-radius:6px;background:rgba(128,128,128,.22);overflow:hidden">'
            f'<div style="width:{pct:.1f}%;height:100%;background:{col};transition:width .3s"></div></div>')


def scheduler():
    global _queue
    with _queue_lock:
        if _queue is None:
            _queue = TaskQueue(ROOT / "task_queue.json", execute_ticket)
        return _queue


def check_plan(jobs):
    paths = [job[i + (2 if flag == "--grid" else 1)] for job in jobs
             for i, flag in enumerate(job) if flag in ("--out", "--save-map", "--grid")
             and i + (2 if flag == "--grid" else 1) < len(job)]
    check_outputs([p for p in paths if p != "-"])


def run_jobs(jobs, after=None):
    try:
        check_plan(jobs)
    except FileExistsError as exc:
        raise gr.Error(str(exc)) from exc
    queue = scheduler()
    with queue.cv:
        if _closing.is_set():
            raise gr.Error(t("Приложение завершает работу.", "Application is closing."))
        ticket = queue.submit(jobs, after)
    for state, latest in queue.follow(ticket):
        if state == "cancelled":
            yield (latest[0] if latest else "") + "\n" + t("Отменено", "Cancelled"), "", None
        elif latest is None:
            yield f"#{ticket.record['id']} · {state}", "", None
        else:
            yield latest


def execute_ticket(ticket, publish):
    jobs = ticket.record["jobs"]
    check_plan(jobs)
    stream = _run_jobs(jobs, ticket.after, ticket)
    while True:
        try:
            publish(next(stream))
        except StopIteration as end:
            return end.value


def _run_jobs(jobs, after, ticket):
    log = []
    ok = True
    report = None
    pg = ""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", ANIMA_PROGRESS="1",
               ANIMA_LANG=SET.get("lang", "en"))
    try:
        for n, args in enumerate(jobs, 1):
            if ticket.stop:
                ok = False
                break
            cmd = [sys.executable, "-u", str(SCRIPT), *args]
            head = f"=== [{n}/{len(jobs)}] " if len(jobs) > 1 else "=== "
            log.append(head + " ".join(f'"{c}"' if " " in c else c for c in cmd[2:]))
            yield "\n".join(log), pg, report
            if ticket.stop:
                ok = False
                break
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    cwd=str(ROOT), env=env, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1)
            ticket.proc = proc
            if ticket.stop:
                proc.kill()
            step_label = f"[{n}/{len(jobs)}] " if len(jobs) > 1 else ""
            for line in proc.stdout:
                line = line.rstrip("\n")
                m = PROG_RE.match(line)
                if m:
                    pg = prog_html(float(m.group(1)), step_label + m.group(2))
                    yield "\n".join(log), pg, report
                    continue
                m = REP_RE.match(line)
                if m:
                    report = m.group(1).strip()
                    continue
                log.append(line)
                if len(log) > 3000:
                    log = log[-3000:]
                yield "\n".join(log), pg, report
            proc.wait()
            proc.stdout.close()
            ticket.proc = None
            if ticket.stop:
                log.append("\n■ " + t("Остановлено пользователем.", "Stopped by the user."))
                pg = prog_html(0, t("Остановлено", "Stopped"), "err")
                ok = False
            elif proc.returncode != 0:
                log.append("\n✖ " + t(f"Ошибка (код {proc.returncode}).", f"Error (code {proc.returncode})."))
                pg = prog_html(1, t("Ошибка", "Error"), "err")
                ok = False
                yield "\n".join(log), pg, report
                break
            else:
                log.append("✔ " + t("Готово.", "Done.") + "\n")
                pg = prog_html(1, step_label + t("Готово", "Done"), "ok")
            yield "\n".join(log), pg, report
        if after:
            after(ok, log)
            yield "\n".join(log), pg, report
        return ok
    finally:
        p = ticket.proc
        if p is not None and p.poll() is None:
            p.kill()
            p.wait()
        if p is not None and p.stdout is not None:
            p.stdout.close()
        ticket.proc = None


def report_view(path):
    if not path or not Path(path).exists():
        return ""
    s = Path(path).read_text(encoding="utf-8")
    m = re.search(r"<body>(.*)</body>", s, re.S)
    return m.group(1) if m else s


def plain(jobs, after=None):
    for lg, pg, rep in run_jobs(jobs, after):
        yield lg, pg


def with_report(jobs):
    last = None
    for lg, pg, rep in run_jobs(jobs):
        if rep and rep != last:
            last = rep
            yield lg, pg, report_view(rep), rep
        else:
            yield lg, pg, gr.update(), gr.update()


def stop():
    queue = scheduler()
    with queue.cv:
        if queue.active:
            queue.change(queue.active.record["id"], "cancel")
    return gr.update()


def queue_rows():
    rows = []
    for r in scheduler().snapshot():
        jobs = r["jobs"]
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r.get("finished", r["created"])))
        rows.append([r["id"], r["state"], r["priority"], stamp,
                     " + ".join(job[0] for job in jobs), " ".join(jobs[0][1:])[:350],
                     r.get("error") or r.get("report", "")])
    return rows


def queue_change(key, action):
    try:
        scheduler().change(int(key), action)
    except (TypeError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    return queue_rows()


def preset_args(preset, inserted, what="spec"):
    if inserted.strip():
        return ["--inserted", inserted.strip()]
    if preset == "official":
        return ["--preset", "official"]
    if preset == "even":
        return ["--preset", "even"]
    raise gr.Error(t(f"Для {what} выбери пресет или впиши позиции вставки.",
                     f"For {what}, choose a preset or enter the inserted positions."))


# -------------------------------------------------------------- handlers -----

def do_info(model, out_pat, adaln_pat):
    need((model, t("модель", "model")))
    yield from plain([["info", "--model", model, *expert_args(out_pat, adaln_pat)]])


def analysis_signature(a, b, c, target):
    return [float(target)] + [[str(p), os.stat(p).st_size, os.stat(p).st_mtime_ns] for p in (a, b, c)]


def preview_m(a, b, c, target, mode='add', seed=0, rank=64, previous=None):
    need((a, "A"), (b, "B"), (c, "C"))
    signature = analysis_signature(a, b, c, target) + [mode, int(seed or 0), int(rank)]
    job = ["merge", "--a", a, "--b", b, "--c", c, "--recommend", str(target),
           "--mode", mode, "--seed", str(int(seed or 0)), "--svd-rank", str(int(rank))]
    result = {}

    def collect(ok, lines):
        if ok:
            for line in lines:
                if line.startswith("@@AUTO "):
                    result.update(json.loads(line[7:]))
                    result["signature"] = signature

    if previous and previous.get("measurements") and previous["signature"][1:] == signature[1:]:
        result = {**previous, **scale_auto_m(previous["measurements"], float(target)), "signature": signature}
        updates = [(t("Использован предыдущий анализ блоков.", "Reused previous block analysis."), "", None)]
    else:
        updates = run_jobs([job], collect)
    for output, progress, _ in updates:
        clean = "\n".join(line for line in output.splitlines() if not line.startswith("@@AUTO "))
        if not result:
            yield None, "", [], clean, progress
            continue
        summary = t("Совпало в блоках: {matched}. Нет пары: {missing}. Разные формы: {mismatched}.",
                    "Matched in blocks: {matched}. Missing: {missing}. Shape mismatch: {mismatched}.")
        params = [mode, f"M = {result['m']:.7g}"]
        params.extend(f"{k} = {result[k]}" for k in ("density", "svd_rank", "samples") if k in result)
        yield result, " · ".join(params + [summary.format(**result)]), result["rows"], clean, progress


def apply_recommendation(result, a, b, c, target, per_block, mode="add", seed=0, rank=64, density=.2):
    if not result or not all((a, b, c)) or (result["signature"] != analysis_signature(a, b, c, target)
            + [mode, int(seed or 0), int(rank)]):
        raise gr.Error(t("Сначала рассчитай M для текущих моделей и цели.",
                         "Calculate M for the current inputs and target first."))
    return (f"{result['m']:.10g}", result["block_m"] if per_block else "", mode, None, 0, "",
            result.get("density", density), result.get("svd_rank", rank))


def do_merge(a, b, c, ms, m_adaln, m_nonblock, block_m, name, dtype, dry, out_pat, adaln_pat, deep,
             mode, density, seed, svd_rank=64, preflight=False, estimate=False):
    need((a, "A"), (b, "B"), (c, "C"))
    mode = (mode or "add").split()[0]
    values = parse_ms(ms)
    args = ["merge", "--a", a, "--b", b, "--c", c,
            "--mode", mode, "--density", str(density), "--seed", str(int(seed or 0))]
    if mode == "svd_delta":
        args += ["--svd-rank", str(int(svd_rank))]
    if estimate:
        args.append("--estimate")
    elif preflight:
        args.append("--preflight")
    elif dry:
        args.append("--dry-run")
    base = strip_ext((name or "").strip() or f"{stem(b)}__on__{stem(a)}")
    suffix = f"_{mode}" if mode != "add" and not (name or "").strip() else ""
    common = mult_args(values[0], m_adaln, m_nonblock, block_m, "")
    if len(values) == 1:
        args += common
    else:
        args += common[2:]  # --grid supplies each M
    if deep and deep.strip():
        args += ["--deep", " ".join(deep.split())]
    for m in values:
        path = out_path(f"{base}{suffix}_M{fmt_m(m)}", "") if estimate or preflight or not dry else "-"
        if len(values) > 1:
            args += ["--grid", str(m), path]
        elif estimate or preflight or not dry:
            args += ["--out", path]
    yield from plain([args + dtype_args(dtype) + expert_args(out_pat, adaln_pat)])


def estimate_merge(*inputs):
    yield from do_merge(*inputs, estimate=True)


def preflight_merge(*inputs):
    yield from do_merge(*inputs, preflight=True)


def do_map(small, large, source, inserted, preset, keep, name, sample, out_pat, adaln_pat):
    need((small, t("база 2B", "2B base")), (large, t("база 2.9B", "2.9B base")))
    args = ["map", "--small", small, "--large", large, "--source", source, "--keep", keep,
            "--sample", str(int(sample))]
    if source in ("spec", "compare"):
        args += preset_args(preset, inserted, source)
    args += ["--out", out_path(name, "anima_map", MAP_DIR, ".json")]
    yield from plain([args + expert_args(out_pat, adaln_pat)])


def do_cross(target, ft, ft_base, map_source, ref_base, inserted, preset, copy_from, map_file,
             save_map, m_ins, ins_src, fold, ms, m_adaln, m_nonblock, block_m, name, dtype, dry,
             sample, out_pat, adaln_pat, deep=""):
    need((target, "target"), (ft, t("файнтюн", "fine-tune")), (ft_base, t("база файнтюна", "fine-tune base")))
    common = ["--target", target, "--ft", ft, "--ft-base", ft_base, "--map-source", map_source,
              "--m-inserted", str(m_ins), "--inserted-source", ins_src,
              "--fold-inserted", str(fold), "--sample", str(int(sample))]
    if map_source == "auto" and ref_base:
        common += ["--ref-base", ref_base]
    if map_source == "spec":
        common += preset_args(preset, inserted) + ["--copy-from", copy_from]
    if map_source == "file":
        need((map_file, t("файл карты", "map file")))
        common += ["--map-file", map_file]
    jobs = []
    for k, m in enumerate(parse_ms(ms)):
        args = ["cross", *common, *mult_args(m, m_adaln, m_nonblock, block_m, deep)]
        if save_map and k == 0 and map_source != "file":
            base_map = MAP_DIR / f"map_{stem(ft_base)}_{stem(target)}.json"
            candidate = base_map
            serial = 1
            while candidate.exists():
                serial += 1
                candidate = base_map.with_name(f"{base_map.stem}_{serial}.json")
            args += ["--save-map", str(candidate)]
        if dry:
            args.append("--dry-run")
        else:
            base = strip_ext((name or "").strip() or f"{stem(ft)}__ported__{stem(target)}")
            args += ["--out", out_path(f"{base}_M{fmt_m(m)}", "")]
        jobs.append(args + dtype_args(dtype) + expert_args(out_pat, adaln_pat))
    yield from plain(jobs)


def lora_specs(rows):
    """LoRA table rows -> ['path:strength', ...]"""
    specs = []
    data = rows.get("data", rows) if isinstance(rows, dict) else rows
    if hasattr(data, "values"):
        data = data.values.tolist()
    for r in data or []:
        if not r or not r[0] or not str(r[0]).strip():
            continue
        path = str(r[0]).strip()
        p = Path(path)
        if not p.is_absolute():
            cand = Path(SET.get("lora_dir", "")) / p
            path = str(cand) if cand.exists() else path
        try:
            s = float(r[1]) if len(r) > 1 and str(r[1]).strip() != "" else 1.0
        except ValueError:
            raise gr.Error(t(f"Сила LoRA должна быть числом: {r[1]}", f"LoRA strength must be a number: {r[1]}"))
        specs.append(f"{path}:{s}")
    return specs


def add_lora_row(rows, lora, strength):
    data = rows.get("data", rows) if isinstance(rows, dict) else rows
    if hasattr(data, "values"):
        data = data.values.tolist()
    data = [list(r) for r in (data or []) if r and str(r[0]).strip()]
    if lora:
        data.append([lora, float(strength)])
    return data or [["", 1.0]]


def bake_args(model, specs, source, deep, cap, m_ins):
    args = ["bake", "--model", model, "--source-blocks", source]
    for spec in specs:
        args += ["--lora", spec]
    if deep and deep.strip():
        args += ["--deep", " ".join(deep.split())]
    if cap:
        args += ["--cap", str(cap)]
    if m_ins:
        args += ["--m-inserted", str(m_ins)]
    return args


def balance_request(model, rows, deep, cap, m_ins, source, target, priorities):
    need((model, t("модель", "model")))
    specs = lora_specs(rows)
    if not specs:
        raise gr.Error(t("Добавь LoRA.", "Add an adapter."))
    args = bake_args(model, specs, source, deep, cap, m_ins) + ["--balance", str(target)]
    if priorities and priorities.strip():
        args += ["--priorities", priorities.strip()]
    paths = [model] + [s.rsplit(":", 1)[0] for s in specs]
    stamps = []
    for path in paths:
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        try:
            st = p.stat()
        except OSError as exc:
            raise gr.Error(str(exc)) from exc
        stamps.append([str(p), st.st_size, st.st_mtime_ns])
    return args, stamps


def preview_balance(*inputs):
    job, stamps = balance_request(*inputs)
    result = {}

    def collect(ok, lines):
        if ok:
            for line in lines:
                if line.startswith("@@BALANCE "):
                    result.update(json.loads(line.split(" ", 1)[1]))
                    result["signature"] = [job, stamps]

    for output, progress, _ in run_jobs([job], collect):
        clean = "\n".join(line for line in output.splitlines() if not line.startswith("@@BALANCE "))
        if not result:
            yield None, "", [], [], clean, progress
            continue
        summary = t("Изменение весов: {before_pct:.3f}% → {after_pct:.3f}%. Ограничено тензоров: {clipped_before} → {clipped_after}.",
                    "Weight change: {before_pct:.3f}% → {after_pct:.3f}%. Clipped tensors: {clipped_before} → {clipped_after}.")
        pairs = [[*row[:4], "—" if row[4] is None else str(row[4]), row[5]] for row in result["pairs"]]
        if any(row[2] == 0 for row in result["rows"]):
            summary += t(" Есть LoRA без активных тензоров. Проверь лог.", " Some adapters have no active tensors. Check the log.")
        if result["after_pct"] > result["before_pct"] + 1e-6:
            summary += t(" Внимание: взаимная компенсация уменьшилась, итоговая дельта выросла.",
                         " Warning: weaker cancellation increased the combined change.")
        yield result, summary.format(**result), result["rows"], pairs, clean, progress


def apply_balance(result, *inputs):
    if not result or result["signature"] != list(balance_request(*inputs)):
        raise gr.Error(t("Повтори анализ для текущих настроек.", "Analyze the current inputs first."))
    specs = lora_specs(inputs[1])
    return [[spec.rsplit(":", 1)[0], strength] for spec, strength in zip(specs, result["strengths"])]


def do_bake(model, rows, deep, cap, m_ins, name, dtype, dry, grid, source="auto"):
    need((model, t("модель", "model")))
    specs = lora_specs(rows)
    if not specs:
        raise gr.Error(t("Добавь хотя бы одну LoRA.", "Add at least one LoRA."))
    mults = parse_ms(grid) if grid and grid.strip() else [None]
    jobs = []
    for g in mults:
        sp = specs if g is None else [f"{s.rsplit(':', 1)[0]}:{float(s.rsplit(':', 1)[1]) * g:g}" for s in specs]
        args = bake_args(model, sp, source, deep, cap, m_ins)
        if dry:
            args.append("--dry-run")
        else:
            base = strip_ext((name or "").strip() or
                             f"{stem(model)}+{'+'.join(stem(s.rsplit(':', 1)[0]) for s in specs)}")
            suffix = f"_x{fmt_m(g)}" if g is not None else ""
            args += ["--out", out_path(base[:180 - len(suffix)] + suffix, "")]
        jobs.append(args + dtype_args(dtype))
    yield from plain(jobs)


def do_extract(tuned, base, rank, rank_adaln, deep, nonblock, clamp, device, name, dtype, dry, energy=0):
    need((tuned, t("модель со стилем", "model with the style")), (base, t("база", "base")))
    args = ["extract", "--tuned", tuned, "--base", base, "--rank", str(int(rank)), "--device", device,
            "--save-dtype", dtype if dtype in ("bf16", "fp16", "fp32") else "bf16"]
    if energy:
        args += ["--energy", str(float(energy) / 100)]
    if rank_adaln:
        args += ["--rank-adaln", str(int(rank_adaln))]
    if deep and deep.strip():
        args += ["--deep", " ".join(deep.split())]
    if nonblock:
        args.append("--include-nonblock")
    if clamp:
        args += ["--clamp", str(clamp)]
    if dry:
        args.append("--dry-run")
    else:
        folder = Path(SET.get("lora_dir") or "") if SET.get("lora_dir") else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        args += ["--out", out_path((name or "").strip() or (f"{stem(tuned)}-minus-{stem(base)}_r{int(rank)}" + (f"_e{energy:g}" if energy else "")),
                                   "", folder)]
    yield from plain([args])


def do_lora_merge(rows, deep, mode, rank, device, name, dtype, dry, source="auto"):
    specs = lora_specs(rows)
    if len(specs) < 2:
        raise gr.Error(t("Добавь хотя бы две LoRA.", "Add at least two LoRAs."))
    args = ["lora-merge"]
    args += ["--source-blocks", source]
    for s in specs:
        args += ["--lora", s]
    args += ["--mode", mode, "--rank", str(int(rank)), "--device", device, "--save-dtype", dtype]
    if deep and deep.strip():
        args += ["--deep", " ".join(deep.split())]
    if dry:
        args.append("--dry-run")
    else:
        folder = Path(SET.get("lora_dir") or "") if SET.get("lora_dir") else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        base = strip_ext((name or "").strip() or "+".join(stem(s.rsplit(":", 1)[0]) for s in specs))
        args += ["--out", out_path(base[:180], "", folder)]
    yield from plain([args])


def do_convert(files, folder, to, m_ins, out_folder, source="auto"):
    items = list(files or [])
    if folder and folder.strip():
        items.append(folder.strip().strip('"'))
    if not items:
        raise gr.Error(t("Выбери LoRA или укажи папку.", "Pick LoRA files or a folder."))
    args = ["lora-convert", "--lora", *items, "--to", to, "--m-inserted", str(m_ins)]
    args += ["--source-blocks", source]
    if out_folder and out_folder.strip():
        args += ["--out-dir", out_folder.strip().strip('"')]
    yield from plain([args])


# --- analyzers

def models_list(sel):
    return [x for x in (sel or []) if x]


def parent_request(target, selected, folder, exact):
    need((target, "B"))
    pool = models_list(selected) or [folder]
    if not pool[0]:
        raise gr.Error(t("Выбери папку или кандидатов.", "Select a folder or candidates."))

    def resolve(path):
        path = Path(path).expanduser()
        return (ROOT / path).resolve()

    target = resolve(target)
    pool = [resolve(p) for p in pool]
    files = {target}
    for path in pool:
        if path.is_dir():
            files.update(path.rglob("*.safetensors"))
        else:
            files.add(path)
    stamps = []
    for path in sorted(files, key=str):
        try:
            st = path.stat()
        except OSError as exc:
            raise gr.Error(str(exc)) from exc
        stamps.append([str(path), st.st_size, st.st_mtime_ns])
    args = ["parent", "--suggest", "--target", str(target), "--cands", *map(str, pool)]
    if exact:
        args.append("--exact")
    return [args, stamps]


def preview_parent(target, selected, folder, exact):
    request = parent_request(target, selected, folder, exact)
    result = {}

    def collect(ok, lines):
        if ok:
            for line in lines:
                if line.startswith("@@PARENT "):
                    result.update(json.loads(line.split(" ", 1)[1]))
                    result["request"] = request

    for output, progress, _ in run_jobs([request[0]], collect):
        clean = "\n".join(line for line in output.splitlines() if not line.startswith("@@PARENT "))
        if not result:
            yield None, "", [], gr.update(choices=[], value=None), clean, progress
            continue
        reasons = {
            "single": t("Один кандидат. Сравнить отрыв нельзя.", "Only one candidate. No runner-up."),
            "distant": t("Ближайшая модель отстоит более чем на 20%. Проверь список.",
                         "Nearest model is over 20% away. Check the candidate list."),
            "tie": t("Кандидаты почти равны.", "Near tie."),
            "close": t("Небольшой отрыв.", "Small lead."),
            "clear": t("Явный лидер по расстоянию.", "Clear distance lead."),
        }
        summary = reasons[result["reason"]]
        if result["gap"] is not None:
            summary += t(" Отрыв: ", " Gap: ") + f"{result['gap']:.3f}×."
        if not result["suggested"]:
            summary += t(" Выбери C вручную.", " Select C manually.")
        rows = [[i, r["path"], f"{r['distance_pct']:.6g}", f"{r['unchanged']}/{r['tensors']}"]
                for i, r in enumerate(result["ranking"], 1)]
        choices = [(f"{i}. {path}", path) for i, path, _, _ in rows]
        yield result, summary, rows, gr.update(choices=choices, value=result["suggested"]), clean, progress


def apply_parent(result, choice, target, selected, folder, exact):
    if not result or result["request"] != parent_request(target, selected, folder, exact):
        raise gr.Error(t("Обнови поиск для текущих файлов.", "Repeat the search for the current files."))
    if not any(row["path"] == choice for row in result["ranking"]):
        raise gr.Error(t("Сначала выбери кандидата.", "Select a candidate first."))
    return choice


def do_parent(target, cands, base, device, exact=False):
    need((target, t("цель", "target")))
    cands = models_list(cands)
    if not cands:
        cands = [p for p in discover([SET["models_dir"]], "model", file_kind(target)["blocks"])]
    args = ["parent", "--target", target, "--cands", *cands, "--device", device] + (["--exact"] if exact else [])
    if base:
        args += ["--base", base]
    yield from with_report([args])


def do_family(models, ref, device, exact=False):
    need((ref, t("эталон", "reference")))
    ms = models_list(models)
    if len(ms) < 2:
        raise gr.Error(t("Выбери хотя бы 2 модели.", "Pick at least 2 models."))
    yield from with_report([["family", "--models", *ms, "--ref", ref, "--device", device] + (["--exact"] if exact else [])])


def do_genome(models, base, device, exact=False):
    need((base, t("база", "base")))
    ms = models_list(models)
    if len(ms) < 2:
        raise gr.Error(t("Выбери хотя бы 2 модели.", "Pick at least 2 models."))
    yield from with_report([["genome", "--models", *ms, "--base", base, "--device", device] + (["--exact"] if exact else [])])


def do_blocks(models, ref, base2b, device, exact=False):
    need((ref, t("эталон", "reference")))
    ms = models_list(models)
    if not ms:
        raise gr.Error(t("Выбери модели.", "Pick models."))
    args = ["blocks", "--models", *ms, "--ref", ref, "--device", device] + (["--exact"] if exact else [])
    if base2b:
        args += ["--base2b", base2b]
    yield from with_report([args])


PROFILES_DIR = ROOT / "profiles"


def profiles_summary():
    files = list(PROFILES_DIR.glob("*.json")) if PROFILES_DIR.exists() else []
    size = sum(f.stat().st_size for f in PROFILES_DIR.glob("*") if f.is_file()) if PROFILES_DIR.exists() else 0
    mb = size / 1024 / 1024
    return t(f"Профилей: **{len(files)}**, занято **{mb:.1f} МБ**. Папка: `{PROFILES_DIR}`",
             f"Profiles: **{len(files)}**, using **{mb:.1f} MB**. Folder: `{PROFILES_DIR}`")


def do_profiles_build(folder, rebuild):
    folder = (folder or "").strip() or SET["models_dir"]
    if not os.path.isdir(folder):
        raise gr.Error(t(f"Нет такой папки: {folder}", f"No such folder: {folder}"))
    yield from plain([["profile", "--models", folder] + (["--rebuild"] if rebuild else [])])


def do_profiles_clear(ok):
    if not ok:
        raise gr.Error(t("Поставь галочку «Да, удалить все профили».", "Tick 'Yes, delete all profiles' first."))
    n = 0
    if PROFILES_DIR.exists():
        for f in PROFILES_DIR.iterdir():
            if f.is_file() and f.suffix in (".json", ".npz", ".part"):
                f.unlink()
                n += 1
    gr.Info(t(f"Удалено файлов: {n}. Профили построятся заново при следующем анализе.",
              f"Files deleted: {n}. Profiles will be rebuilt on the next analysis."))
    return profiles_summary(), False


def do_meta(files, sha):
    fs = models_list(files)
    if not fs:
        raise gr.Error(t("Выбери файлы.", "Pick files."))
    yield from with_report([["meta", "--files", *fs] + (["--sha256"] if sha else [])])


def do_lora_info(files, folder, steps, model, device):
    items = models_list(files)
    if folder and folder.strip():
        items.append(folder.strip().strip('"'))
    if not items:
        raise gr.Error(t("Выбери LoRA или укажи папку с чекпоинтами.", "Pick LoRA files or a folder with checkpoints."))
    args = ["lora-info", "--loras", *items, "--device", device]
    if steps and steps.strip():
        args += ["--steps", steps.strip()]
    if model:
        args += ["--model", model]
    yield from with_report([args])


# ---------------------------------------------------------------- recipe --

RECIPE_HELP = t("""**Рецепт** — цепочка шагов, каждый в своей строке. `Имя = команда ключ=значение ...`
Результат шага сохраняется как `Имя.safetensors` в папку вывода, на него можно сослаться дальше через `$Имя`.
Имена моделей без пути ищутся в папке моделей, LoRA — в папке LoRA. Значения с пробелами — в кавычках. `#` — комментарий.

```
# 1. Flat: в слоях 16-27 MLP вернуть модель к базе на 50%
Flat = merge a=MyMerge.safetensors b=anima_base.safetensors c=MyMerge.safetensors m=0.5 deep="0, L16-L27:mlp.layer1 mlp.layer2:0.5" adaln=0 nonblock=0
# 2. Только самые сильные 20% дельты другого файнтюна
FlatPlus = merge a=$Flat b=other_finetune.safetensors c=anima_base.safetensors m=0.3 mode=topk density=0.2
# 3. Вшить LoRA стиля
Final = bake model=$FlatPlus lora=my_style.safetensors:0.6 lora=my_char.safetensors:0.8 cap=0.06
```
Команды: `merge` (a b c m mode density seed deep adaln nonblock block_m dtype), `bake` (model lora… deep cap m_inserted dtype),
`extract` (tuned base rank rank_adaln deep dtype), `cross` (target ft ft_base m preset m_inserted deep dtype).""",
"""**Recipe** — a chain of steps, one per line: `Name = command key=value ...`
Each step is saved as `Name.safetensors` in the output folder and can be referenced later as `$Name`.
Model names without a path are looked up in the models folder, LoRAs in the LoRA folder. Quote values with spaces. `#` starts a comment.

```
# 1. Flat: pull MLP layers 16-27 halfway back to the base
Flat = merge a=MyMerge.safetensors b=anima_base.safetensors c=MyMerge.safetensors m=0.5 deep="0, L16-L27:mlp.layer1 mlp.layer2:0.5" adaln=0 nonblock=0
# 2. Only the strongest 20% of another fine-tune's delta
FlatPlus = merge a=$Flat b=other_finetune.safetensors c=anima_base.safetensors m=0.3 mode=topk density=0.2
# 3. Bake a style LoRA
Final = bake model=$FlatPlus lora=my_style.safetensors:0.6 lora=my_char.safetensors:0.8 cap=0.06
```
Commands: `merge` (a b c m mode density seed deep adaln nonblock block_m dtype), `bake` (model lora… deep cap m_inserted dtype),
`extract` (tuned base rank rank_adaln deep dtype), `cross` (target ft ft_base m preset m_inserted deep dtype).""")

KEY_MAP = {"adaln": "--m-adaln", "nonblock": "--m-nonblock", "block_m": "--block-m", "dtype": "--save-dtype",
           "ft_base": "--ft-base", "m_inserted": "--m-inserted", "rank_adaln": "--rank-adaln",
           "map_source": "--map-source", "map_file": "--map-file", "ref_base": "--ref-base",
           "inserted_source": "--inserted-source", "fold_inserted": "--fold-inserted"}
MODEL_KEYS = {"a", "b", "c", "model", "tuned", "base", "target", "ft", "ft_base", "ref_base"}
TOKEN_RE = re.compile(r'([A-Za-z_][\w-]*)=("([^"]*)"|\S+)')


def find_in_dirs(val, dirs, ln, what):
    """Model/LoRA from a recipe: path relative to a folder, otherwise found by file name in its subfolders."""
    names = [val] if val.lower().endswith(".safetensors") else [val, val + ".safetensors"]
    dirs = [Path(d).expanduser() for d in dirs if d and Path(d).expanduser().is_dir()]
    for d in dirs:
        for n in names:
            if (d / n).is_file():
                return str(d / n)
    want = {Path(n).name.lower() for n in names}
    sub = {Path(n).parent.as_posix().lower() for n in names}
    for d in dirs:
        hits = [p for p in d.rglob("*.safetensors") if p.name.lower() in want
                and (sub == {"."} or any(("/" + p.relative_to(d).parent.as_posix().lower()).endswith("/" + x) for x in sub))]
        if len(hits) == 1:
            return str(hits[0])
        if len(hits) > 1:
            lst = "\n".join("  " + str(p.relative_to(d)) for p in sorted(hits, key=lambda p: str(p).lower()))
            raise gr.Error(t(f"Строка {ln}: {what} {val} есть в нескольких подпапках {d}, укажи путь:\n{lst}",
                             f"Line {ln}: {what} {val} is in several subfolders of {d}, give the path:\n{lst}"))
    where = ", ".join(str(d) for d in dirs) or "—"
    import difflib
    allp = {}
    for d in dirs:
        for p in d.rglob("*.safetensors"):
            allp.setdefault(p.stem.lower(), str(p.relative_to(d)))
    key = Path(names[0]).stem.lower()
    near = difflib.get_close_matches(key, list(allp), n=5, cutoff=0.4)
    words = [w for w in re.split(r"[^a-z0-9]+", key) if len(w) > 2]
    near += [k for k in sorted(allp) if k not in near and words and sum(w in k for w in words) >= max(1, len(words) - 1)][:8 - len(near)]
    hint = ("\n" + t("Похожие:", "Similar:") + "\n" + "\n".join("  " + allp[k] for k in near)) if near else ""
    raise gr.Error(t(f"Строка {ln}: не найдено: {what} {val} в {where} (и подпапках){hint}",
                     f"Line {ln}: {what} {val} not found in {where} (and subfolders){hint}"))


def parse_recipe(text, used=None):
    steps, outputs = [], {}
    used = used if used is not None else set()
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip() if not raw.strip().startswith("#") else ""
        if not line:
            continue
        m = re.match(r"^([A-Za-z_][\w-]*)\s*=\s*(merge|bake|extract|cross)\b(.*)$", line)
        if not m:
            raise gr.Error(t(f"Строка {ln}: нужно «Имя = команда ключ=значение ...»",
                             f"Line {ln}: expected 'Name = command key=value ...'"))
        name, cmd, rest = m.group(1), m.group(2), m.group(3)
        if name in outputs:
            raise gr.Error(t(f"Строка {ln}: повтор имени {name}", f"Line {ln}: duplicate step {name}"))
        args = [cmd]
        has_preset = False
        for tm in TOKEN_RE.finditer(rest):
            key, val = tm.group(1).lower(), tm.group(3) if tm.group(3) is not None else tm.group(2)
            if key in ("out", "name"):
                continue
            if key != "lora" and val.startswith("$"):
                ref = val[1:]
                if ref not in outputs:
                    raise gr.Error(t(f"Строка {ln}: шаг ${ref} ещё не определён выше.",
                                     f"Line {ln}: step ${ref} is not defined above."))
                used.add(ref)
                val = outputs[ref]
            elif key in MODEL_KEYS and not Path(val).is_absolute():
                val = find_in_dirs(val, [SET["models_dir"], out_dir()], ln, t("модель", "model"))
            elif key == "lora":
                p, _, s = val.rpartition(":")
                try:
                    float(s)
                except ValueError:
                    p, s = val, "1"
                if p.startswith("$"):
                    ref = p[1:]
                    if ref not in outputs:
                        raise gr.Error(t(f"Строка {ln}: неизвестный шаг {p}", f"Line {ln}: unknown step {p}"))
                    used.add(ref)
                    p = outputs[ref]
                elif not Path(p).is_absolute():
                    p = find_in_dirs(p, [SET["lora_dir"]], ln, "LoRA")
                val = f"{p}:{s}"
            if key == "preset":
                has_preset = True
                val = "official" if val.startswith("off") else val
            args += [KEY_MAP.get(key, "--" + key.replace("_", "-")), val]
        if cmd == "cross" and has_preset and "--map-source" not in args:
            args += ["--map-source", "spec"]
        out = out_path(name, "", folder=(Path(SET["lora_dir"]) if cmd == "extract" else None))
        if any(os.path.normcase(os.path.realpath(out)) == os.path.normcase(os.path.realpath(old))
               for old in outputs.values()):
            raise gr.Error(t(f"Повтор выходного пути: {out}", f"Duplicate output: {out}"))
        outputs[name] = out
        steps.append((name, args + ["--out", out], out))
    if not steps:
        raise gr.Error(t("Рецепт пустой.", "The recipe is empty."))
    return steps


def do_recipe(text, cleanup):
    used = set()
    steps = parse_recipe(text, used)

    def after(ok, log):
        if not ok:
            log.append(t("Рецепт остановлен; промежуточные файлы оставлены.",
                         "The recipe stopped; intermediate files were kept."))
            return
        if cleanup:
            for name, _, out in steps:
                if name not in used:
                    continue  # final results (not referenced by anyone) are kept
                try:
                    Path(out).unlink()
                    log.append(t("Удалён промежуточный файл: ", "Removed intermediate file: ") + out)
                except Exception as e:
                    log.append(t(f"Не удалось удалить {out}: {e}", f"Could not remove {out}: {e}"))
        finals = [out for name, _, out in steps if name not in used]
        log.append("\n" + t("Итог: ", "Result: ") + "\n      ".join(finals))

    yield from plain([a for _, a, _ in steps], after)


def check_recipe(text):
    steps = parse_recipe(text)
    return "\n".join(f"{n}. {name}: " + " ".join(f'"{x}"' if " " in x else x for x in args)
                     for n, (name, args, _) in enumerate(steps, 1))


# ----------------------------------------------------------------- UI -----

THEME_JS = """(toggle) => {
    const power = document.getElementById("power-btn");
    if (power) power.title = power.innerText;
    const button = document.getElementById("theme-toggle");
    if (button) button.title = button.innerText;
    const key = "anima-merger-theme";
    const url = new URL(location.href);
    let theme = url.searchParams.get("__theme");
    if (!theme) {
        try { theme = localStorage.getItem(key); } catch {}
    }
    const dark = document.body.classList.contains("dark");
    if (toggle) {
        theme = dark ? "light" : "dark";
        try { localStorage.setItem(key, theme); } catch {}
        if (url.searchParams.has("__theme")) {
            url.searchParams.set("__theme", theme);
            history.replaceState(history.state, "", url);
        }
    }
    if (theme === "light" || theme === "dark") {
        document.body.classList.toggle("dark", theme === "dark");
    }
}"""


CSS = """body,body.dark,.gradio-container,.dark .gradio-container{
 --paper:#f5f2e9;--card:#fffef9;--ink:#191a1c;--soft:#52545b;--field:#fff;
 --line:#191a1c;--accent:#ffda46;--pop:#bba3ff;--lift:#17181b;
 --font:'Segoe UI',Arial,sans-serif;--body-text-size:16px;--text-md:16px;
 --text-sm:15px;--text-xs:14px;--block-label-text-size:15px;--block-info-text-size:14px;
 --radius-lg:5px;--radius-md:4px;--radius-sm:3px;--layout-gap:14px;
 --body-background-fill:var(--paper);--background-fill-primary:var(--card);
 --background-fill-secondary:var(--paper);--block-background-fill:var(--card);
 --input-background-fill:var(--field);--block-label-background-fill:transparent;
 --block-label-text-color:var(--ink);--block-title-text-color:var(--ink);
 --body-text-color:var(--ink);--body-text-color-subdued:var(--soft);--input-text-color:var(--ink);
 --block-info-text-color:var(--soft);--color-accent:var(--pop);--color-accent-soft:var(--paper);
 --button-secondary-background-fill:var(--card);--button-secondary-text-color:var(--ink);
 --input-border-color:var(--line);--input-border-width:1.5px;--input-shadow:none;
 --block-border-width:0px;--border-color-primary:var(--line);--block-padding:12px;
 background:var(--paper)!important;color:var(--ink)!important;font-family:var(--font)!important}
body.dark,.dark .gradio-container,.gradio-container.dark{
 --paper:#18191c;--card:#26272d;--field:#1b1c21;--ink:#faf8ef;--soft:#c7c7cf;--line:#bcbcc2;--lift:#070708}
.gradio-container{max-width:1280px!important;margin:auto!important;padding:22px 28px 50px!important}
#mast{align-items:center;gap:14px;padding-bottom:4px}
.brand{font-size:clamp(25px,3vw,36px);font-weight:900;letter-spacing:-1.6px;display:flex;align-items:center;gap:12px}
.brand small{font:700 13px Consolas,monospace;letter-spacing:0;border:1.5px solid var(--line);padding:3px 6px;transform:rotate(-4deg)}
.brand .euler{display:block;width:66px;height:60px;flex:none;filter:drop-shadow(1px 2px 0 #111)}
@media(max-width:700px){#mast .brand{gap:7px;font-size:23px}#mast .euler{width:50px;height:46px}}
.gradio-container button:is(.primary,.secondary,.stop),#mast button,#runmerge{
 font-size:15px!important;font-weight:750!important;min-height:40px;border:2px solid var(--line)!important;
 border-radius:5px!important;box-shadow:3px 3px 0 var(--lift)!important;transition:transform .1s}
.gradio-container button:is(.primary,.secondary,.stop):hover{transform:translate(-1px,-1px)}
.gradio-container button:is(.primary,.secondary,.stop):active{transform:translate(2px,2px);box-shadow:none!important}
.gradio-container button.primary,#runmerge{background:var(--accent)!important;color:#121212!important;border-color:#111!important}
.gradio-container button.stop{background:#ff9486!important;color:#19191b!important;border-color:#111!important}
.gradio-container .tabitem{border:0!important;padding:6px 0!important}
.gradio-container .sheet{background:var(--card);border:2px solid var(--line);padding:18px 20px!important;
 border-radius:6px;box-shadow:4px 4px var(--lift);gap:12px!important;justify-content:flex-start}
.gradio-container .form{border:0!important;box-shadow:none!important;background:transparent!important;gap:10px!important}
.gradio-container .sheet .form>.block{padding:3px 0!important}
.section{display:flex;align-items:center;gap:12px;font-size:20px;font-weight:800;letter-spacing:-.4px}
.section b{font:900 16px Consolas,monospace;background:var(--pop);border:2px solid #181818;color:#151518;padding:4px 7px;border-radius:3px}
#mergeform .section b{background:var(--accent)}
#pair>.sheet:last-child .section b{background:#85dfbb}
#equation{flex:0 0 auto!important;min-width:0!important}
.formula{font:700 16px/30px Consolas,monospace;color:var(--soft)}
.gradio-container .block label>span,.gradio-container .label-wrap>span{font-size:15px!important;font-weight:650!important}
.gradio-container textarea,.gradio-container input{font-size:16px!important}
.gradio-container .small-note p{font-size:14px!important;color:var(--soft)!important;line-height:1.5}
.gradio-container .accordion{border:1.5px solid var(--line)!important;border-radius:5px!important}
.gradio-container .label-wrap{padding:12px 14px!important}
#actions{margin:4px 0;gap:14px}
#actions button{min-height:48px}
#log textarea,#recipe textarea{font:14px/1.5 Consolas,monospace!important}
footer{display:none!important}
@media(max-width:700px){.gradio-container{padding:14px 12px 35px!important}
.gradio-container .sheet{padding:13px!important;min-width:0!important;flex-basis:100%!important}
#mast>.block:first-child{min-width:100%!important}#equation{display:none!important}
#actions button{min-width:100%!important}}

html:has(body.dark),body.dark gradio-app,gradio-app:has(.dark){background:#18191c!important}
.gradio-container [data-testid=block-info]{background:none!important;color:var(--ink)!important;font-size:15px!important;font-weight:650!important;padding:0!important}
.gradio-container .html-container.padding{padding:0!important}
#mast>.block:first-child,#mergeform .row:has(#equation)>.block:first-child{flex:1 1 200px!important;width:auto!important}
#mast #refresh-files{white-space:nowrap;min-width:205px!important}
#workspace [role=tab]{color:var(--ink)!important;padding:9px 13px!important;font-weight:700!important;font-size:15px}
#workspace [role=tab][aria-selected=true]{background:var(--accent)!important;color:#161519!important;border:2px solid #111!important;border-radius:4px;box-shadow:2px 2px var(--lift)}
.gradio-container .label-wrap{padding:6px 10px!important}
.gradio-container .block:has(> .label-wrap){border:1.5px solid var(--line)!important;padding:6px!important}
#mergeform .block:has(> .label-wrap){border:0!important;padding:0!important}
.gradio-container .sheet{padding:15px 18px!important;gap:7px!important}
.gradio-container:has(#workspace){width:100%!important;max-width:1280px!important}

#mergeform .row:has(#equation),#loghead{flex-wrap:nowrap!important;align-items:center}
#equation{width:auto!important;flex:0 0 170px!important;text-align:right}
#console{border:2px solid var(--line);border-radius:5px;background:var(--card);gap:0!important;padding:12px 16px}
#loghead>.block{flex:1 1 0!important;min-width:0!important}
#loghead .logtitle{font-size:17px;font-weight:750}
#loghead button{font-size:14px!important;min-height:34px!important;flex:0 0 100px!important}
#log,#log .block{padding:0!important}
#log textarea{background:var(--field)!important;color:var(--ink)!important}
.gradio-container input::placeholder,.gradio-container textarea::placeholder{color:var(--soft)!important;opacity:.85}
.gradio-container input[type=checkbox]{border:1.5px solid var(--line)!important}
.gradio-container .block:has(>.label-wrap){background:var(--card)}
.gradio-container .wrap:has(>.wrap-inner),.gradio-container textarea{border-color:var(--line)!important}
#workspace .tab-container{gap:4px;padding-bottom:5px}
#workspace .tab-container button:hover{background:var(--pop);color:#161519!important;border-radius:4px}
@media(max-width:700px){
.gradio-container:has(#workspace){padding:8px 0 20px!important}
.gradio-container .main,.gradio-container .wrap:has(>.contain){padding:12px!important}
#mast{gap:9px!important}#mast #refresh-files{min-width:160px!important;padding:8px!important;font-size:14px!important}
#workspace [role=tab]{padding:7px!important;font-size:14px!important}
#loghead{flex-wrap:wrap!important}#loghead>.block:nth-child(2){order:3;flex:1 1 100%!important}
#loghead .logtitle{font-size:14px}
#workspace .sheet{padding:12px!important}
.section{font-size:18px}}

@media screen and (max-width:700px){

.contain:has(#mast){width:calc(100vw - 32px)!important;max-width:none!important;margin-left:calc(50% - 50vw + 16px)!important}
#mast{align-items:center!important}
#mast #refresh-files{flex:1 1 145px!important; min-width:155px!important}
#workspace .label-wrap>span{text-align:left}
#loghead{flex-wrap:wrap!important}
#loghead>.block:nth-child(2){order:3;flex:1 1 100%!important}
}
#mast #theme-toggle{flex:0 0 44px!important;width:44px!important;min-width:44px!important;height:42px;padding:0!important;font-size:0!important;background:var(--card) url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22%23191a1c%22%20stroke-width%3D%222%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Cpath%20d%3D%22M20.9%2014.1A9.1%209.1%200%200%201%209.9%203.1a9.2%209.2%200%201%200%2011%2011Z%22%20fill%3D%22%23bba3ff%22%2F%3E%3C%2Fsvg%3E") center/24px 24px no-repeat!important}
.dark #mast #theme-toggle{background-image:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22%23ffda46%22%20stroke-width%3D%222%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Ccircle%20cx%3D%2212%22%20cy%3D%2212%22%20r%3D%224.3%22%20fill%3D%22%23ffda46%22%2F%3E%3Cpath%20d%3D%22M12%201v3m0%2016v3M1%2012h3m16%200h3M4%204l2.2%202.2M18%2018l2%202M4%2020l2-2M18%206l2-2%22%2F%3E%3C%2Fsvg%3E")!important}
#mast #lang{min-width:102px!important;width:102px!important;flex:0 0 102px!important;padding:0!important;background:none!important;overflow:visible!important}
#mast #lang .wrap:has(.wrap-inner){background:var(--card);border:2px solid var(--line)!important;box-shadow:3px 3px var(--lift)!important;border-radius:5px;height:42px;display:block;padding:0!important}
#mast #lang .wrap-inner{height:100%;padding:0!important}
#mast #lang .secondary-wrap{height:100%;padding:0 9px!important;display:flex;align-items:center;gap:0}
#mast #lang .icon-wrap{flex:none!important;width:15px!important;display:flex!important}
#mast #lang .icon-wrap svg{width:15px!important;height:15px!important}
#mast #lang .reference{position:absolute;left:-2px;bottom:-9px;width:100%}
#mast #lang li .inner-item{display:none!important}
#mast #lang li{justify-content:flex-start!important;gap:14px!important}
#mast #lang .wrap-inner:focus-within{outline-offset:2px}
#mast #lang input{font-size:16px!important;font-weight:750!important;padding:0 0 0 7px!important;min-width:0!important;color:var(--ink)!important}
#mast #lang .secondary-wrap:before,#mast #lang li:before{content:'';display:inline-block;flex:none;width:23px;height:15px;outline:1px solid #101010;border-radius:1px;background:linear-gradient(#fff 33.33%,#1641ae 33.33% 66.66%,#df2d32 66.66%)}
#mast #lang.en .secondary-wrap:before,#mast #lang li:nth-child(2):before{background:url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22none%22%20stroke-width%3D%222%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%3E%3Crect%20width%3D%2224%22%20height%3D%2224%22%20fill%3D%22%23163784%22%2F%3E%3Cpath%20d%3D%22M0%204l24%2016M0%2020L24%204%22%20stroke%3D%22white%22%20stroke-width%3D%224%22%2F%3E%3Cpath%20d%3D%22M0%204l24%2016M0%2020L24%204%22%20stroke%3D%22%23cf1835%22%20stroke-width%3D%221.4%22%2F%3E%3Cpath%20d%3D%22M0%2012h24M12%200v24%22%20stroke%3D%22white%22%20stroke-width%3D%227%22%2F%3E%3Cpath%20d%3D%22M0%2012h24M12%200v24%22%20stroke%3D%22%23cf1835%22%20stroke-width%3D%224%22%2F%3E%3C%2Fsvg%3E") center/24px 24px}
#mast #lang li{display:flex;gap:8px;align-items:center;font-size:16px;padding:10px 8px;cursor:pointer}
#mast #lang li svg{display:none}
#mast #lang ul{min-width:102px;box-shadow:3px 3px var(--lift);border:2px solid var(--line);border-radius:5px;background:var(--card)}
#mast #lang li:hover,#mast #lang li.selected{background:#ffda46;color:#161519}
#mast #lang:focus-within .wrap-inner,#mast #theme-toggle:focus-visible{outline:2px solid var(--pop)}
@media(max-width:700px){#mast{gap:8px!important}#mast #refresh-files{min-width:130px!important;font-size:13px!important;flex:1 1 130px!important}}
#mast #power-btn{flex:0 0 44px!important;width:44px!important;min-width:44px!important;height:42px;padding:0!important;font-size:0!important;border-color:#161519!important;background:#ff9486 url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20stroke%3D%22%2318181a%22%20stroke-width%3D%222.5%22%20stroke-linecap%3D%22round%22%3E%3Cpath%20d%3D%22M12%202v10M6.5%205.5a9%209%200%201%200%2011%200%22%2F%3E%3C%2Fsvg%3E") center/23px 23px no-repeat!important}
#exit-box,#exit-status{background:var(--card);border:2px solid #ff9486!important;padding:14px!important;align-items:center;border-radius:5px}
@media(max-width:700px){#mast #refresh-files{order:5;flex-basis:100%!important}}
"""


def panel(number, ru, en):
    return gr.HTML(f'<div class="section"><b>{number}</b>{t(ru,en)}</div>')


def mode_fields(mode):
    return tuple(gr.update(visible=v) for v in (
        mode in ("topk", "dare", "ties", "dare_ties"),
        mode in ("dare", "dare_ties", "svd_delta"),
        mode == "svd_delta", mode in ("ties", "dare_ties"), mode == "add"))


DTYPES_UI = [(t("как у исходной модели", "same as the source"), "same"), ("bf16", "bf16"), ("fp16", "fp16"),
             ("fp32", "fp32")]
MODES_UI = [(t("add — обычная дельта", "add — plain delta"), "add"),
            (t("topk — только самые сильные изменения", "topk — only the strongest changes"), "topk"),
            (t("ties — согласование A−C и B−C", "ties — consensus of A−C and B−C"), "ties"),
            (t("dare_ties — случайное прореживание и согласование", "dare_ties — random drop and consensus"), "dare_ties"),
            (t("svd_delta — сжатие B−C", "svd_delta — low-rank B−C"), "svd_delta"),
            (t("dare — случайное прореживание", "dare — random drop"), "dare"),
            (t("ortho — без части, параллельной весам A", "ortho — without the part parallel to A's weights"), "ortho"),
            (t("ortho_delta — без того, что A уже взяла от C (без двойной дозы)",
               "ortho_delta — without what A already took from C (no double dose)"), "ortho_delta"),
            (t("normdir — без «выцветания»", "normdir — no 'fading'"), "normdir")]
PRESETS_UI = [(t("official (28→40)", "official (28→40)"), "official"), (t("even (догадка)", "even (guess)"), "even"),
              (t("свои позиции", "custom positions"), "custom")]
DEEP_INFO = t("Как в рецептах Forge Neo: блоки, подстроки имён слоёв через пробел, значение. "
              "Число в начале = M по умолчанию. {M} подставляет значение из поля M. "
              "adapter:*:0 — правило для llm_adapter. ^cross_attn — только слои, чьё имя начинается с cross_attn "
              "(без adaln_modulation_cross_attn).",
              "As in Forge Neo recipes: blocks, layer-name substrings separated by spaces, value. "
              "A number first = default M. {M} inserts the value from the M field. "
              "adapter:*:0 — a rule for llm_adapter. ^cross_attn — only layers whose name starts with cross_attn "
              "(not adaln_modulation_cross_attn).")
DEVICES = [(t("авто (видеокарта, если есть)", "auto (GPU if available)"), "auto"), ("cuda", "cuda"), ("cpu", "cpu")]


def request_shutdown():
    queue = scheduler()
    with queue.cv:
        if queue.active or any(job.record["state"] == "waiting" for job in queue.pending.values()):
            raise gr.Error(t("Сначала завершите или отмените задания в очереди.",
                             "Finish or cancel queued jobs before exiting."))
        if _closing.is_set():
            raise gr.Error(t("Приложение завершает работу.", "Application is closing."))
        _closing.set()
    threading.Timer(1.2, os._exit, args=(0,)).start()
    return gr.update(visible=False), gr.update(visible=True)


def switch_lang(v):
    if v not in ("ru", "en") or v == SET.get("lang"):
        return gr.update(value=SET.get("lang", "en"))
    queue = scheduler()
    with queue.cv:
        if queue.active or any(job.record["state"] == "waiting" for job in queue.pending.values()):
            gr.Warning(t("Дождитесь завершения заданий перед сменой языка.",
                         "Wait for queued jobs to finish before changing language."))
            return gr.update(value=SET.get("lang", "en"))
        if _closing.is_set():
            return gr.update(value=SET.get("lang", "en"))
        _closing.set()
    SET["lang"] = v
    try:
        write_settings()
    except OSError:
        _closing.clear()
        raise

    def restart():
        if os.environ.get("ANIMA_RUNNER") == "1":
            os._exit(3)  # run.bat / run.sh restart the app on exit code 3
        env = dict(os.environ, ANIMA_NO_BROWSER="1")
        flags = 0x01000000 if os.name == "nt" else 0  # CREATE_BREAKAWAY_FROM_JOB: the new app outlives this one
        subprocess.Popen([sys.executable] + sys.argv, cwd=str(ROOT), env=env, creationflags=flags)
        os._exit(0)

    threading.Timer(0.8, restart).start()
    return gr.update()


def source_selector():
    return gr.Radio([("Auto", "auto"), ("2B", "28"), ("2.9B", "40")], value="auto",
                    label=t("Исходная архитектура LoRA", "Source LoRA architecture"),
                    info=t("Для частичной LoRA выбери исходную модель. Выбор действует на весь список.",
                           "For partial adapters select the original model. Applies to the entire list."))


def build():
    copy_options = ({"buttons": ["copy"]} if "buttons" in _inspect.signature(gr.Textbox).parameters
                    else {"show_copy_button": True})
    columns = "column_count" if "column_count" in _inspect.signature(gr.Dataframe).parameters else "col_count"
    with gr.Blocks(title="Anima Merger", fill_width=True, **({} if STYLE_AT_LAUNCH else {"css": CSS, "theme": gr.themes.Soft()})) as ui:
        with gr.Row(elem_id="mast"):
            gr.HTML(f'<div class="brand">{LOGO}AnimaMerger <small>v{VERSION}</small></div>')
            theme_btn = gr.Button(t("Сменить тему", "Toggle theme"), elem_id="theme-toggle", scale=0, min_width=44)
            language = SET.get("lang", "en")
            lang = gr.Dropdown([("Ru", "ru"), ("En", "en")], value=language, label=t("Язык", "Language"),
                               show_label=False, container=False, filterable=False, allow_custom_value=False,
                               elem_id="lang", elem_classes=[language], scale=0, min_width=102)
            refresh = gr.Button(t("↻  Обновить списки", "↻  Refresh files"), elem_id="refresh-files", scale=0, min_width=180)
            power = gr.Button(t("Выйти из AnimaMerger", "Quit AnimaMerger"), elem_id="power-btn", scale=0, min_width=44)
        with gr.Row(visible=False, elem_id="exit-box") as confirm_exit:
            gr.Markdown(t("**Завершить работу AnimaMerger?** Несохранённые поля формы будут сброшены.",
                          "**Quit AnimaMerger?** Unsaved form values will be lost."))
            dismiss = gr.Button(t("Отмена", "Cancel"), scale=0, min_width=115, elem_id="exit-cancel")
            quit_app = gr.Button(t("Выключить AnimaMerger", "Quit AnimaMerger"), variant="stop",
                                 scale=0, min_width=215, elem_id="exit-confirm")
        goodbye = gr.Markdown(t("**AnimaMerger завершает работу.** Вкладку можно закрыть.",
                                "**AnimaMerger is shutting down.** You can close this tab."), visible=False,
                              elem_id="exit-status")
        power.click(lambda: gr.update(visible=True), None, confirm_exit, queue=False, api_name=False)
        dismiss.click(lambda: gr.update(visible=False), None, confirm_exit, queue=False, api_name=False)
        quit_app.click(request_shutdown, None, [confirm_exit, goodbye], queue=False, api_name=False)
        ui.load(None, None, None, js="() => (" + THEME_JS + ")(false)", queue=False)
        theme_btn.click(None, None, None, js="() => (" + THEME_JS + ")(true)", queue=False)
        with gr.Accordion(t("Папки моделей, LoRA и результатов", "Model, LoRA and output folders"), open=False):
            with gr.Row():
                models_dir = gr.Textbox(label=t("Модели", "Models"), value=SET["models_dir"])
                lora_dir = gr.Textbox(label="LoRA", value=SET["lora_dir"])
                out_dir_tb = gr.Textbox(label=t("Результаты", "Output"), value=SET["out_dir"])

        dds, ldds, mdds, mlds = [], [], [], []

        def model_dd(label, info=None):
            d = gr.Dropdown(label=label, info=info, choices=scan_files(SET["models_dir"]), value=None,
                            allow_custom_value=True, filterable=True)
            dds.append(d)
            return d

        def models_multi(label, info=None):
            d = gr.Dropdown(label=label, info=info, choices=scan_files(SET["models_dir"]), multiselect=True,
                            value=[], allow_custom_value=True, filterable=True)
            mdds.append(d)
            return d

        def pick_buttons(target):
            with gr.Row():
                b28 = gr.Button(t("Все 2B (28 блоков)", "All 2B (28 blocks)"), size="sm")
                b40 = gr.Button(t("Все 2.9B (40 блоков)", "All 2.9B (40 blocks)"), size="sm")
                bclr = gr.Button(t("Очистить", "Clear"), size="sm")
            b28.click(lambda d: discover([d], "model", 28), models_dir, target)
            b40.click(lambda d: discover([d], "model", 40), models_dir, target)
            bclr.click(lambda: [], None, target)

        def guess_btn(models_sel, target, blocks_from=None):
            def g(sel, d):
                paths = list(sel or [])
                nb = file_kind(paths[0])["blocks"] if paths else None
                cands = discover([d], "model", nb) if nb else discover([d], "model")
                return guess_base(cands) or gr.update()
            b = gr.Button(t("Найти базу по имени", "Guess the base by name"), size="sm")
            b.click(g, [models_sel, models_dir], target)

        with gr.Tabs(elem_id="workspace"):
            with gr.Tab(t("Мердж", "Merge")):
                with gr.Column(elem_classes="sheet", elem_id="mergeform"):
                    with gr.Row():
                        panel("01", "Исходные модели", "Source models")
                        formula = gr.HTML('<div class="formula">A + (B − C) × M</div>', elem_id="equation")
                    with gr.Row():
                        mA = model_dd(t("A   /   Основная модель", "A   /   Main model"))
                        mB = model_dd(t("B   /   Файнтюн", "B   /   Fine-tune"))
                        mC = model_dd(t("C   /   База модели B", "C   /   Base of B"))
                    with gr.Accordion(t("Подобрать базу C для модели B", "Find a base C for model B"), open=False):
                        parent_state = gr.State(None)
                        gr.Markdown(t("Ближайшая модель может быть потомком или соседним чекпоинтом. Отрыв — отношение расстояний второго и первого кандидатов.",
                                      "The nearest model may be a descendant or sibling checkpoint. Gap is the second distance divided by the first."))
                        parent_pool = models_multi(t("Кандидаты для C", "Candidates for C"),
                                                   t("Пусто — вся папка моделей с подпапками.",
                                                     "Leave empty to search the entire models folder recursively."))
                        with gr.Row():
                            parent_exact = gr.Checkbox(value=False, label=t("Точно, без профилей", "Exact, bypass profiles"))
                            parent_go = gr.Button(t("Сравнить с B", "Compare with B"))
                        parent_summary = gr.Textbox(label=t("Результат поиска", "Search result"), interactive=False)
                        parent_table = gr.Dataframe(headers=t(["№", "Файл", "Расстояние, %", "Совпало тензоров"],
                                                               ["#", "File", "Distance, %", "Matching tensors"]),
                                                    datatype=["number", "str", "str", "str"], interactive=False)
                        with gr.Row():
                            parent_pick = gr.Dropdown(choices=[], interactive=True, label=t("Кандидат", "Candidate"), scale=4)
                            parent_apply = gr.Button(t("Подставить в C", "Use for C"), scale=1)
                with gr.Row(equal_height=True, elem_id="pair"):
                    with gr.Column(elem_classes="sheet", min_width=310):
                        panel("02", "Смешивание", "Blending")
                        with gr.Row():
                            m_mode = gr.Dropdown(MODES_UI, value="add", label=t("Метод", "Method"), elem_id="method", scale=3)
                            m_ms = gr.Textbox(label=t("Множитель M", "Multiplier M"), value="1.0", scale=2, min_width=130)
                        gr.Markdown(t("Для сетки укажите несколько M через запятую, например **0.3, 0.5, 0.7**.",
                                      "For a grid, enter several values such as **0.3, 0.5, 0.7**."), elem_classes="small-note")
                        m_dens = gr.Slider(0.02, 1, value=0.2, step=0.01, label=t("Плотность", "Density"), visible=False, elem_id="density")
                        m_seed = gr.Number(label=t("Сид", "Seed"), value=0, precision=0, visible=False)
                        m_rank = gr.Slider(1, 512, value=64, step=1, label=t("Ранг SVD", "SVD rank"), visible=False, elem_id="rank")
                        ties_note = gr.Markdown(t("Для TIES нужна общая база C. При M = 1 используется согласованная дельта.",
                                                  "TIES requires a shared base C. M = 1 uses the consensus delta."), visible=False)
                        m_mode.change(mode_fields, m_mode, [m_dens, m_seed, m_rank, ties_note, formula], queue=False)
                    with gr.Column(elem_classes="sheet", min_width=310):
                        panel("03", "Результат", "Output")
                        with gr.Row():
                            m_name = gr.Textbox(label=t("Имя файла", "Filename"), placeholder=t("Автоматически", "Automatic"))
                            m_dtype = gr.Dropdown(DTYPES_UI, value="same", label=t("Тип весов", "Weight dtype"))
                        m_dry = gr.Checkbox(label=t("Пробный запуск без сохранения", "Dry run without saving"))
                with gr.Accordion(t("Auto M · анализ блоков", "Auto M · block analysis"), open=False):
                    gr.Markdown(t("Выбери режим выше (кроме normdir). Плотность подбирается автоматически, ранг SVD задаёт верхнюю границу. M ограничен единицей. Применение сбросит deep и отдельный M для adaLN, вне блоков установит M = 0.",
                                  "Choose a mode above (except normdir). Density is automatic, SVD rank is a ceiling. M is capped at 1. Applying clears deep and the adaLN override, and sets non-block M to zero."))
                    auto_state = gr.State(None)
                    with gr.Row():
                        auto_target = gr.Slider(0.1, 10, value=1, step=0.1,
                                                label=t("Целевое изменение блока, %", "Target block change, %"))
                        auto_go = gr.Button(t("Рассчитать M", "Calculate M"))
                    auto_summary = gr.Textbox(label=t("Рекомендация", "Recommendation"), interactive=False)
                    auto_table = gr.Dataframe(headers=[t("Блок", "Block"), "‖Δ(M=1)‖ / ‖A‖, %", "M"],
                                              datatype=["number"] * 3, interactive=False)
                    with gr.Row():
                        auto_blocks = gr.Checkbox(value=True, label=t("По блокам", "Per block"))
                        auto_apply = gr.Button(t("Применить параметры", "Apply parameters"))
                with gr.Accordion(t("Дополнительные множители", "More multipliers"), open=False):
                    with gr.Row():
                        m_adaln = gr.Number(label=t("M для adaLN (пусто = как M, 0 = оставить от A)",
                                                    "M for adaLN (empty = as M, 0 = keep A)"), value=None)
                        m_nonb = gr.Number(label=t("M для не-блочных весов (пусто = как M)", "M for non-block weights (empty = as M)"),
                                           value=None)
                    m_blk = gr.Textbox(label=t("Поблочные коэффициенты (× M)", "Per-block factors (× M)"),
                                       placeholder="0-9:0.5,30-39:1.2")
                    m_deep = gr.Textbox(label=t("Точные правила по блокам и слоям", "Exact rules per block and layer"), lines=2,
                                        placeholder="0, L16-L27:mlp.layer1 mlp.layer2:{M}, adapter:*:0", info=DEEP_INFO)
                with gr.Row(elem_id="actions"):
                    m_estimate = gr.Button(t("Оценить RAM и диск", "Estimate RAM and disk"))
                    m_check = gr.Button(t("Проверить без записи", "Preflight"))
                    m_go = gr.Button(t("Запустить мердж   →", "Start merge   →"), variant="primary", elem_id="runmerge")

            with gr.Tab("LoRA"):
                with gr.Tabs():
                    with gr.Tab(t("Вшить LoRA", "Bake LoRA")):
                        gr.Markdown(t("Вшивает одну или несколько LoRA / LoHa / LoKr / DoRA в модель. Понимает форматы kohya, "
                                      "diffusion-pipe, ComfyUI. LoRA от 2B на модели 2.9B (и наоборот) раскладывается "
                                      "по официальной схеме расширения.",
                                      "Bakes one or more LoRA / LoHa / LoKr / DoRA into a model. Understands kohya, diffusion-pipe "
                                      "and ComfyUI formats. A 2B LoRA on a 2.9B model (and back) is mapped by the official "
                                      "expansion layout."), elem_classes="small-note")
                        bM = model_dd(t("Модель", "Model"))
                        with gr.Row():
                            b_pick = gr.Dropdown(label=t("LoRA из папки", "LoRA from the folder"), choices=scan_files(SET["lora_dir"]), value=None,
                                                 allow_custom_value=True, filterable=True, scale=4)
                            ldds.append(b_pick)
                            b_str = gr.Number(label=t("Сила", "Strength"), value=1.0, scale=1)
                            b_add = gr.Button(t("➕ Добавить", "➕ Add"), scale=1)
                        b_rows = gr.Dataframe(headers=[t("LoRA (путь или имя в папке LoRA)", "LoRA (path or name in the LoRA folder)"),
                                                       t("Сила", "Strength")],
                                              datatype=["str", "number"], value=[["", 1.0]],
                                              **{columns: (2, "fixed")}, interactive=True, label=t("Список LoRA", "LoRA list"))
                        b_source = source_selector()
                        with gr.Row():
                            b_cap = gr.Slider(0, 0.3, value=0, step=0.01, label=t("Ограничитель изменения слоя", "Layer change limiter"),
                                              info=t("0 = выкл. 0.03–0.08 — защита от «пережарки», когда вшиваешь несколько LoRA",
                                                     "0 = off. 0.03–0.08 protects from over-baking when baking several LoRAs"))
                            b_mins = gr.Slider(0, 1, value=0, step=0.05,
                                               label=t("LoRA 2B → модель 2.9B: доля для вставленных блоков",
                                                       "2B LoRA → 2.9B model: share for inserted blocks"),
                                               info=t("0 = не трогать вставленные блоки", "0 = leave the inserted blocks alone"))
                        b_deep = gr.Textbox(label=t("Множители по блокам и слоям", "Multipliers per block and layer"), lines=1,
                                            placeholder="1, L00-L03:*:0.5, L20-L27:mlp:0, adapter:*:0",
                                            info=t("Число в начале — общий множитель (1). Удобно, чтобы LoRA персонажа не тащила чужой стиль. ",
                                                   "A number first is the global multiplier (1). Handy to keep a character LoRA from dragging in its style. ")
                                            + DEEP_INFO)
                        with gr.Accordion(t("Конфликты LoRA и автобаланс", "LoRA conflicts and auto balance"), open=False):
                            bal_state = gr.State(None)
                            gr.Markdown(t("Оценка для текущего списка до сетки силы и округления. Знак сохраняется, сила может только уменьшиться по модулю.",
                                          "Estimates use the current list before grid scaling and casting. Signs stay fixed and strengths can only decrease in magnitude."))
                            with gr.Row():
                                bal_target = gr.Slider(0.1, 25, value=2, step=0.1,
                                                       label=t("Предел изменения весов, %", "Weight change limit, %"))
                                bal_priority = gr.Textbox(label=t("Приоритеты по порядку строк", "Priorities in row order"),
                                                          placeholder="2, 1, 1", info=t("Пусто = поровну", "Blank = equal"))
                            bal_go = gr.Button(t("Сравнить и рассчитать", "Compare and calculate"))
                            bal_summary = gr.Textbox(label=t("Прогноз", "Estimate"), interactive=False)
                            bal_rows = gr.Dataframe(headers=t(["№", "LoRA", "Тензоры", "Сила", "Вклад, %", "Предложение"],
                                                               ["#", "LoRA", "Tensors", "Strength", "Impact, %", "Suggested"]),
                                                    datatype=["number", "str"] + ["number"] * 4, interactive=False)
                            gr.Markdown(t("Косинус по общим тензорам до ограничителя. −1 — противоположные изменения, +1 — совпадающие, прочерк — нет пересечения.",
                                          "Cosine on shared tensors before clipping. −1 means opposite, +1 aligned, a dash means no overlap."))
                            bal_pairs = gr.Dataframe(headers=t(["№ A", "№ B", "Общих", "Противоположных", "Косинус", "Наибольший конфликт"],
                                                                ["# A", "# B", "Shared", "Opposing", "Cosine", "Strongest conflict"]),
                                                     datatype=["number"] * 4 + ["str", "str"], interactive=False)
                            bal_apply = gr.Button(t("Перенести силы в список", "Apply strengths to list"))
                        with gr.Row():
                            b_grid = gr.Textbox(label=t("Сетка общей силы (необязательно)", "Global strength grid (optional)"),
                                                placeholder="0.6, 0.8, 1.0",
                                                info=t("Умножает силу всех LoRA; сохранит по файлу на значение",
                                                       "Multiplies all LoRA strengths; saves one file per value"))
                            b_name = gr.Textbox(label=t("Имя выходного файла (пусто = автоматически)", "Output file name (empty = automatic)"))
                            b_dtype = gr.Dropdown(DTYPES_UI, value="same", label=t("Тип сохранения", "Save as"))
                        with gr.Row():
                            b_dry = gr.Checkbox(label=t("Пробный прогон (только проверить, что LoRA ложится)",
                                                        "Dry run (only check that the LoRA fits)"))
                            b_go = gr.Button(t("▶ Вшить", "▶ Bake"), variant="primary")

                    # ---------------- extract
                    with gr.Tab(t("Извлечь LoRA", "Extract LoRA")):
                        gr.Markdown(t("Делает LoRA из разницы двух моделей (SVD). Например, модель со стилем = твой мердж, "
                                      "база = то, из чего он сделан. Результат сохраняется в папку LoRA.",
                                      "Makes a LoRA from the difference of two models (SVD). E.g. model with the style = your merge, "
                                      "base = what it was made from. The result goes to the LoRA folder."),
                                    elem_classes="small-note")
                        with gr.Row():
                            xT = model_dd(t("Модель со стилем / концептами", "Model with the style / concepts"))
                            xB = model_dd(t("База (что вычесть)", "Base (what to subtract)"))
                        with gr.Row():
                            x_rank = gr.Slider(4, 256, value=32, step=4, label=t("Ранг", "Rank"),
                                               info=t("16–32 стиль, 64–128 если разница большая", "16–32 for a style, 64–128 for a big difference"))
                            x_ra = gr.Number(label=t("Ранг для adaLN (0 = как общий)", "adaLN rank (0 = same)"), value=0, precision=0)
                            x_dev = gr.Radio(["auto", "cuda", "cpu"], value="auto", label=t("Устройство", "Device"))
                        x_energy = gr.Slider(0, 100, step=1, value=0,
                                             label=t("Адаптивный ранг · энергия SVD, %", "Adaptive rank · SVD energy, %"),
                                             info=t("0 — фиксированный ранг. Иначе ранг выше задаёт предел. Оценка до обрезки.",
                                                    "0 keeps fixed rank. Otherwise the ranks above are limits. Measured before clipping."))
                        x_deep = gr.Textbox(label=t("Какие блоки/слои брать", "Which blocks/layers to take"), placeholder="1, L00-L03:*:0",
                                            info=t("Пусто = все блоки. 0 у правила = не включать эти слои в LoRA",
                                                   "Empty = all blocks. 0 in a rule = leave those layers out"))
                        with gr.Row():
                            x_nonb = gr.Checkbox(label=t("Включить адаптер и не-блочные слои", "Include the adapter and non-block layers"))
                            x_clamp = gr.Number(label=t("Обрезка выбросов (квантиль, 0 = выкл, напр. 0.99)",
                                                        "Clip outliers (quantile, 0 = off, e.g. 0.99)"), value=0)
                            x_dtype = gr.Dropdown(["bf16", "fp16", "fp32"], value="bf16", label=t("Тип сохранения", "Save as"))
                        x_name = gr.Textbox(label=t("Имя файла LoRA (пусто = автоматически)", "LoRA file name (empty = automatic)"))
                        with gr.Row():
                            x_dry = gr.Checkbox(label=t("Пробный прогон (оценить точность без сохранения)", "Dry run (estimate accuracy, don't save)"))
                            x_go = gr.Button(t("▶ Извлечь", "▶ Extract"), variant="primary")

                    # ---------------- merge LoRAs
                    with gr.Tab(t("Смешать LoRA", "Mix LoRAs")):
                        gr.Markdown(t("Смешивает несколько LoRA в одну, без модели. **concat** — точно, без потерь: ранг "
                                      "итоговой LoRA = сумма рангов. **svd** — сжимает смесь до заданного ранга (меньше файл, "
                                      "небольшая потеря точности, покажет её в логе). Правила по блокам позволяют, например, "
                                      "взять композицию от одной LoRA, а линию и фактуру от другой. Результат — в папку LoRA.",
                                      "Mixes several LoRAs into one, no model needed. **concat** — exact, lossless: the result's "
                                      "rank = sum of ranks. **svd** — compresses the mix to a chosen rank (smaller file, a small "
                                      "accuracy loss shown in the log). Block rules let you e.g. take composition from one LoRA "
                                      "and line and texture from another. The result goes to the LoRA folder."),
                                    elem_classes="small-note")
                        with gr.Row():
                            j_pick = gr.Dropdown(label=t("LoRA из папки", "LoRA from the folder"), choices=scan_files(SET["lora_dir"]),
                                                 value=None, allow_custom_value=True, filterable=True, scale=4)
                            ldds.append(j_pick)
                            j_str = gr.Number(label=t("Сила", "Strength"), value=0.5, scale=1)
                            j_add = gr.Button(t("➕ Добавить", "➕ Add"), scale=1)
                        j_rows = gr.Dataframe(headers=[t("LoRA (путь или имя в папке LoRA)", "LoRA (path or name in the LoRA folder)"),
                                                       t("Сила", "Strength")],
                                              datatype=["str", "number"], value=[["", 0.5]],
                                              **{columns: (2, "fixed")}, interactive=True, label=t("Список LoRA", "LoRA list"))
                        j_source = source_selector()
                        j_deep = gr.Textbox(label=t("Множители по блокам и слоям (для всех LoRA)", "Multipliers per block and layer (all LoRAs)"),
                                            placeholder="1, L00-L13:*:0.5, adapter:*:0", info=DEEP_INFO)
                        with gr.Row():
                            j_mode = gr.Radio([(t("авто (concat, если можно)", "auto (concat if possible)"), "auto"),
                                               ("concat", "concat"), ("svd", "svd")], value="auto", label=t("Способ", "Method"))
                            j_rank = gr.Slider(4, 256, value=64, step=4, label=t("svd: ранг результата", "svd: result rank"),
                                               info=t("для двух LoRA ранга 32 — 64 без потерь", "for two rank-32 LoRAs, 64 is lossless"))
                            j_dev = gr.Radio(["auto", "cuda", "cpu"], value="auto", label=t("Устройство", "Device"))
                        with gr.Row():
                            j_name = gr.Textbox(label=t("Имя файла (пусто = автоматически)", "File name (empty = automatic)"))
                            j_dtype = gr.Dropdown(["bf16", "fp16", "fp32"], value="bf16", label=t("Тип сохранения", "Save as"))
                        with gr.Row():
                            j_dry = gr.Checkbox(label=t("Пробный прогон (не сохранять)", "Dry run (don't save)"))
                            j_go = gr.Button(t("▶ Смешать", "▶ Mix"), variant="primary")

                    # ---------------- convert LoRA
                    with gr.Tab(t("Конвертер LoRA 2B ↔ 2.9B", "LoRA converter 2B ↔ 2.9B")):
                        gr.Markdown(t("Перекладывает файл LoRA на другую архитектуру по официальной схеме расширения: "
                                      "блоки 2B встают на свои места в 2.9B. Получается обычная LoRA, которую можно подключать "
                                      "в любом интерфейсе без переходников. Исходники не меняются.",
                                      "Re-lays a LoRA file onto the other architecture by the official expansion layout: "
                                      "2B blocks go to their places in 2.9B. The result is a normal LoRA usable in any UI "
                                      "without adapters. Source files are not changed."), elem_classes="small-note")
                        with gr.Row():
                            v_files = gr.Dropdown(label=t("LoRA", "LoRA"), choices=scan_files(SET["lora_dir"], "lora"),
                                                  multiselect=True, value=[], allow_custom_value=True, filterable=True, scale=3)
                            mlds.append(v_files)
                            v_folder = gr.Textbox(label=t("…или вся папка", "…or a whole folder"), scale=2)
                        v_source = source_selector()
                        with gr.Row():
                            v_to = gr.Radio([(t("авто (в другую)", "auto (to the other one)"), "auto"), ("2B → 2.9B", "40"),
                                             ("2.9B → 2B", "28")], value="auto", label=t("Направление", "Direction"))
                            v_mins = gr.Slider(0, 1, value=0, step=0.05,
                                               label=t("2B → 2.9B: копия во вставленные блоки", "2B → 2.9B: copy into inserted blocks"),
                                               info=t("0 = вставленные блоки пустые (как при вшивании по умолчанию). 0.2–0.5 — "
                                                      "ослабленная копия соседнего блока", "0 = inserted blocks stay empty (like the bake default). "
                                                      "0.2–0.5 — a weakened copy of the neighbour block"))
                        v_out = gr.Textbox(label=t("Папка для результатов (пусто = рядом с исходником, суффикс _2.9B / _2B)",
                                                   "Output folder (empty = next to the source, suffix _2.9B / _2B)"))
                        v_go = gr.Button(t("▶ Сконвертировать", "▶ Convert"), variant="primary")

            # ---------------- analysis
            with gr.Tab(t("Анализ", "Analysis")):
                gr.Markdown(t("Анализаторы только читают файлы. Отчёт открывается ниже и сохраняется в папку `reports/` "
                              "(HTML с графиками + текст + JSON). На видеокарте считается в разы быстрее.",
                              "Analyzers only read files. The report opens below and is saved to the `reports/` folder "
                              "(HTML with charts + text + JSON). Much faster on a GPU."), elem_classes="small-note")
                with gr.Row():
                    a_dev = gr.Radio(DEVICES, value=SET.get("device", "auto"), label=t("Устройство", "Device"))
                    a_exact = gr.Checkbox(False, label=t("Точно, без профилей (медленно)", "Exact, no profiles (slow)"),
                                          info=t("По умолчанию модели сканируются один раз, их профиль сохраняется в "
                                                 "profiles/, и следующие анализы идут за секунды (погрешность 1–2%).",
                                                 "By default each model is scanned once and its profile is saved to "
                                                 "profiles/; later analyses take seconds (within 1–2%)."))
                with gr.Accordion(t("Профили моделей", "Model profiles"), open=False):
                    gr.Markdown(t("Профиль — небольшой «слепок» модели (около 7 МБ для 2.9B). Строится при первом анализе "
                                  "модели, а дальше анализ читает только его. Можно построить заранее для всей папки, "
                                  "например на ночь: потом любой анализ этих моделей займёт секунды. Изменённый файл "
                                  "получит новый профиль сам, переименованный сохранит старый.",
                                  "A profile is a small 'snapshot' of a model (about 7 MB for 2.9B). It is built on the "
                                  "model's first analysis, and later analyses read only the profile. You can build them in "
                                  "advance for a whole folder, e.g. overnight: then any analysis of those models takes "
                                  "seconds. A changed file gets a new profile by itself; a renamed one keeps its profile."),
                                elem_classes="small-note")
                    a_pinfo = gr.Markdown(profiles_summary())
                    with gr.Row():
                        a_pdir = gr.Textbox(label=t("Папка с моделями", "Models folder"), value=SET["models_dir"], scale=3,
                                            info=t("по умолчанию — папка моделей сверху", "defaults to the models folder above"))
                        a_preb = gr.Checkbox(False, label=t("Пересобрать даже готовые", "Rebuild existing ones too"), scale=1)
                    with gr.Row():
                        a_pbuild = gr.Button(t("▶ Построить профили для папки", "▶ Build profiles for the folder"),
                                             variant="primary")
                        a_pref = gr.Button(t("Обновить сводку", "Refresh summary"), size="sm")
                    with gr.Row():
                        a_pok = gr.Checkbox(False, label=t("Да, удалить все профили", "Yes, delete all profiles"))
                        a_pclr = gr.Button(t("Очистить профили", "Clear profiles"), variant="stop", size="sm")
                with gr.Tabs():
                    with gr.Tab(t("Родитель", "Parent")):
                        gr.Markdown(t("От какой модели сделана цель. Пусто в кандидатах = все модели той же архитектуры в папке.",
                                      "Which model the target was made from. Empty candidates = all models of the same "
                                      "architecture in the folder."), elem_classes="small-note")
                        pT = model_dd(t("Цель", "Target"))
                        pC = models_multi(t("Кандидаты", "Candidates"))
                        pick_buttons(pC)
                        pB = model_dd(t("Официальная база (необязательно, для масштаба)", "Official base (optional, for scale)"))
                        guess_btn(pC, pB)
                        p_go = gr.Button(t("▶ Найти родителя", "▶ Find the parent"), variant="primary")
                    with gr.Tab(t("Семья", "Family")):
                        gr.Markdown(t("Кто от кого: расстояния, ближайшие родственники, одинаковые тензоры.",
                                      "Who comes from whom: distances, nearest relatives, identical tensors."),
                                    elem_classes="small-note")
                        fM = models_multi(t("Модели", "Models"))
                        pick_buttons(fM)
                        fR = model_dd(t("Эталон (обычно официальная база)", "Reference (usually the official base)"))
                        guess_btn(fM, fR)
                        f_go = gr.Button(t("▶ Построить древо", "▶ Build the tree"), variant="primary")
                    with gr.Tab(t("Геном / состав", "Genome / composition")):
                        gr.Markdown(t("Общие «гены» семейства и из чего собран каждый мердж (с весами и поблочно).",
                                      "Shared 'genes' of a family and what each merge is assembled from (with weights, per block)."),
                                    elem_classes="small-note")
                        gM = models_multi(t("Модели", "Models"))
                        pick_buttons(gM)
                        gB = model_dd(t("База", "Base"))
                        guess_btn(gM, gB)
                        g_go = gr.Button(t("▶ Расшифровать", "▶ Decode"), variant="primary")
                    with gr.Tab(t("Блоки", "Blocks")):
                        gr.Markdown(t("Где модели отличаются от эталона: по блокам (вставленные блоки 2.9B отмечены), "
                                      "по типам слоёв и частям вне блоков, плюс проверка устройства файлов.",
                                      "Where models differ from a reference: per block (inserted 2.9B blocks marked), "
                                      "per layer type and non-block part, plus a file structure check."),
                                    elem_classes="small-note")
                        kM = models_multi(t("Модели", "Models"))
                        pick_buttons(kM)
                        kR = model_dd(t("Эталон", "Reference"))
                        guess_btn(kM, kR)
                        kS = model_dd(t("Для 2.9B: база 2B (необязательно)", "For 2.9B: a 2B base (optional)"),
                                      t("покажет, трогали ли старые 28 блоков", "shows whether the original 28 blocks were touched"))
                        k_go = gr.Button(t("▶ Разобрать", "▶ Analyze"), variant="primary")
                    with gr.Tab(t("Рецепт / метаданные", "Recipe / metadata")):
                        gr.Markdown(t("Как сделана модель: шаги AnimaMerger, рецепты других мерджеров, параметры обучения LoRA. "
                                      "Читаются только заголовки — мгновенно.",
                                      "How a model was made: AnimaMerger steps, other mergers' recipes, LoRA training "
                                      "parameters. Only headers are read — instant."), elem_classes="small-note")
                        rM = models_multi(t("Файлы", "Files"))
                        with gr.Row():
                            r_all = gr.Button(t("Все модели в папке", "All models in the folder"), size="sm")
                            r_sha = gr.Checkbox(label=t("SHA256 (медленно, для сверки с Civitai)", "SHA256 (slow, to match Civitai)"))
                        r_all.click(lambda d: [p for _, p in scan_files(d)], models_dir, rM)
                        r_go = gr.Button(t("▶ Показать", "▶ Show"), variant="primary")
                    with gr.Tab(t("Анализ LoRA", "LoRA analysis")):
                        gr.Markdown(t("Одна LoRA — сила, где работает, датасет по тегам. Несколько чекпоинтов одного "
                                      "обучения — график по шагам/эпохам: где LoRA «выучилась» и где дальше растёт только сила "
                                      "(риск пережога). Номера шагов берутся из имён (-step500, -000010) или метаданных.",
                                      "One LoRA — strength, where it works, dataset by tags. Several checkpoints of one training — "
                                      "a curve over steps/epochs: where the LoRA 'learned' and where only the strength keeps "
                                      "growing (over-baking risk). Step numbers come from file names (-step500, -000010) or metadata."),
                                    elem_classes="small-note")
                        with gr.Row():
                            lF = gr.Dropdown(label=t("LoRA", "LoRA"), choices=scan_files(SET["lora_dir"], "lora"),
                                             multiselect=True, value=[], allow_custom_value=True, filterable=True, scale=3)
                            mlds.append(lF)
                            lD = gr.Textbox(label=t("…или папка с чекпоинтами", "…or a folder with checkpoints"), scale=2)
                        with gr.Row():
                            lS = gr.Textbox(label=t("Номера шагов вручную (необязательно)", "Step numbers by hand (optional)"),
                                            placeholder="500, 1000, 1500",
                                            info=t("по алфавиту имён файлов", "in file-name order"))
                            lM = model_dd(t("Модель для оценки силы (необязательно)", "Model to measure strength against (optional)"))
                        l_go = gr.Button(t("▶ Анализировать", "▶ Analyze"), variant="primary")
                rep_file = gr.File(label=t("Файл отчёта (открой в браузере)", "Report file (open in a browser)"), interactive=False)
                rep_html = gr.HTML()

            # ---------------- recipe
            with gr.Tab(t("Рецепт", "Recipe")):
                gr.Markdown(RECIPE_HELP, elem_classes="small-note")
                r_text = gr.Textbox(label=t("Рецепт", "Recipe"), lines=10, elem_id="recipe",
                                    placeholder="Flat = merge a=... b=... c=... m=0.5 deep=\"0, L16-L27:mlp:0.5\"")
                with gr.Row():
                    r_clean = gr.Checkbox(label=t("Удалить промежуточные файлы после успешного завершения",
                                                  "Delete intermediate files after success"),
                                          info=t("Удаляются только шаги, на которые ссылаются через $; конечные результаты остаются",
                                                 "Only steps referenced via $ are deleted; final results stay"))
                    r_check = gr.Button(t("Проверить", "Check"))
                    r_run = gr.Button(t("▶ Выполнить рецепт", "▶ Run the recipe"), variant="primary")

            # ---------------- cross
            with gr.Tab(t("Перенос и карты", "Port & maps")):
                with gr.Tabs():
                    with gr.Tab(t("Перенос 2B ↔ 2.9B", "Port 2B ↔ 2.9B")):
                        gr.Markdown(t("Переносит дельту файнтюна на модель другой архитектуры по карте блоков. "
                                      "Направление определяется автоматически.",
                                      "Ports a fine-tune's delta onto a model of the other architecture using a block map. "
                                      "The direction is detected automatically."), elem_classes="small-note")
                        with gr.Row():
                            cT = model_dd(t("Target — модель другой архитектуры", "Target — a model of the other architecture"))
                            cF = model_dd(t("Файнтюн, который переносим", "The fine-tune to port"))
                            cFB = model_dd(t("База, от которой обучался файнтюн", "The base the fine-tune was trained from"))
                        with gr.Group():
                            c_src = gr.Radio(["spec", "auto", "file"], value="spec", label=t("Источник карты блоков", "Block map source"),
                                             info=t("spec — по схеме (official — опубликованная схема расширения); auto — по весам; file — готовая карта",
                                                    "spec — by a layout (official = the published expansion); auto — from the weights; file — a saved map"))
                            with gr.Row():
                                c_ref = model_dd(t("auto: эталонная база той же архитектуры, что target", "auto: a reference base of the target's architecture"),
                                                 t("нужна, если target — файнтюн, а не база", "needed if the target is a fine-tune, not a base"))
                            with gr.Row():
                                c_preset = gr.Dropdown(PRESETS_UI, value="official", label=t("spec: схема", "spec: layout"))
                                c_ins = gr.Textbox(label=t("spec: свои позиции вставленных слоёв (0-based)", "spec: custom inserted positions (0-based)"),
                                                   placeholder=t("пусто = по выбранной схеме", "empty = by the chosen layout"))
                                c_copy = gr.Radio(["prev", "next"], value="prev", label=t("spec (не official): копия какого соседа",
                                                                                          "spec (not official): copy of which neighbour"))
                            with gr.Row():
                                c_map = gr.Dropdown(label=t("file: карта", "file: map"), choices=scan_maps(), value=None, allow_custom_value=True)
                                c_save_map = gr.Checkbox(label=t("Сохранить использованную карту в maps/", "Save the used map to maps/"), value=True)
                        with gr.Row():
                            c_mins = gr.Slider(0, 1, value=0.0, step=0.05, label=t("Вверх: доля дельты для вставленных слоёв",
                                                                                   "Up: delta share for inserted layers"),
                                               info=t("0 = не трогать (безопасно), 0.2–0.5 = осторожно", "0 = leave alone (safe), 0.2–0.5 = careful"))
                            c_isrc = gr.Radio(["copy", "prev", "next", "avg"], value="copy",
                                              label=t("Вверх: чья дельта для вставленных слоёв", "Up: whose delta the inserted layers get"))
                            c_fold = gr.Slider(0, 1, value=0.0, step=0.05,
                                               label=t("Вниз: влить дельты вставленных слоёв в оригиналы", "Down: fold inserted-layer deltas into the originals"))
                        with gr.Row():
                            c_ms = gr.Textbox(label=t("M (можно несколько: 0.3, 0.5, 0.7)", "M (several allowed: 0.3, 0.5, 0.7)"), value="0.8")
                            c_name = gr.Textbox(label=t("Имя выходного файла (пусто = автоматически)", "Output file name (empty = automatic)"))
                            c_dtype = gr.Dropdown(DTYPES_UI, value="same", label=t("Тип сохранения", "Save as"))
                        with gr.Accordion(t("Дополнительные множители", "More multipliers"), open=False):
                            with gr.Row():
                                c_adaln = gr.Number(label=t("M для adaLN (пусто = как M, 0 = оставить от target)",
                                                            "M for adaLN (empty = as M, 0 = keep target)"), value=None)
                                c_nonb = gr.Number(label=t("M для не-блочных весов (пусто = как M)", "M for non-block weights (empty = as M)"),
                                                   value=None)
                            c_blk = gr.Textbox(label=t("Поблочные коэффициенты (× M), индексы target", "Per-block factors (× M), target indexes"),
                                               placeholder="0-9:0.5,30-39:1.2")
                            c_deep = gr.Textbox(label=t("Точные правила по блокам и слоям (индексы target)", "Exact rules per block and layer (target indexes)"),
                                                lines=2, placeholder="0, L16-L27:mlp.layer1 mlp.layer2:{M}", info=DEEP_INFO)
                        with gr.Row():
                            c_dry = gr.Checkbox(label=t("Пробный прогон (не сохранять)", "Dry run (don't save)"))
                            c_go = gr.Button(t("▶ Перенести", "▶ Port"), variant="primary")

                    # ---------------- map
                    with gr.Tab(t("Карта блоков", "Block map")):
                        gr.Markdown(t("Построить карту 2B ↔ 2.9B и сохранить в `maps/`. compare считает карту по весам и сверяет её со схемой.",
                                      "Build a 2B ↔ 2.9B map and save it to `maps/`. compare computes the map from the weights "
                                      "and checks it against the layout."), elem_classes="small-note")
                        with gr.Row():
                            pS = model_dd(t("База 2B (28 блоков)", "2B base (28 blocks)"))
                            pL = model_dd(t("База 2.9B (40 блоков)", "2.9B base (40 blocks)"))
                        with gr.Row():
                            p_src = gr.Radio(["auto", "spec", "compare"], value="compare", label=t("Источник", "Source"))
                            p_keep = gr.Radio(["auto", "spec"], value="spec", label=t("compare: какую сохранить", "compare: which to keep"))
                        with gr.Row():
                            p_preset = gr.Dropdown(PRESETS_UI, value="official", label=t("spec: схема", "spec: layout"))
                            p_ins = gr.Textbox(label=t("spec: свои позиции (0-based)", "spec: custom positions (0-based)"),
                                               placeholder=t("пусто = по выбранной схеме", "empty = by the chosen layout"))
                        p_name = gr.Textbox(label=t("Имя файла карты", "Map file name"), value="anima_map")
                        p_mgo = gr.Button(t("▶ Построить карту", "▶ Build the map"), variant="primary")

                    # ---------------- info
            with gr.Tab(t("Инфо о модели", "Model info")):
                iM = model_dd(t("Модель", "Model"))
                i_go = gr.Button(t("▶ Показать структуру", "▶ Show structure"))

            # ---------------- expert
            with gr.Tab(t("Очередь", "Queue")):
                gr.Markdown(t("Один исполнитель. При равном приоритете первым идёт более раннее задание. "
                              "После перезапуска возобновляй held вручную. Прерванные задания не повторяются.",
                              "One worker, FIFO within each priority. Resume held jobs manually after restart. "
                              "Interrupted jobs are never retried automatically."))
                q_table = gr.Dataframe(headers=["ID", t("Статус", "State"), t("Приоритет", "Priority"),
                                                t("Время", "Time"), t("Операции", "Commands"), t("Параметры", "Arguments"),
                                                t("Отчёт / ошибка", "Report / error")],
                                       interactive=False)
                with gr.Row():
                    q_id = gr.Number(label="ID", precision=0, minimum=1)
                    q_action = gr.Dropdown([(t("Высокий", "High"), "high"), (t("Обычный", "Normal"), "normal"),
                                            (t("Низкий", "Low"), "low"), (t("Возобновить", "Resume"), "resume"),
                                            (t("Отменить", "Cancel"), "cancel")], value="high", label=t("Действие", "Action"))
                    q_apply = gr.Button(t("Применить", "Apply"))
                    q_refresh = gr.Button(t("Обновить", "Refresh"))
                q_refresh.click(queue_rows, None, q_table, queue=False)
                q_apply.click(queue_change, [q_id, q_action], q_table, queue=False)
                gr.Timer(3).tick(queue_rows, None, q_table, queue=False)
            with gr.Tab(t("Эксперт", "Expert")):
                e_sample = gr.Number(label=t("auto-карта: элементов тензора для оценки схожести",
                                             "auto map: tensor elements to sample"), value=1_000_000, precision=0)
                e_out = gr.Textbox(label=t("Шаблоны выходных проекций (через пробел, пусто = по умолчанию)",
                                           "Output projection patterns (space-separated, empty = default)"),
                                   placeholder="output_proj out_proj to_out proj_out o_proj mlp.layer2 fc2 linear2")
                e_adaln = gr.Textbox(label=t("Шаблоны слоёв модуляции (пусто = по умолчанию)", "Modulation layer patterns (empty = default)"),
                                     placeholder="adaln adaLN modulation")
                gr.Markdown(t("Карты: ", "Maps: ") + f"`{MAP_DIR}`  \n" + t("Отчёты: ", "Reports: ") + f"`{ROOT / 'reports'}`  \n"
                            + t("Настройки: ", "Settings: ") + f"`{SETTINGS_FILE}`", elem_classes="small-note")

        with gr.Column(elem_id="console"):
            with gr.Row(elem_id="loghead"):
                gr.HTML('<div class="logtitle">' + t("Журнал операций", "Activity log") + '</div>')
                prog = gr.HTML()
                stop_btn = gr.Button(t("■  Стоп", "■  Stop"), variant="stop", size="sm", scale=0, min_width=100)
            log = gr.Textbox(show_label=False, lines=3, max_lines=12, autoscroll=True, elem_id="log",
                             **copy_options)

        # --- events
        def refresh_all(mdir, ldir, odir):
            save_settings(mdir, ldir, odir)
            ch, lch, lonly = scan_files(mdir), scan_files(ldir), scan_files(ldir, "lora")
            return ([gr.update(choices=ch) for _ in dds] + [gr.update(choices=ch) for _ in mdds]
                    + [gr.update(choices=lch) for _ in ldds] + [gr.update(choices=lonly) for _ in mlds]
                    + [gr.update(choices=scan_maps())])

        folders = [models_dir, lora_dir, out_dir_tb]
        targets = dds + mdds + ldds + mlds + [c_map]
        refresh.click(refresh_all, folders, targets)
        for tb in folders:
            tb.submit(refresh_all, folders, targets)
            tb.blur(lambda a, b, c: save_settings(a, b, c), folders, None)

        lang.input(switch_lang, lang, lang, queue=False).success(None, lang, None, queue=False, js="""(v) => {
            if (document.getElementById("lang").classList.contains(v)) return;
            let tries = 0;
            const waitForLanguage = async () => {
                try {
                    const res = await fetch(new URL("config", location.href), {cache: "no-store"});
                    const config = await res.json();
                    if (config.components.some(c => c.props.elem_id === "lang" && c.props.value === v)) {
                        location.reload();
                        return;
                    }
                } catch {}
                if (++tries < 60) setTimeout(waitForLanguage, 750);
                else location.reload();
            };
            setTimeout(waitForLanguage, 1500);
        }""")

        def remember_dev(d):
            SET["device"] = d
            write_settings()
        a_dev.change(remember_dev, a_dev, None)

        LP = [log, prog]
        LR = [log, prog, rep_html, rep_file]
        parent_inputs = [mB, parent_pool, models_dir, parent_exact]
        parent_go.click(preview_parent, parent_inputs,
                        [parent_state, parent_summary, parent_table, parent_pick, log, prog])
        parent_apply.click(apply_parent, [parent_state, parent_pick, *parent_inputs], mC)
        auto_inputs = [mA, mB, mC, auto_target, m_mode, m_seed, m_rank]
        auto_go.click(preview_m, [*auto_inputs, auto_state], [auto_state, auto_summary, auto_table, log, prog])
        auto_apply.click(apply_recommendation, [auto_state, *auto_inputs[:4], auto_blocks, m_mode, m_seed, m_rank, m_dens],
                         [m_ms, m_blk, m_mode, m_adaln, m_nonb, m_deep, m_dens, m_rank])
        merge_inputs = [mA, mB, mC, m_ms, m_adaln, m_nonb, m_blk, m_name, m_dtype, m_dry,
                        e_out, e_adaln, m_deep, m_mode, m_dens, m_seed, m_rank]
        m_go.click(do_merge, merge_inputs, LP, trigger_mode="multiple", concurrency_limit=None)
        m_estimate.click(estimate_merge, merge_inputs, LP)
        m_check.click(preflight_merge, merge_inputs, LP)
        b_add.click(add_lora_row, [b_rows, b_pick, b_str], b_rows)
        bal_inputs = [bM, b_rows, b_deep, b_cap, b_mins, b_source, bal_target, bal_priority]
        bal_go.click(preview_balance, bal_inputs, [bal_state, bal_summary, bal_rows, bal_pairs, log, prog])
        bal_apply.click(apply_balance, [bal_state, *bal_inputs], b_rows)
        b_go.click(do_bake, [bM, b_rows, b_deep, b_cap, b_mins, b_name, b_dtype, b_dry, b_grid, b_source], LP, trigger_mode="multiple", concurrency_limit=None)
        x_go.click(do_extract, [xT, xB, x_rank, x_ra, x_deep, x_nonb, x_clamp, x_dev, x_name, x_dtype, x_dry, x_energy], LP, trigger_mode="multiple", concurrency_limit=None
                   ).then(lambda d: gr.update(choices=scan_files(d)), lora_dir, b_pick)
        j_add.click(add_lora_row, [j_rows, j_pick, j_str], j_rows)
        j_go.click(do_lora_merge, [j_rows, j_deep, j_mode, j_rank, j_dev, j_name, j_dtype, j_dry, j_source], LP, trigger_mode="multiple", concurrency_limit=None
                   ).then(lambda d: gr.update(choices=scan_files(d)), lora_dir, b_pick)
        v_go.click(do_convert, [v_files, v_folder, v_to, v_mins, v_out, v_source], LP, trigger_mode="multiple", concurrency_limit=None
                   ).then(lambda d: gr.update(choices=scan_files(d)), lora_dir, b_pick)
        models_dir.change(lambda d: d, models_dir, a_pdir)
        a_pbuild.click(do_profiles_build, [a_pdir, a_preb], LP).then(profiles_summary, None, a_pinfo)
        a_pref.click(profiles_summary, None, a_pinfo)
        a_pclr.click(do_profiles_clear, a_pok, [a_pinfo, a_pok])
        p_go.click(do_parent, [pT, pC, pB, a_dev, a_exact], LR).then(profiles_summary, None, a_pinfo)
        f_go.click(do_family, [fM, fR, a_dev, a_exact], LR).then(profiles_summary, None, a_pinfo)
        g_go.click(do_genome, [gM, gB, a_dev, a_exact], LR).then(profiles_summary, None, a_pinfo)
        k_go.click(do_blocks, [kM, kR, kS, a_dev, a_exact], LR).then(profiles_summary, None, a_pinfo)
        r_go.click(do_meta, [rM, r_sha], LR)
        l_go.click(do_lora_info, [lF, lD, lS, lM, a_dev], LR)
        r_check.click(check_recipe, r_text, log)
        r_run.click(do_recipe, [r_text, r_clean], LP, trigger_mode="multiple", concurrency_limit=None)
        c_go.click(do_cross, [cT, cF, cFB, c_src, c_ref, c_ins, c_preset, c_copy, c_map, c_save_map,
                              c_mins, c_isrc, c_fold, c_ms, c_adaln, c_nonb, c_blk, c_name, c_dtype,
                              c_dry, e_sample, e_out, e_adaln, c_deep], LP, trigger_mode="multiple", concurrency_limit=None
                   ).then(lambda: gr.update(choices=scan_maps()), None, c_map)
        p_mgo.click(do_map, [pS, pL, p_src, p_ins, p_preset, p_keep, p_name, e_sample, e_out, e_adaln], LP, trigger_mode="multiple", concurrency_limit=None
                    ).then(lambda: gr.update(choices=scan_maps()), None, c_map)
        i_go.click(do_info, [iM, e_out, e_adaln], LP, trigger_mode="multiple", concurrency_limit=None)
        stop_btn.click(stop, None, None, queue=False)
    return ui


def kill_children_with_app():
    """Windows: put the app into a job object, so merge/analysis processes die when the app is closed
    (closing the console window otherwise leaves them running and holding tens of GB of RAM)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class EXT(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return
        info = EXT()
        info.Basic.LimitFlags = 0x2000 | 0x800  # KILL_ON_JOB_CLOSE | BREAKAWAY_OK (for the language restart)
        if k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
        globals()["_JOB"] = job  # keep the handle open for the app's lifetime
    except Exception:
        pass


if __name__ == "__main__":
    kill_children_with_app()
    port = int(os.environ.get("ANIMA_MERGER_PORT", "7887"))
    build().queue().launch(server_name="127.0.0.1", server_port=port,
                           favicon_path=str(Path(__file__).with_name("merger.svg")),
                           **({"css": CSS, "theme": gr.themes.Soft()} if STYLE_AT_LAUNCH else {}),
                           inbrowser=os.environ.get("ANIMA_NO_BROWSER") != "1")
