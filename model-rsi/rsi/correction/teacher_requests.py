"""DeepSeek 教师采集。先持久化请求标记，恢复时永远不重发同一轨迹。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
from hashlib import sha256
from http.client import HTTPSConnection
import json
import sys
from threading import Event

from rsi.loop.files import read, write
from .failed_sources import load_trace
from .shopping_teacher import build_messages, parse_diagnosis


def payload(settings, task, trace):
    return dict(model=settings["model"], max_tokens=settings["max_tokens"],
                thinking={"type": settings["thinking"]}, response_format={"type": "json_object"},
                messages=build_messages(task, trace))


def send(key, body, timeout):
    """固定 HTTPS 目的地，短连接无重试。不记录请求头和教师思考文本。"""
    conn = HTTPSConnection("api.deepseek.com", timeout=timeout)
    try:
        conn.request("POST", "/chat/completions", body, {
            "Content-Type": "application/json", "Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status != 200:
            return dict(status="http_error", http_status=response.status)
        answer = json.loads(response.read())
        choice = answer["choices"][0]
        usage = answer.get("usage", {})
        return dict(status="received", model=answer.get("model"), request_id=answer.get("id"),
                    finish=choice.get("finish_reason"), content=choice["message"].get("content"),
                    tokens={key: usage.get(key, 0) for key in ("prompt_tokens", "completion_tokens")})
    finally:
        conn.close()


def request_once(folder, row, trace, body, transport):
    # 断电或超时可能已经计费，保留占位并丢弃这一题。
    result = folder / "result.json"
    if result.exists():
        data = read(result)
        if data["source"] != row["sha256"]:
            raise ValueError("教师回执对应的原始轨迹发生变化")
        return data
    request, reply = folder / "request.json", folder / "reply.json"
    if not request.exists():
        write(request, dict(task_id=row["task_id"], source=row["sha256"],
                            payload_sha256=sha256(body).hexdigest()))
        try:
            value = transport(body)
        except Exception as exc:
            # 不记录可能含鉴权信息的完整异常或网络报文。
            value = dict(status="unknown", error=type(exc).__name__)
        write(reply, value)
    saved = read(request)
    if saved["source"] != row["sha256"] or saved["payload_sha256"] != sha256(body).hexdigest():
        raise ValueError("请求内容与冻结记录不同")
    value = read(reply) if reply.exists() else dict(status="unknown")
    diagnosis = None
    status = value["status"]
    if status == "received":
        diagnosis = parse_diagnosis(value["content"], trace) if value["finish"] == "stop" else None
        status = "diagnosed" if diagnosis else "no_action"
    data = dict(task_id=row["task_id"], source=row["sha256"], status=status,
                diagnosis=diagnosis, http_status=value.get("http_status"))
    write(result, data)
    return data


def check_call_limit(rows, limit):
    if not rows or limit < len(rows):
        raise ValueError(f"已保存 {len(rows)} 道待诊断错例，请核对授权后使用 --allow-calls 续跑")


def diagnose(folder, cfg, rows, source, tasks, limit):
    check_call_limit(rows, limit)
    pending = [row for row in rows if not (folder / str(row["task_id"]) / "result.json").exists()]
    counts = Counter(read(p)["status"] for p in folder.glob("*/result.json"))
    if pending:
        if not sys.stdin.isatty():
            raise RuntimeError("请在交互式终端输入教师凭据")
        key = getpass("DeepSeek key (hidden): ").strip()
        if not key:
            raise ValueError("缺少教师凭据")
        stop = Event()

        def work(row):
            if stop.is_set():
                return None
            task = tasks[row["task_id"]]
            trace = load_trace(source, row)
            body = json.dumps(payload(cfg, task, trace), ensure_ascii=False).encode()
            r = request_once(folder / str(row["task_id"]), row, trace, body,
                             lambda raw: send(key, raw, cfg["timeout"]))
            if r["status"] == "http_error" and r["http_status"] in (400, 401, 402, 403, 404, 422, 429):
                stop.set()
            return r

        def record(row):
            if row is None:
                return
            counts[row["status"]] += 1
            total = sum(counts.values())
            write(folder / "progress.json", dict(done=total, total=len(rows), counts=dict(counts)))
            if total == 1 or total % 10 == 0 or total == len(rows) or row["status"] == "http_error":
                print(f"教师 | {total}/{len(rows)} | {dict(counts)} | HTTP {row['http_status']}", flush=True)

        # 新实验先验证一个真实回执，模型或权限配置错误时不批量派发。
        if not counts:
            first = work(pending.pop(0))
            record(first)
            if first["status"] not in ("diagnosed", "no_action"):
                raise RuntimeError("首个教师请求未正常返回，请核查回执")
        with ThreadPoolExecutor(max_workers=cfg["concurrency"]) as pool:
            jobs = [pool.submit(work, row) for row in pending]
            for job in as_completed(jobs):
                record(job.result())
        if stop.is_set():
            raise RuntimeError("教师接口拒绝请求，停止新派发")
    if sum(counts.values()) != len(rows):
        raise RuntimeError("教师回执数与题单不符")
    write(folder / "summary.json", dict(total=len(rows), counts=dict(counts)))
