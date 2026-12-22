"""无人值守教师入口。保留上游逐题请求标记、回执解析和异常弃题语义。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection, HTTPSConnection
from ipaddress import ip_address
import json
import re
from threading import Event
from urllib.parse import urlsplit

from rsi.correction.failed_sources import load_trace
from rsi.correction.teacher_requests import check_call_limit, payload, request_once, send
from rsi.loop.files import read, tasks, write


# 历史实验没有这三个字段，必须继续使用当时的服务，不能跟随新实验的默认值。
LEGACY_ENDPOINT = dict(provider="deepseek", base_url="https://api.deepseek.com", api_key_env="DEEPSEEK_API_KEY")


def validate_endpoint(settings):
    """旧实验未记录服务配置，仍按原 DeepSeek 接口执行。"""
    settings = {**LEGACY_ENDPOINT, **settings}
    if settings["provider"] not in ("deepseek", "openai_compatible"):
        raise ValueError("teacher.provider 只支持 deepseek 或 openai_compatible")
    env = settings["api_key_env"]
    if (not isinstance(env, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*_API_KEY", env)
            or env == "RSI_AGENT_API_KEY"):
        raise ValueError("teacher.api_key_env 应为教师专用的大写 *_API_KEY 环境变量名")
    url = settings["base_url"]
    try:
        if not isinstance(url, str) or not url.isascii() or re.search(r"[\s?#\\]", url):
            raise ValueError
        endpoint = urlsplit(url)
        host, port = endpoint.hostname, endpoint.port
        if (endpoint.scheme not in ("http", "https") or not host or endpoint.username is not None
                or "%" in host or port == 0):
            raise ValueError
    except ValueError:
        # 不回显错误 URL，避免将误填在 URL 中的凭据写入日志。
        raise ValueError("teacher.base_url 应为不含凭据、查询参数和片段的 HTTP(S) 地址") from None
    if endpoint.scheme == "http":
        try:
            local = ip_address(host).is_loopback
        except ValueError:
            local = host == "localhost"
        if not local:
            raise ValueError("本地回环以外的教师地址必须使用 HTTPS")
    if env == LEGACY_ENDPOINT["api_key_env"] and (host != "api.deepseek.com" or port not in (None, 443)):
        raise ValueError("自定义教师地址需通过 teacher.api_key_env 指定独立的密钥环境变量")
    return endpoint


def _send(endpoint, key, body, timeout):
    """每次只发一个请求，不跟随重定向。保留上游回执字段，丢弃响应头与推理文本。"""
    prefix = endpoint.path.rstrip("/")
    if endpoint.hostname == "api.deepseek.com" and endpoint.port in (None, 443) and not prefix:
        return send(key, body, timeout)
    connection = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    conn = connection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        conn.request("POST", prefix + "/chat/completions", body,
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status != 200:
            return dict(status="http_error", http_status=response.status)
        answer = json.loads(response.read())
        choice = answer["choices"][0]
        usage = answer.get("usage") or {}
        return dict(status="received", model=answer.get("model"), request_id=answer.get("id"),
                    finish=choice.get("finish_reason"), content=choice["message"].get("content"),
                    tokens={name: usage.get(name, 0) for name in ("prompt_tokens", "completion_tokens")})
    finally:
        conn.close()


def needs_request(folder, rows):
    """原库只在没有请求标记时发包。回执丢失的任务算已请求。"""
    if (folder / "summary.json").exists():
        return False
    return any(not (folder / str(row["task_id"]) / "request.json").exists() for row in rows)


def diagnose(train, cfg, rows, limit, key):
    folder = train / "teacher"
    summary = folder / "summary.json"
    if summary.exists():
        result = read(summary)
        if result["total"] != len(rows):
            raise ValueError("教师记录与本轮错题数不一致")
        return result

    # 限额按整批计算。已发出但无回执的请求交给 request_once 判为 unknown，不重发。
    if any(not str(r["task_id"]).isascii() or not str(r["task_id"]).isdigit() for r in rows):
        raise ValueError("Shopping 任务 ID 应为非负整数")
    settings = {**LEGACY_ENDPOINT, **cfg["teacher"]}
    endpoint = validate_endpoint(settings)
    network = needs_request(folder, rows)
    if network:
        check_call_limit(rows, limit)
        if not key:
            raise ValueError(f"请在执行主机设置 {settings['api_key_env']}")
    pool = {t["task_id"]: t for t in tasks(cfg, "train")}
    stop = Event()
    counts = Counter()

    def work(row):
        if stop.is_set():
            return None
        task_id = row["task_id"]
        trace = load_trace(train, row)
        message = payload(settings, pool[task_id], trace)
        if settings.get("provider") == "openai_compatible":
            message.pop("thinking", None)
        body = json.dumps(message, ensure_ascii=False).encode()
        path = folder / str(task_id)
        saved = (path / "result.json").exists()
        if not network and not (path / "request.json").exists():
            raise ValueError("缺少已登记的请求标记")
        result = request_once(path, row, trace, body,
                              lambda raw: _send(endpoint, key, raw, settings["timeout"]))
        if not saved and result["status"] == "http_error" and result["http_status"] in (400, 401, 402, 403, 404, 422, 429):
            stop.set()
        return result["status"]

    def record(status):
        if status:
            counts[status] += 1
            write(folder / "progress.json", dict(done=sum(counts.values()), total=len(rows), counts=dict(counts)))

    pending = list(rows)
    if pending and not any(folder.glob("*/request.json")):
        first = work(pending.pop(0))
        record(first)
        if first not in ("diagnosed", "no_action"):
            raise RuntimeError("首个教师请求异常，已停止派发，检查本地回执后再恢复")
    with ThreadPoolExecutor(max_workers=settings["concurrency"]) as workers:
        jobs = [workers.submit(work, row) for row in pending]
        for job in as_completed(jobs):
            record(job.result())
    if stop.is_set() or sum(counts.values()) != len(rows):
        raise RuntimeError("教师阶段未完成，请检查本地回执")
    result = dict(total=len(rows), counts=dict(counts))
    write(summary, result)
    return result
