"""vLLM 起停：不真起 vllm，桩掉子进程和端口；状态机、权重下载分支、模型服务页的映射。"""

from __future__ import annotations

from vision_service import models, vllm_manager as vm


_n = [0]


def _reset(monkeypatch, tmp_path, installed=True, weights=True, port_open=False):
    # 每次一个新目录：同一个测试里前一次建的权重目录不能带到下一次
    _n[0] += 1
    tmp_path = tmp_path / f"r{_n[0]}"
    tmp_path.mkdir()
    monkeypatch.setattr(vm.config, "VLLM_BACKEND", "process")     # 这些用例验的是直接起进程那条路
    monkeypatch.setattr(vm, "_proc", None)
    monkeypatch.setattr(vm, "_started_at", None)
    monkeypatch.setattr(vm, "_last_error", None)
    monkeypatch.setattr(vm, "_downloading", False)
    monkeypatch.setattr(vm, "_download_error", None)
    monkeypatch.setattr(vm, "installed", lambda: installed)
    monkeypatch.setattr(vm, "_port_open", lambda: port_open)
    monkeypatch.setattr(vm, "health", lambda: {"ok": port_open, "models": ["m"]})
    monkeypatch.setattr(vm.config, "VLLM_LOCAL_ROOT", str(tmp_path))
    monkeypatch.setattr(vm.config, "VLLM_MODEL", "Org/M-AWQ")
    monkeypatch.setattr(vm, "LOG_PATH", str(tmp_path / "vllm.log"))
    if weights:
        d = tmp_path / "M-AWQ"
        d.mkdir()
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"0")


class _P:
    pid = 4242

    def __init__(self):
        self.alive = True

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=None):
        self.alive = False


def test_没装_没权重_端口被占_三种起不来的原因(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path, installed=False)
    r = vm.start()
    assert r["ok"] is False and "没装 vllm" in r["error"]
    _reset(monkeypatch, tmp_path, weights=False)
    started = []
    monkeypatch.setattr(vm.threading, "Thread", lambda **kw: type("T", (), {"start": lambda self: started.append(kw["target"])})())
    r = vm.start()
    assert r["ok"] is False and r["downloading"] is True and started and vm.status()["weights_ready"] is False
    _reset(monkeypatch, tmp_path, port_open=True)
    r = vm.start()
    assert r["ok"] is False and "占" in r["error"]


def test_起停_日志_状态(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    procs = []

    def popen(cmd, **kw):
        procs.append(cmd)
        kw["stdout"].write(b"INFO loading model\n")
        return _P()

    monkeypatch.setattr(vm.subprocess, "Popen", popen)
    r = vm.start()
    assert r["ok"] is True and procs and "--served-model-name" in procs[0] and "Org/M-AWQ" in procs[0]
    assert "--port" in procs[0] and procs[0][procs[0].index("--port") + 1] == str(vm.config.VLLM_PORT)
    st = vm.status()
    assert st["running"] is True and st["pid"] == 4242 and st["ready"] is False and "loading model" in "".join(st["log_tail"])
    assert vm.start()["note"] == "已经在跑"
    killed = []
    monkeypatch.setattr(vm.os, "killpg", lambda pg, sig: killed.append(sig))
    monkeypatch.setattr(vm.os, "getpgid", lambda pid: pid)
    r = vm.stop()
    assert r["ok"] is True and killed and vm.status()["running"] is False
    assert vm.stop()["note"] == "本来就没在跑"


def test_模型服务页的映射(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    row = next(m for m in models.list_models() if m["key"] == "vllm")
    assert row["available"] is False and "没启动" in row["note"] and row["error"] is None and row["vllm"]["weights_ready"] is True
    monkeypatch.setattr(vm, "start", lambda: {"ok": True, "note": "x"})
    r = models.act("vllm", "load")
    assert r["ok"] is True
    monkeypatch.setattr(vm, "stop", lambda: {"ok": True})
    assert models.act("vllm", "unload")["ok"] is True
    r = models.act("vllm", "test")
    assert r["ok"] is False and "没在跑" in r["error"]
    # 通了
    _reset(monkeypatch, tmp_path, port_open=True)
    monkeypatch.setattr(vm.llmmod if hasattr(vm, "llmmod") else __import__("vision_service.llm", fromlist=["x"]), "ping",
                        lambda llm, **kw: {"ok": True, "reply": "OK", "error": None})
    r = models.act("vllm", "test")
    assert r["ok"] is True and "OK" in r["detail"]


def test_下载进度_按目录体积和总大小算(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path, weights=False)
    d = tmp_path / f"r{_n[0]}" / "M-AWQ"
    d.mkdir()
    monkeypatch.setattr(vm, "_downloading", True)
    vm._dl.update({"total": 10_000_000, "started": vm.time.monotonic() - 5, "samples": []})
    (d / "a.safetensors").write_bytes(b"0" * 2_000_000)
    p1 = vm.download_progress()
    assert p1["pct"] == 20.0 and p1["done_mb"] == 2.0 and p1["total_mb"] == 10.0
    vm._dl["samples"] = [(vm.time.monotonic() - 2, 0)]
    p2 = vm.download_progress()
    assert p2["speed_mbps"] > 0 and p2["eta_s"] is not None
    row = next(m for m in models.list_models() if m["key"] == "vllm")
    assert row["loading"] is True and "%" in row["note"] and row["progress"]["pct"] == 20.0
    # 总大小拿不到：只报已下多少
    vm._dl["total"] = 0
    p3 = vm.download_progress()
    assert p3["pct"] is None and p3["done_mb"] == 2.0
    monkeypatch.setattr(vm, "_downloading", False)
    assert vm.download_progress() is None


def test_日志_只看这次启动_挑出报错行_进程退出有说明(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    log = tmp_path / f"r{_n[0]}" / "vllm.log"
    log.write_text("===== 1 启动：x\nold ERROR boom\n===== 2 启动：y\nINFO loading\n"
                   "(EngineCore pid=1) ERROR 09-18 17:10:26 [core.py:1374]   File \"/x/y.py\", line 1, in f\n"
                   "(EngineCore pid=1) ERROR 09-18 17:10:26 [core.py:1374]     ^^^^^^^\n"
                   "(EngineCore pid=1) ERROR 09-18 17:10:26 [core.py:1374] torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GB\n"
                   "(APIServer pid=2) RuntimeError: Engine core initialization failed. See root cause above.\n")
    monkeypatch.setattr(vm, "LOG_PATH", str(log))
    lines = vm.read_log(100)
    assert lines[0].startswith("===== 2") and "old ERROR" not in "\n".join(lines)
    errs = vm.log_errors()
    assert errs[0] == "[EngineCore] torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GB"   # 根因在前
    assert any("Engine core initialization failed" in e for e in errs) and not any("File" in e for e in errs)
    # 进程起过但死了
    p = _P()
    p.alive = False
    monkeypatch.setattr(vm, "_proc", p)
    st = vm.status()
    assert st["exited"] is True and st["running"] is False
    row = next(m for m in models.list_models() if m["key"] == "vllm")
    assert "退出" in row["error"] and "CUDA out of memory" in row["error"]


def test_权重齐不齐按index核对_缺分片和临时文件都算没齐(monkeypatch, tmp_path):
    import json

    _reset(monkeypatch, tmp_path, weights=False)
    d = tmp_path / f"r{_n[0]}" / "M-AWQ"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    (d / "model-00002-of-00002.safetensors").write_bytes(b"0")
    assert vm.weights_ready() is False and vm.missing_weight_files() == ["model-00001-of-00002.safetensors"]
    (d / "model-00001-of-00002.safetensors").write_bytes(b"0")
    assert vm.weights_ready() is True
    (d / "model-00001-of-00002.safetensors.incomplete").write_bytes(b"0")
    assert vm.weights_ready() is False
    (d / "model-00001-of-00002.safetensors.incomplete").unlink()
    st = vm.status()
    assert st["weights_ready"] is True and st["missing_files"] == []


def test_启动进度_按日志里程碑估(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    log = tmp_path / f"r{_n[0]}" / "vllm.log"
    monkeypatch.setattr(vm, "LOG_PATH", str(log))
    monkeypatch.setattr(vm, "_proc", _P())
    monkeypatch.setattr(vm, "_started_at", vm.time.time() - 30)
    log.write_text("===== 1 启动：x\nINFO Loading safetensors checkpoint shards:  50% Completed | 1/2\n")
    sp = vm.startup_progress()
    assert 20 <= sp["pct"] <= 25 and "50%" in sp["stage"] and sp["elapsed_s"] >= 29
    log.write_text(log.read_text() + "INFO Model loading took 6.67 GiB\nINFO Capturing CUDA graphs\n")
    assert vm.startup_progress()["pct"] == 75
    monkeypatch.setattr(vm, "_port_open", lambda: True)
    monkeypatch.setattr(vm, "health", lambda: {"ok": True})
    assert vm.startup_progress()["pct"] == 100
    monkeypatch.setattr(vm, "_proc", None)
    assert vm.startup_progress() is None


def test_没有系统CUDA时用pip装的nvcc(monkeypatch, tmp_path):
    fake = tmp_path / "sp" / "nvidia" / "cuda_nvcc"
    (fake / "bin").mkdir(parents=True)
    (fake / "bin" / "nvcc").write_text("")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(vm.os.path, "isfile", lambda p: str(p).startswith(str(tmp_path)) and __import__("os").path.exists(p))
    import site
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(tmp_path / "sp")])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(tmp_path / "nowhere"))
    assert vm._cuda_home() == str(fake)
    env = vm.launch_env()
    assert env["CUDA_HOME"] == str(fake) and env["PATH"].startswith(str(fake / "bin")) and env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    # 人设了 CUDA_HOME 且真有 nvcc 就用人的
    real = tmp_path / "cuda"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "nvcc").write_text("")
    monkeypatch.setenv("CUDA_HOME", str(real))
    assert vm._cuda_home() == str(real)


_REAL_INSTALLED = vm.installed


class _R:
    def __init__(self, code=0, out="", err=""):
        self.returncode, self.stdout, self.stderr = code, out, err


def _docker(monkeypatch, tmp_path, *, image=True, container=None, daemon=True):
    """桩掉 docker 命令：inspect / run / rm / logs。container=None 不存在，否则 (running, exit_code)。"""
    _reset(monkeypatch, tmp_path)
    monkeypatch.setattr(vm.config, "VLLM_BACKEND", "docker")
    monkeypatch.setattr(vm.config, "VLLM_IMAGE", "vllm/vllm-openai:test")
    monkeypatch.setattr(vm, "installed", _REAL_INSTALLED)      # _reset 桩掉了它，docker 这条路要真算
    monkeypatch.setattr(vm, "_docker_cache", None)
    monkeypatch.setattr(vm.shutil, "which", lambda name: "/usr/bin/docker")
    calls = []
    state = {"container": container}

    def run(cmd, timeout=30):
        calls.append(cmd)
        sub = cmd[1:3]
        if sub[0] == "info":
            return _R(0 if daemon else 1)
        if sub == ["image", "inspect"]:
            return _R(0 if image else 1)
        if sub[0] == "inspect":
            c = state["container"]
            return _R(0, f"{'true' if c[0] else 'false'} {c[1]} 2026-09-18T00:00:00Z") if c else _R(1, "", "No such object")
        if sub[0] == "run":
            state["container"] = (True, 0)
            return _R(0, "abc123")
        if sub[0] == "rm":
            state["container"] = None
            return _R(0)
        if sub[0] == "logs":
            return _R(0, "INFO Loading safetensors checkpoint shards:  50% Completed | 1/2\nERROR x\n")
        return _R(1, "", "unknown")

    monkeypatch.setattr(vm, "_run", run)
    return calls, state


def test_docker后端_起停_日志_状态(monkeypatch, tmp_path):
    calls, state = _docker(monkeypatch, tmp_path)
    assert vm.use_docker() and vm.installed() is True
    r = vm.start()
    assert r["ok"] is True, r
    run_cmd = next(c for c in calls if c[1] == "run")
    assert "--gpus" in run_cmd and f"{vm.config.VLLM_PORT}:8000" in run_cmd and "/models/M-AWQ" in run_cmd
    assert "--served-model-name" in run_cmd and "Org/M-AWQ" in run_cmd and "vllm/vllm-openai:test" in run_cmd
    st = vm.status()
    assert st["backend"] == "docker" and st["running"] is True and st["pid"] is None and st["exited"] is False
    assert "50% Completed" in "\n".join(st["log_tail"])
    assert vm.startup_progress()["pct"] >= 20
    assert vm.start()["note"] == "已经在跑"
    r = vm.stop()
    assert r["ok"] is True and state["container"] is None and vm.status()["running"] is False
    # 容器退出了：状态说明 + 退出码
    state["container"] = (False, 1)
    st = vm.status()
    assert st["exited"] is True and st["exit_code"] == 1
    row = next(m for m in models.list_models() if m["key"] == "vllm")
    assert "容器退出了" in row["error"]
    # 视觉服务退出不停容器
    monkeypatch.setattr(vm, "_docker_stop", lambda: (_ for _ in ()).throw(AssertionError("不该停")))
    vm.shutdown_on_exit()


def test_docker后端_没镜像先拉_没daemon报人话(monkeypatch, tmp_path):
    calls, state = _docker(monkeypatch, tmp_path, image=False)
    started = []
    monkeypatch.setattr(vm.threading, "Thread", lambda **kw: type("T", (), {"start": lambda self: started.append(kw["target"])})())
    r = vm.start()
    assert r["ok"] is False and r.get("pulling") is True and started
    row = next(m for m in models.list_models() if m["key"] == "vllm")
    assert "镜像" in row["note"]
    calls, state = _docker(monkeypatch, tmp_path, daemon=False)
    r = vm.start()
    assert r["ok"] is False and "docker 不可用" in r["error"]
