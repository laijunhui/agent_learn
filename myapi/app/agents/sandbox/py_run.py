"""
Python 代码沙箱 - 多种实现方式

支持的沙箱模式:
1. py-sandbox: 轻量级 Python 代码沙箱
2. subprocess: 使用子进程隔离执行
3. docker: Docker 容器隔离执行 (如可用)
"""

import subprocess
import tempfile
import os
import signal
from abc import ABC, abstractmethod
from typing import Optional
from dataclasses import dataclass


# ======================
# 1. py-sandbox 实现
# ======================
def run_py_sandbox(code: str) -> dict:
    """使用 py-sandbox 执行代码"""
    from py_sandbox.sandbox import run, SandboxError

    try:
        output = run(code)
        return {"success": output.get("success", False), "output": output, "error": None}
    except SandboxError as e:
        return {"success": False, "output": None, "error": str(e)}


# ======================
# 2. Subprocess 实现
# ======================
@dataclass
class SubprocessResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


def run_subprocess(
    code: str,
    timeout: int = 5,
    memory_limit_mb: int = 256
) -> SubprocessResult:
    """使用子进程执行代码，支持超时控制"""

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_file = f.name

    def timeout_handler(signum, frame):
        raise TimeoutError("Execution timed out")

    try:
        # macOS/Linux 使用 signal 实现超时
        if os.name == 'posix':
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)

        result = subprocess.run(
            ['python3', temp_file],
            capture_output=True,
            text=True,
            timeout=timeout + 10
        )

        # 取消 alarm
        if os.name == 'posix':
            signal.alarm(0)

        return SubprocessResult(
            stdout=result.stdout,
            stderr=result.stderr,
            returncode=result.returncode,
            timed_out=False
        )
    except subprocess.TimeoutExpired:
        return SubprocessResult(
            stdout="", stderr="Execution timed out", returncode=-1, timed_out=True
        )
    except TimeoutError:
        return SubprocessResult(
            stdout="", stderr="Execution timed out", returncode=-1, timed_out=True
        )
    finally:
        if os.name == 'posix':
            signal.alarm(0)  # 确保取消 alarm
        os.unlink(temp_file)


# ======================
# 3. Docker 沙箱实现
# ======================
def run_docker(
    code: str,
    image: str = "python:3.11-slim",
    timeout: int = 30,
    memory_limit: str = "256m"
) -> dict:
    """使用 Docker 容器执行代码（隔离最强）"""

    # 检查 docker 是否可用
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode != 0:
            return {"success": False, "output": None, "error": "Docker daemon not running"}
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return {"success": False, "output": None, "error": "Docker not available"}

    # 写入临时文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        temp_file = os.path.abspath(f.name)  # 使用绝对路径

    container_name = f"py_sandbox_{os.getpid()}"

    try:
        cmd = [
            "docker", "run",
            "--rm",
            "--name", container_name,
            "--memory", memory_limit,
            "--memory-swap", memory_limit,
            "--network", "none",
            "--pids-limit", "64",
            "--ulimit", "nproc=64:64",
            "-v", f"{temp_file}:/code.py:ro",
            image,
            "python3", "/code.py"
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout
        )

        return {
            "success": result.returncode == 0,
            "output": {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            },
            "error": result.stderr if result.returncode != 0 else None
        }
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "stop", container_name], capture_output=True)
        return {"success": False, "output": None, "error": "Execution timed out"}
    except Exception as e:
        return {"success": False, "output": None, "error": str(e)}
    finally:
        os.unlink(temp_file)


# ======================
# 统一接口
# ======================
class SandboxRunner:
    """统一的沙箱运行器"""

    def __init__(self, mode: str = "auto"):
        """
        Args:
            mode: "py_sandbox", "subprocess", "docker", 或 "auto" (自动选择)
        """
        self.mode = mode

    def run(self, code: str, **kwargs) -> dict:
        """执行代码"""
        if self.mode == "auto":
            return self._auto_run(code, **kwargs)
        elif self.mode == "py_sandbox":
            return run_py_sandbox(code)
        elif self.mode == "subprocess":
            return run_subprocess(code, **kwargs)
        elif self.mode == "docker":
            return run_docker(code, **kwargs)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _auto_run(self, code: str, **kwargs) -> dict:
        """自动选择可用方案"""
        # 优先使用 py-sandbox
        try:
            result = run_py_sandbox(code)
            if result["success"]:
                return result
        except Exception:
            pass

        # 降级到 subprocess
        return run_subprocess(code, **kwargs)


# ======================
# 测试代码
# ======================
if __name__ == "__main__":
    code = '''
print("Hello from sandbox!")
result = 10 * 20
print("计算结果:", result)
'''

    print("=" * 50)
    print("1. py-sandbox 模式:")
    print("=" * 50)
    result = run_py_sandbox(code)
    print(f"Success: {result['success']}")
    print(f"Output: {result['output']}")

    print("\n" + "=" * 50)
    print("2. subprocess 模式:")
    print("=" * 50)
    result = run_subprocess(code, timeout=5)
    print(f"Return code: {result.returncode}")
    print(f"Timed out: {result.timed_out}")
    print(f"Stdout:\n{result.stdout}")
    print(f"Stderr:\n{result.stderr}")

    print("\n" + "=" * 50)
    print("3. docker 模式:")
    print("=" * 50)
    result = run_docker(code)
    print(f"Success: {result['success']}")
    if result['output']:
        print(f"Stdout:\n{result['output']['stdout']}")
        print(f"Stderr:\n{result['output']['stderr']}")
    if result['error']:
        print(f"Error: {result['error']}")

    print("\n" + "=" * 50)
    print("4. 自动选择模式 (SandboxRunner):")
    print("=" * 50)
    runner = SandboxRunner(mode="auto")
    result = runner.run(code)
    print(f"Result: {result}")
