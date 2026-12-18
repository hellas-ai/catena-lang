"""Persistent binary-buffer transport to the native runtime."""
import json
from pathlib import Path
import subprocess

class Session:
    def __init__(self, catena, module, device, cache):
        self.process = subprocess.Popen(
            [catena, "runtime", "session", str(module), "--device", str(device),
             "--cache-dir", str(Path(cache).resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            self.ready = self.read()
            if not self.ready.get("ready"):
                raise RuntimeError(f"runtime did not start: {self.ready}")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"runtime session exited ({self.process.poll()}); see runtime log")
        return json.loads(line)

    def request(self, **request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        response = self.read()
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "runtime request failed"))
        return response

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            code = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                code = self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                code = self.process.wait()
        self.process.stdout.close()
        return code


