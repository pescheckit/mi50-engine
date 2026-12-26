"""Take a card from its serving container for a test and give it back; run test servers with its exact setup.
Used by ab.py and load.py."""
import json, subprocess, sys, time, urllib.request

STATUS_URL = "http://127.0.0.1:5001/status"


def sh(*cmd, check=True):
    return subprocess.run(cmd, check=check, capture_output=True, text=True).stdout.strip()


def inspect(what, name):
    return json.loads(sh("docker", what, "inspect", name))[0]


# ---------------------------------------------------------------- the card
class Card:
    def __init__(self, n, serving="gpu-{n}", status_url=STATUS_URL, test=None):
        self.n, self.serving = n, serving.replace("{n}", str(n))
        c = inspect("container", self.serving)
        self.image = c["Config"]["Image"]
        base = set(inspect("image", self.image)["Config"]["Env"] or [])
        self.env = dict(e.split("=", 1) for e in c["Config"]["Env"] if e not in base)   # what the deployment set
        h = c["HostConfig"]
        self.args = [f"--device={d['PathOnHost']}:{d['PathInContainer']}" for d in h.get("Devices") or []]
        self.args += [f"--security-opt={s}" for s in h.get("SecurityOpt") or []]
        self.args += [f"--ulimit={u['Name']}={u['Soft']}:{u['Hard']}" for u in h.get("Ulimits") or []]
        self.args += [f"--group-add={g}" for g in h.get("GroupAdd") or []]
        self.args += [f"--volume={m['Source']}:{m['Destination']}" + ("" if m["RW"] else ":ro") for m in c["Mounts"] if m["Type"] == "bind"]
        self.args += [f"--shm-size={h['ShmSize']}"] if h.get("ShmSize") else []
        self.net = h["NetworkMode"]
        self.test = test or f"ab-card{n}"; self.status_url = status_url

    def busy(self):
        try:
            st = json.load(urllib.request.urlopen(self.status_url, timeout=5))
            if any(c["name"] == self.serving and c["busy"] for c in st["cards"]): return True
        except OSError: pass
        try:
            ip = inspect("container", self.serving)["NetworkSettings"]["Networks"][self.net]["IPAddress"]
            return any(s["is_processing"] for s in json.load(urllib.request.urlopen(f"http://{ip}:8080/slots", timeout=5)))
        except (OSError, KeyError, ValueError): return False

    def take(self):
        for i in range(240):   # idle twice, 2 s apart: a request the router just sent has shown up by then
            if not self.busy() and (time.sleep(2) or not self.busy()): break
            if i % 12 == 0: print(f"card {self.n}: {self.serving} is answering a request, waiting", flush=True)
            time.sleep(5)
        else: sys.exit(f"{self.serving} stayed busy for 20 minutes")
        sh("docker", "stop", self.serving)
        print(f"card {self.n}: {self.serving} stopped", flush=True)

    def give(self):
        sh("docker", "rm", "-f", self.test, check=False)
        sh("docker", "start", self.serving)
        print(f"card {self.n}: {self.serving} started again: " + ("healthy" if self.wait(self.serving) else "NOT HEALTHY"), flush=True)

    def url(self, name):
        return f"http://{inspect('container', name)['NetworkSettings']['Networks'][self.net]['IPAddress']}:8080"

    def wait(self, name, limit=900):
        t = time.time()
        while time.time() - t < limit:
            if not inspect("container", name)["State"]["Running"]: return False
            try:
                if urllib.request.urlopen(self.url(name) + "/health", timeout=3).status == 200: return True
            except OSError: pass
            time.sleep(3)
        return False

    def start(self, image, env):
        sh("docker", "rm", "-f", self.test, check=False)
        e = dict(self.env, ROCR_VISIBLE_DEVICES=str(self.n)); e.update(env)
        envargs = [f"--env={k}={v}" for k, v in e.items() if v != ""]
        sh("docker", "run", "-d", "--name", self.test, f"--network={self.net}", *self.args, *envargs, image)
        return self.wait(self.test)
