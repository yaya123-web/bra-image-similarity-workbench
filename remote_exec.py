import sys
import paramiko

cmd = sys.stdin.read()
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
import os
c.connect(os.environ.get("WORK_SSH_HOST",""), 22, os.environ.get("WORK_SSH_USER",""), os.environ.get("WORK_SSH_PASSWORD",""), timeout=25)
i, o, e = c.exec_command(cmd, timeout=900)
out = o.read().decode("utf-8", "ignore")
err = e.read().decode("utf-8", "ignore")
print(out)
if err.strip():
    print("ERR:", err[:1500], file=sys.stderr)
c.close()
