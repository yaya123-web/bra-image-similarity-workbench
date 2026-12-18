import time, paramiko
c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
import os
c.connect(os.environ.get("WORK_SSH_HOST",""), 22, os.environ.get("WORK_SSH_USER",""), os.environ.get("WORK_SSH_PASSWORD",""), timeout=25)
sftp = c.open_sftp()
rem = "/home/ecs-user/work/finetuned_gpu_best.pt"
loc = "finetuned_gpu_best.pt"
st = sftp.stat(rem); print("size", st.st_size, flush=True)
t0 = time.time()
last = [0]
def cb(done, total):
    if done - last[0] > 200*1024*1024 or done == total:
        last[0] = done
        print(f"  {done/1e6:.0f}/{total/1e6:.0f}MB {(time.time()-t0):.0f}s", flush=True)
sftp.get(rem, loc, callback=cb)
print("done", time.time()-t0, flush=True)
c.close()
