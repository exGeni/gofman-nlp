# Colab heartbeat cell: keeps the kernel busy so the VM is not reclaimed, runs any
# /content/go.sh dropped by an upload (then renames it), and writes /content/status.txt.
import os, subprocess, time
for i in range(6 * 180):
    if os.path.exists("/content/go.sh"):
        os.rename("/content/go.sh", f"/content/go_{i}.sh")
        subprocess.Popen(f"nohup bash /content/go_{i}.sh > /content/go_{i}.log 2>&1 &", shell=True)
    st = subprocess.run(
        "date; for f in /content/go_*.log /content/asr.log /content/q.log /content/spk.log; do [ -f $f ] && { echo == $f; tail -n 6 $f; }; done;"
        " echo == out; for d in /content/out/*/; do echo $d $(ls $d | wc -l); done; ls /content/audio 2>/dev/null | wc -l;"
        " nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
        shell=True, capture_output=True, text=True).stdout
    with open("/content/status.tmp", "w") as f:
        f.write(st)
    os.replace("/content/status.tmp", "/content/status.txt")
    print("hb", i, flush=True)
    time.sleep(20)
