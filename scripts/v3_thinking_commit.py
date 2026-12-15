"""把锁内 v3 正式 run 的请求记录提交到 outputs/ (medias 盘只用于运行期临时文件)。"""
import glob, os, shutil, sys, time
RUNS = "/data/zhuldz/v3_runs"
DEST = "/data/zhuldz/lunwen/outputs/overnight_thinking_20261215/committed"
os.makedirs(DEST, exist_ok=True)
def copy_tree(src, dst):
    for dirpath, _, files in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        for f in files:
            s = os.path.join(dirpath, f); d = os.path.join(dst, rel, f)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
for arm in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
    src = os.path.join(RUNS, arm)
    if not os.path.isdir(src):
        continue
    dst = os.path.join(DEST, arm)
    copy_tree(src, dst)
    print("committed", arm, sum(len(fs) for _, _, fs in os.walk(src)), "files")
stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
open(os.path.join(DEST, "last_commit.txt"), "w").write(stamp + "\n")
print("done", stamp)
