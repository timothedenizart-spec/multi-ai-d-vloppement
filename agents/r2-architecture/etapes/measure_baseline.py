"""Mesure du pic RSS / temps de l'entrainement normal en un seul processus (avant)."""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def run_case(train_bin, batch, micro, steps=3):
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "ref_train.py"),
                             "--train-bin", train_bin, "--steps", str(steps),
                             "--batch", str(batch), "--micro", str(micro)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    # wait4 deja fait par communicate; ru_maxrss du processus fils via RUSAGE_CHILDREN
    import resource
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"batch": batch, "micro": micro, "steps": steps,
            "returncode": proc.returncode,
            "wall_s": time.time() - t0,
            "child_peak_rss_children_cumul": ru.ru_maxrss * 1024,
            "stdout": out.decode()[-1500:], "stderr": err.decode()[-1000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.runs_dir, exist_ok=True)
    res = {}
    # pic par processus fils individuel : on lance chaque cas dans un sous-processus
    # separateur qui renvoie ru_maxrss de l'enfant.
    wrapper = (
        "import json,resource,subprocess,sys,time\n"
        "t0=time.time()\n"
        "p=subprocess.Popen(sys.argv[1:])\n"
        "p.wait()\n"
        "ru=resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "print(json.dumps({'rc':p.returncode,'wall_s':time.time()-t0,"
        "'peak_rss_bytes':ru.ru_maxrss*1024}))\n"
    )
    for batch, micro, tag in ((64, 64, "ref_full_bs64"),
                              (64, 16, "ref_accum_bs64_micro16")):
        cmd = [sys.executable, "-c", wrapper,
               sys.executable, os.path.join(ROOT, "ref_train.py"),
               "--train-bin", a.train_bin, "--steps", str(a.steps),
               "--batch", str(batch), "--micro", str(micro)]
        out = subprocess.check_output(cmd, cwd=ROOT).decode().strip().splitlines()[-1]
        res[tag] = json.loads(out)
        res[tag].update({"batch": batch, "micro": micro, "steps": a.steps})
    with open(os.path.join(a.runs_dir, "baseline.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
