"""Synthetic terminal screenshots for the assistant's visual component.

No public dataset of HPC error screenshots exists, so each image is generated: a terminal
session with a few ordinary commands, ending in one of the five situations users send to
support. Themes, font sizes, window sizes, usernames, paths, values and image quality are
randomized so the model has to learn the content, not one fixed layout.

Every image is built from its own seed, so the dataset is identical on every machine.
"""

import random
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CLASSES = ["ssh_error", "sbatch_error", "module_not_found", "squeue_output", "out_of_memory"]
SPLITS = [("train", 0.70), ("val", 0.15), ("test", 0.15)]

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONTS = ["DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"]

# Monospace fonts never used for training, to test the model on fonts it has not seen
UNSEEN_FONT_CANDIDATES = [
    "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/courbd.ttf", "C:/Windows/Fonts/lucon.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


def unseen_fonts():
    """The unseen monospace fonts installed on this machine."""
    return [path for path in UNSEEN_FONT_CANDIDATES if Path(path).exists()]

# Terminal color schemes: background, text, prompt user@host, prompt path
THEMES = [
    {"bg": "#0C0C0C", "fg": "#CCCCCC", "user": "#16C60C", "path": "#3B78FF"},  # Windows Terminal
    {"bg": "#300A24", "fg": "#FFFFFF", "user": "#8AE234", "path": "#729FCF"},  # Ubuntu
    {"bg": "#012456", "fg": "#EEEDF0", "user": "#EEEDF0", "path": "#EEEDF0"},  # PowerShell
    {"bg": "#FFFFFF", "fg": "#1E1E1E", "user": "#008000", "path": "#0000C8"},  # light
    {"bg": "#002B36", "fg": "#93A1A1", "user": "#859900", "path": "#268BD2"},  # Solarized dark
    {"bg": "#000000", "fg": "#33FF33", "user": "#33FF33", "path": "#33FF33"},  # green on black
    {"bg": "#1E1E1E", "fg": "#D4D4D4", "user": "#4EC9B0", "path": "#569CD6"},  # VS Code
    {"bg": "#F5F5DC", "fg": "#333333", "user": "#A0522D", "path": "#4169E1"},  # beige
]

USERS = ["jhuerta", "mlopez", "agarcia", "s1234567", "rperez", "kimj", "dchen", "lsmith", "anaphd", "cruiz"]
HOSTS = ["login01", "login02", "hpc-login1", "cluster-head", "login-a"]
CLUSTER_ADDRESSES = ["login.hpc.edu", "hpc.university.edu", "cluster.hpc.edu", "10.0.3.12"]
LAPTOPS = ["laptop", "DESKTOP-4FQ2K", "MacBook-Pro", "lab-pc07"]
DIRS = ["~", "~/project", "~/thesis/sim", "~/experiments", "/scratch/run01"]
JOB_NAMES = ["train_model", "sim_01", "md_run", "analysis", "bert_ft", "wrf_test", "blast", "cfd_case"]
PARTITIONS = ["compute", "gpu", "short", "long", "debug", "bigmem"]
MODULES = ["python/3.13", "cuda/13.0", "gcc/14.2", "matlab/R2026a", "openmpi/5.1", "tensorflow/2.20", "R/4.5",
           "anaconda3/2026.02"]
PROGRAMS = ["python3.13", "matlab", "nvcc", "Rscript", "mpirun", "conda"]
SCRIPTS = ["job.sh", "run.slurm", "train.sbatch", "submit.sh"]


# --- Session text -----------------------------------------------------------------------------
# A line is a list of (text, color role) segments; roles are the keys of a theme.

def plain(text):
    return [(text, "fg")]


class Session:
    """Random identity for one screenshot: who is typing, where, and with which prompt style."""

    def __init__(self, rng, local=False):
        self.rng = rng
        self.user = rng.choice(USERS)
        self.host = rng.choice(LAPTOPS) if local else rng.choice(HOSTS)
        self.dir = "~" if local else rng.choice(DIRS)
        self.local = local
        self.style = rng.choice(["powershell", "cmd", "linux", "mac"] if local else ["rhel", "ubuntu"])

    def prompt(self):
        u, h, d = self.user, self.host, self.dir
        if self.style == "powershell":
            return plain(f"PS C:\\Users\\{u}> ")
        if self.style == "cmd":
            return plain(f"C:\\Users\\{u}>")
        if self.style == "mac":
            return [(f"{u}@{h}", "user"), (f" {d} % ", "fg")]
        if self.style == "rhel":
            return [("[", "fg"), (f"{u}@{h}", "user"), (f" {d.split('/')[-1]}]$ ", "fg")]
        return [(f"{u}@{h}", "user"), (":", "fg"), (d, "path"), ("$ ", "fg")]

    def command(self, cmd):
        return self.prompt() + [(cmd, "fg")]

    def home(self):
        if self.style in ("powershell", "cmd"):
            return f"C:\\Users\\{self.user}"
        return f"/Users/{self.user}" if self.style == "mac" else f"/home/{self.user}"

    def job_id(self):
        return self.rng.randint(1_000_000, 9_999_999)


def context_lines(s):
    """A few ordinary commands typed before the interesting part."""
    rng = s.rng
    options = {
        "ls": lambda: [s.command("ls"),
                       plain("  ".join(rng.sample(["data", "results", "job.sh", "train.py", "README.md", "logs",
                                                   "config.yaml", "slurm-1234.out", "notebooks", "env"], 5)))],
        "pwd": lambda: [s.command("pwd"), plain(s.home())],
        "cd": lambda: [s.command(f"cd {rng.choice(DIRS)}")],
        "clear_ish": lambda: [s.prompt()],
    }
    if not s.local:
        options.update({
            "cat_job": lambda: [s.command(f"cat {rng.choice(SCRIPTS)}"), plain("#!/bin/bash"),
                                plain(f"#SBATCH --job-name={rng.choice(JOB_NAMES)}"),
                                plain(f"#SBATCH --partition={rng.choice(PARTITIONS)}"),
                                plain(f"#SBATCH --time={rng.randint(1, 48)}:00:00"),
                                plain(f"#SBATCH --mem={rng.choice([4, 8, 16, 32, 64])}G"),
                                plain(f"module load {rng.choice(MODULES)}"), plain("python train.py")],
            "module_list": lambda: [s.command("module list"), plain("Currently Loaded Modules:"),
                                    plain(f"  1) {rng.choice(MODULES)}   2) {rng.choice(MODULES)}")],
            "git": lambda: [s.command("git pull"), plain("Already up to date.")],
        })
    lines = []
    for name in rng.sample(list(options), rng.randint(0, min(3, len(options)))):
        lines += options[name]()
    return lines


def ssh_error(rng):
    from_cluster = rng.random() < 0.3
    s = Session(rng, local=not from_cluster)
    if from_cluster:
        node = f"node{rng.randint(1, 120):03d}"
        return s, [s.command(f"ssh {node}"),
                   plain(rng.choice([f"Access denied by pam_slurm_adopt: you have no active jobs on this node",
                                     f"ssh: connect to host {node} port 22: Connection refused"])),
                   plain(f"Connection closed by {rng.choice(['10.1.0.', '172.16.4.'])}{rng.randint(2, 250)} port 22")]
    address = rng.choice(CLUSTER_ADDRESSES)
    lines = [s.command(f"ssh {s.user}@{address}")]
    kind = rng.choice(["refused", "timeout", "denied", "resolve", "hostkey"])
    if kind == "refused":
        lines.append(plain(f"ssh: connect to host {address} port 22: Connection refused"))
    elif kind == "timeout":
        lines.append(plain(f"ssh: connect to host {address} port 22: Connection timed out"))
    elif kind == "denied":
        lines += [plain(f"{s.user}@{address}'s password: ")] * rng.randint(1, 3)
        lines.append(plain(f"{s.user}@{address}: Permission denied (publickey,password)."))
    elif kind == "resolve":
        lines.append(plain(f"ssh: Could not resolve hostname {address}: Name or service not known"))
    else:
        lines += [plain("@" * 59),
                  plain("@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @"),
                  plain("@" * 59),
                  plain("IT IS POSSIBLE THAT SOMEONE IS DOING SOMETHING NASTY!"),
                  plain(f"Offending ECDSA key in /home/{s.user}/.ssh/known_hosts:{rng.randint(2, 40)}"),
                  plain("Host key verification failed.")]
    return s, lines


def sbatch_error(rng):
    s = Session(rng)
    reason = rng.choice([
        "Batch job submission failed: Invalid partition name specified",
        "Batch job submission failed: Invalid account or account/partition combination specified",
        "Batch job submission failed: Requested time limit is invalid (missing or exceeds some limit)",
        "Batch job submission failed: Requested node configuration is not available",
        "Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size "
        "and/or time limits)",
        "Memory specification can not be satisfied",
        f"Unable to open file {rng.choice(SCRIPTS)}",
        f"invalid partition specified: {rng.choice(PARTITIONS)}-large",
    ])
    lines = [s.command(f"sbatch {rng.choice(SCRIPTS)}")]
    if rng.random() < 0.3:
        lines.append(plain(f"sbatch: error: --time limit {rng.randint(100, 999)}:00:00 exceeds partition limit"))
    lines.append(plain(f"sbatch: error: {reason}"))
    return s, lines


def module_not_found(rng):
    s = Session(rng)
    module = rng.choice(MODULES)
    kind = rng.choice(["lmod", "tcl", "tcl_old", "command"])
    if kind == "lmod":
        lines = [s.command(f"module load {module}"), plain(""),
                 plain(f'Lmod has detected the following error:  The following module(s) are unknown: "{module}"'),
                 plain(""),
                 plain("Please check the spelling or version number. Also try \"module spider ...\""),
                 plain("It is also possible your cache file is out-of-date; it may help to try:"),
                 plain(f'  $ module --ignore_cache load "{module}"')]
    elif kind == "tcl":
        lines = [s.command(f"module load {module}"), plain(f"ERROR: Unable to locate a modulefile for '{module}'")]
    elif kind == "tcl_old":
        lines = [s.command(f"module load {module}"),
                 plain(f"ModuleCmd_Load.c({rng.randint(100, 300)}):ERROR:105: Unable to locate a modulefile "
                       f"for '{module}'")]
    else:
        program = rng.choice(PROGRAMS)
        lines = [s.command(f"{program} {rng.choice(['train.py', '--version', 'run.m', '-np 4 ./sim'])}"),
                 plain(f"-bash: {program}: command not found")]
    return s, lines


def squeue_output(rng):
    s = Session(rng)
    lines = [s.command(rng.choice([f"squeue -u {s.user}", "squeue --me"])),
             plain(f"{'JOBID':>18} {'PARTITION':>9} {'NAME':>8} {'USER':>8} ST {'TIME':>10} {'NODES':>6} "
                   f"NODELIST(REASON)")]
    first_id = s.job_id()
    for i in range(rng.randint(1, 10)):
        state = rng.choice(["R", "R", "PD", "PD", "CG"])
        if state == "PD":
            elapsed, where = "0:00", rng.choice(["(Priority)", "(Resources)", "(QOSMaxJobsPerUserLimit)",
                                                 "(Dependency)"])
        else:
            elapsed = f"{rng.randint(0, 23)}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
            where = f"node{rng.randint(1, 120):03d}"
        lines.append(plain(f"{first_id + i:>18} {rng.choice(PARTITIONS):>9} {rng.choice(JOB_NAMES)[:8]:>8} "
                           f"{s.user[:8]:>8} {state:>2} {elapsed:>10} {rng.randint(1, 4):>6} {where}"))
    return s, lines


def out_of_memory(rng):
    s = Session(rng)
    job_id = s.job_id()
    kind = rng.choice(["oom_kill", "killed", "numpy", "cuda", "sacct"])
    if kind == "sacct":
        return s, [s.command(f"sacct -j {job_id} --format=JobID,JobName,State,ExitCode,MaxRSS"),
                   plain("JobID           JobName      State ExitCode     MaxRSS"),
                   plain("------------ ---------- ---------- -------- ----------"),
                   plain(f"{job_id:<12} {rng.choice(JOB_NAMES)[:10]:>10} OUT_OF_ME+    0:125"),
                   plain(f"{str(job_id) + '.batch':<12} {'batch':>10} OUT_OF_ME+    0:125 "
                         f"{rng.randint(4, 64) * 1024 * 1024}K")]
    lines = [s.command(f"cat slurm-{job_id}.out")]
    epochs = rng.randint(20, 100)
    lines += [plain(f"Epoch {e}/{epochs} - loss: {rng.uniform(0.1, 2):.4f}") for e in range(1, rng.randint(1, 4))]
    if kind == "numpy":
        lines += [plain("Traceback (most recent call last):"),
                  plain(f'  File "/home/{s.user}/project/train.py", line {rng.randint(20, 200)}, in <module>'),
                  plain("    data = np.zeros((n, n), dtype=np.float64)"),
                  plain(f"numpy.core._exceptions._ArrayMemoryError: Unable to allocate {rng.uniform(20, 300):.1f} "
                        "GiB for an array with shape (100000, 100000) and data type float64")]
    elif kind == "cuda":
        total = rng.choice([15.77, 39.39, 79.15])
        lines += [plain("Traceback (most recent call last):"),
                  plain(f'  File "/home/{s.user}/project/train.py", line {rng.randint(20, 200)}, in <module>'),
                  plain("    outputs = model(inputs)"),
                  plain(f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate {rng.uniform(0.5, 8):.2f} "
                        f"GiB. GPU 0 has a total capacity of {total} GiB of which {rng.uniform(0, 0.5):.2f} GiB "
                        "is free.")]
    elif kind == "killed":
        lines.append(plain(f"/var/spool/slurmd/job{job_id}/slurm_script: line {rng.randint(8, 30)}: "
                           f"{rng.randint(1000, 99999)} Killed                  python train.py"))
    if kind in ("oom_kill", "killed") or rng.random() < 0.4:
        lines.append(plain(f"slurmstepd: error: Detected {rng.randint(1, 3)} oom-kill event(s) in "
                           f"StepId={job_id}.batch. Some of your processes may have been killed by the cgroup "
                           "out-of-memory handler."))
    return s, lines


GENERATORS = {"ssh_error": ssh_error, "sbatch_error": sbatch_error, "module_not_found": module_not_found,
              "squeue_output": squeue_output, "out_of_memory": out_of_memory}


# --- Rendering ---------------------------------------------------------------------------------

def wrap(line, cols):
    """Split a line of segments into rows of at most `cols` characters, like a terminal does."""
    rows, row, used = [], [], 0
    for text, role in line:
        while text:
            take = text[:cols - used]
            row.append((take, role))
            used += len(take)
            text = text[len(take):]
            if used == cols:
                rows.append(row)
                row, used = [], 0
    if row or not rows:
        rows.append(row)
    return rows


def render(lines, rng, fonts=None):
    theme = rng.choice(THEMES)
    font_size = rng.randint(13, 18)
    font = ImageFont.truetype(str(rng.choice(fonts) if fonts else FONT_DIR / rng.choice(FONTS)), font_size)
    width = rng.randint(560, 900)
    height = int(width * rng.uniform(0.5, 0.75))
    char_width = font.getlength("M")
    line_height = int(font_size * rng.uniform(1.2, 1.4))
    padding = rng.randint(6, 16)
    title_height = rng.choice([0, 0, 24, 28])

    img = Image.new("RGB", (width, height), theme["bg"])
    draw = ImageDraw.Draw(img)

    if title_height:
        light_bg = theme["bg"] in ("#FFFFFF", "#F5F5DC")
        draw.rectangle([0, 0, width, title_height], fill="#DDDDDD" if light_bg else "#2D2D2D")
        title_font = ImageFont.truetype(str(FONT_DIR / FONTS[0]), 12)
        draw.text((width // 2 - 60, 6), rng.choice(["Terminal", "Windows PowerShell", "PuTTY", "bash"]),
                  font=title_font, fill="#333333" if light_bg else "#BBBBBB")
        for i, color in enumerate(["#FF5F57", "#FEBC2E", "#28C840"]):
            draw.ellipse([10 + i * 18, 7, 22 + i * 18, 19], fill=color)

    # Wrap long lines and, like a terminal, keep the most recent rows that fit on screen
    cols = max(20, int((width - 2 * padding) // char_width))
    rows = [row for line in lines for row in wrap(line, cols)]
    max_rows = (height - title_height - 2 * padding) // line_height
    y = title_height + padding
    for row in rows[-max_rows:]:
        x = padding
        for text, role in row:
            draw.text((x, y), text, font=font, fill=theme[role])
            x += char_width * len(text)
        y += line_height
    return img


def degrade(img, rng):
    """Imitate how real screenshots get resized and blurred when shared."""
    if rng.random() < 0.5:
        factor = rng.uniform(0.6, 0.9)
        small = img.resize((int(img.width * factor), int(img.height * factor)), Image.BILINEAR)
        img = small.resize(img.size, Image.BILINEAR)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    return img


def make_screenshot(class_name, rng, fonts=None):
    session, lines = GENERATORS[class_name](rng)
    lines = context_lines(session) + lines
    if rng.random() < 0.7:
        lines.append(session.prompt() + ([("█", "fg")] if rng.random() < 0.5 else []))
    return degrade(render(lines, rng, fonts), rng)


def generate_dataset(out_dir="data/images", per_class=250, seed=42):
    """Write per_class JPEG screenshots per class into out_dir/{train,val,test}/{class}/."""
    out_dir = Path(out_dir)
    for class_name in CLASSES:
        for i in range(per_class):
            rng = random.Random(f"{seed}-{class_name}-{i}")
            position, split = i / per_class, None
            cumulative = 0
            for split_name, share in SPLITS:
                cumulative += share
                if position < cumulative:
                    split = split_name
                    break
            path = out_dir / split / class_name / f"{class_name}_{i:04d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            make_screenshot(class_name, rng).save(path, quality=rng.randint(70, 95))
    return out_dir


def generate_test_set(out_dir, fonts, per_class=40, seed=7):
    """Write an extra test set into out_dir/{class}/, rendered with the given font files."""
    out_dir = Path(out_dir)
    for class_name in CLASSES:
        (out_dir / class_name).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            rng = random.Random(f"{seed}-unseen-{class_name}-{i}")
            make_screenshot(class_name, rng, fonts).save(out_dir / class_name / f"{class_name}_{i:04d}.jpg",
                                                          quality=rng.randint(70, 95))
    return out_dir
