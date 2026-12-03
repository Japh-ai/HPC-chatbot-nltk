"""Draws the final architecture and the agent coordination flow into docs/figures/.

Usage: python scripts/draw_diagrams.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIGURES = Path(__file__).resolve().parent.parent / "docs" / "figures"
COLORS = {  # fill, border, text
    "user": ("#DBEAFE", "#2563EB", "#1E3A8A"),
    "cloud": ("#EDE9FE", "#7C3AED", "#4C1D95"),
    "tunnel": ("#FFEDD5", "#EA580C", "#7C2D12"),
    "api": ("#E0F2FE", "#0284C7", "#0C4A6E"),
    "agent": ("#FEF9C3", "#CA8A04", "#713F12"),
    "text": ("#DCFCE7", "#16A34A", "#14532D"),
    "vision": ("#FFE4E6", "#E11D48", "#881337"),
    "data": ("#F1F5F9", "#64748B", "#1E293B"),
}


def setup(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, label, kind, size=10.5, weight="normal"):
    fill, border, color = COLORS[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=fill, edgecolor=border, linewidth=2))
    ax.text(x, y, label, ha="center", va="center", fontsize=size, color=color, weight=weight)


def group(ax, x, y, w, h, label, kind):
    _, border, color = COLORS[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2", facecolor="none",
                                edgecolor=border, linewidth=1.6, linestyle="--"))
    ax.text(x + 0.15, y + h - 0.12, label, ha="left", va="top", fontsize=11.5, color=color, weight="bold")


def arrow(ax, start, end, label="", dashed=False, offset=(0.12, 0), color="#475569", rad=0.0, ha="left"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, linestyle="--" if dashed else "-",
                                connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1], label, fontsize=9,
                color="#334155", ha=ha, va="center", style="italic")


def architecture():
    fig, ax = setup(13, 12)

    box(ax, 6.5, 11.4, 3.6, 0.65, "User (web browser)", "user", 11.5, "bold")

    group(ax, 0.4, 8.75, 12.2, 2.0, "Streamlit Community Cloud", "cloud")
    box(ax, 4.2, 9.6, 6.6, 1.05, "Web interface (app/streamlit_app.py)\nchat · screenshot upload and samples · "
                                 "decision details\nsupport ticket card · monitoring panel", "cloud", 10)
    box(ax, 10.1, 9.6, 4.2, 1.05, "Local mode (fallback)\nruns the agent in the cloud\nif the API is offline",
        "cloud", 10)

    box(ax, 6.5, 7.75, 5.4, 0.75, "Cloudflare Tunnel\nhttps://...trycloudflare.com (HTTPS)", "tunnel", 10.5)

    group(ax, 0.4, 0.3, 12.2, 6.6, "Laptop with GPU (local server)", "api")
    box(ax, 6.5, 6.05, 9.6, 1.05, "REST API (Flask, api/app.py)\n/api/health · /api/chat · /api/predict/text · "
                                  "/api/predict/image · /api/metrics\nvalidation · API key · error handling · "
                                  "logging · metrics", "api", 10)

    box(ax, 6.5, 4.45, 9.6, 1.05, "Intelligent agent, hybrid (src/agent.py)\ndeliberative layer: conversation state, "
                                  "decides ANSWER / ASK_CLARIFICATION / ESCALATE / CLOSE\nreactive layer: confidence "
                                  "rules of the classifiers (src/assistant.py)", "agent", 10)

    box(ax, 3.3, 2.55, 5.4, 1.1, "Chatbot / NLP module\nNLTK preprocessing → TF-IDF\n"
                                 "SVM intent classifier (13 intents)", "text", 10)
    box(ax, 9.7, 2.55, 5.4, 1.1, "Computer vision module\nEfficientNet-B0 (transfer learning)\n"
                                 "5 screenshot classes", "vision", 10)
    box(ax, 6.5, 0.95, 5.0, 0.75, "Knowledge base: data/intents.json\nmodels/ (trained weights)", "data", 10)

    box(ax, 1.6, 7.75, 2.2, 0.75, "GitHub\nsource code", "data", 10)

    arrow(ax, (6.5, 11.07), (6.5, 10.13), "HTTPS", offset=(0.12, 0))
    arrow(ax, (4.4, 9.07), (5.4, 8.13), "POST /api/chat\n+ X-API-Key", offset=(-0.6, 0.05), ha="right")
    arrow(ax, (6.5, 7.37), (6.5, 6.58), "forwards to localhost:5000", offset=(0.15, 0.2))
    arrow(ax, (6.5, 5.52), (6.5, 4.98))
    arrow(ax, (5.0, 3.92), (3.6, 3.11), "text", offset=(-0.75, 0.1))
    arrow(ax, (8.0, 3.92), (9.4, 3.11), "screenshot", offset=(0.12, 0.1))
    arrow(ax, (3.3, 2.0), (5.2, 1.33), dashed=True)
    arrow(ax, (9.7, 2.0), (7.8, 1.33), dashed=True)
    arrow(ax, (6.2, 8.13), (5.2, 9.07), "JSON reply", offset=(0.55, 0.05))
    arrow(ax, (7.5, 9.6), (8.0, 9.6))
    arrow(ax, (1.6, 8.13), (2.0, 9.07), "deploys", dashed=True, offset=(-1.0, 0.05))

    plt.savefig(FIGURES / "architecture_final.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def agent_flow():
    fig, ax = setup(13, 11.5)

    box(ax, 6.5, 11.0, 4.6, 0.6, "User message: text and/or screenshot", "user", 11, "bold")
    box(ax, 6.5, 9.95, 7.6, 0.85, "1. PERCEIVE (reactive layer)\nSVM classifies the text · CNN classifies the "
                                  "screenshot\nconfidence rules propose an answer", "agent", 9.5)
    box(ax, 6.5, 8.85, 4.2, 0.65, "2. DELIBERATE: conversation state\nproblem · attempts · misunderstood",
        "agent", 9.5)

    rules = [
        ("Asks for a person?\n(human, admin, ticket)", "ESCALATE", "vision"),
        ("Confirms it's solved?\n(yes, it worked)", "ANSWER: glad it's solved\nclear the problem", "text"),
        ("Says it didn't work?\n(no, still failing)", "attempts < 2: another solution\nattempts = 2: ESCALATE",
         "tunnel"),
        ("Not understood?\n(low confidence)", "1st time: ASK_CLARIFICATION\n2nd time: ESCALATE", "tunnel"),
        ("Says goodbye?", "CLOSE", "data"),
        ("Cluster problem?", "ANSWER with the solution\n+ \"Did that solve your problem?\"", "text"),
        ("Otherwise", "ANSWER (greeting, thanks,\nout of scope)", "text"),
    ]
    top, step = 7.85, 0.95
    for i, (condition, action, kind) in enumerate(rules):
        y = top - i * step
        box(ax, 3.5, y, 4.4, 0.72, condition, "data", 9.5)
        box(ax, 9.3, y, 5.0, 0.72, action, kind, 9.5)
        arrow(ax, (5.72, y), (6.78, y), "yes" if i < len(rules) - 1 else "", offset=(-0.15, 0.13))
        if i < len(rules) - 1:
            arrow(ax, (3.5, y - 0.36), (3.5, y - step + 0.36), "no", offset=(0.1, 0))

    box(ax, 6.5, 0.75, 7.6, 0.85, "3. ACT: send the reply, update the state; on ESCALATE create a support ticket\n"
                                  "(problem, attempts, last intents; screenshots are not stored)", "agent", 10)

    arrow(ax, (6.5, 10.7), (6.5, 10.38))
    arrow(ax, (6.5, 9.52), (6.5, 9.18))
    arrow(ax, (5.0, 8.52), (3.9, 8.21))
    for i in range(len(rules)):
        y = top - i * step
        ax.plot([11.8, 12.4], [y, y], color="#94A3B8", lw=1.2)
    ax.plot([12.4, 12.4], [top, 0.75], color="#94A3B8", lw=1.2)
    arrow(ax, (12.4, 0.75), (10.32, 0.75), color="#94A3B8")

    plt.savefig(FIGURES / "agent_flow.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    architecture()
    agent_flow()
    print("Wrote", FIGURES / "architecture_final.png", "and", FIGURES / "agent_flow.png")
