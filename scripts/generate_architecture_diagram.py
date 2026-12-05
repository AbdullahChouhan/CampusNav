"""Generate the end-to-end CampusNav MLOps Architecture Diagram PNG."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def box(ax, x, y, w, h, title, subtitle, fc, ec, title_color="#0f172a"):
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        linewidth=1.8,
        edgecolor=ec,
        facecolor=fc,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.6,
        color="#334155",
        zorder=4,
    )


def arrow(ax, x1, y1, x2, y2, label="", color="#334155", rad=0.0, ls="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.7,head_width=0.4",
            color=color,
            lw=1.8,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my + (2.0 if rad == 0 else -2.8),
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none", alpha=0.85),
            zorder=6,
        )


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 7.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(
        50,
        59.2,
        "CampusNav — End-to-End MLOps System Architecture (Phase 1 + Phase 2)",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
    )

    # Layer bands
    bands = [
        (2, 39, 96, 17, "DATA, TRAINING & EXPERIMENT TRACKING (PHASE 1)", "#f8fafc", "#cbd5e1"),
        (2, 20, 96, 16, "CI/CD, CONTAINERIZATION & CLOUD SERVING (PHASE 2)", "#eff6ff", "#93c5fd"),
        (2, 2, 96, 15, "OBSERVABILITY, DRIFT DETECTION & RETRAINING LOOP", "#fefce8", "#fcd34d"),
    ]
    for x, y, w, h, lbl, fc, ec in bands:
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.3,rounding_size=1.2",
                linewidth=1.3,
                edgecolor=ec,
                facecolor=fc,
                zorder=1,
            )
        )
        ax.text(x + 1.5, y + h - 1.6, lbl, ha="left", va="center", fontsize=8.2, fontweight="bold", color="#475569", zorder=2)

    # Row 1: Phase 1
    box(ax, 4.5, 42, 18.5, 10.5, "DVC + S3 Storage", "Raw F-Block Videos\n(DagsHub / HF S3)", "#e0f2fe", "#0284c7")
    box(ax, 27.5, 42, 20, 10.5, "Data Pipeline (DVC)", "Face Blur + 224x224\nValidate + Hybrid Split", "#e0e7ff", "#4f46e5")
    box(ax, 52, 42, 19.5, 10.5, "Training & ONNX", "HOG+SVM & ResNet-18\nExport ONNX + Ref Stats", "#ede9fe", "#7c3aed")
    box(ax, 76, 42, 20, 10.5, "DagsHub MLflow", "Metrics, Confusion Plots\nModel Registry (@staging)", "#dcfce7", "#16a34a")

    arrow(ax, 23.3, 47.2, 27.2, 47.2, "dvc pull")
    arrow(ax, 47.8, 47.2, 51.7, 47.2, "dvc repro")
    arrow(ax, 71.8, 47.2, 75.7, 47.2, "log / reg")

    # Row 2: Phase 2
    box(ax, 4.5, 22.5, 19, 10.5, "GitHub Repo", "Code, dvc.yaml, Tests\nFloor Graph Configs", "#f1f5f9", "#475569")
    box(ax, 28, 22.5, 20, 10.5, "GitHub Actions CI/CD", "Ruff Lint + Pytest\nDocker Build & Push", "#dbeafe", "#2563eb")
    box(ax, 52.5, 22.5, 18.5, 10.5, "Container Registry", "GHCR Image\n(CPU ONNX ~300 MB)", "#dbeafe", "#1d4ed8")
    box(ax, 75.5, 22.5, 20.5, 10.5, "Azure Container Apps", "FastAPI + Web UI\n/predict /navigate /health", "#dcfce7", "#15803d")

    arrow(ax, 23.8, 27.8, 27.7, 27.8, "push")
    arrow(ax, 48.3, 27.8, 52.2, 27.8, "push img")
    arrow(ax, 71.3, 27.8, 75.2, 27.8, "deploy")
    arrow(ax, 86, 41.7, 86, 33.4, "pull @staging ONNX", color="#15803d")

    # Row 3: Monitoring & Retraining
    box(ax, 75.5, 4.5, 20.5, 9.5, "Prometheus + Grafana", "Scrape /metrics\nLatency, RPM, Errors, PSI", "#fef3c7", "#d97706")
    box(ax, 45, 4.5, 24, 9.5, "Drift & Health Monitor", "JSONL Logs + Class PSI\nConfidence & Brightness Z", "#ffedd5", "#ea580c")
    box(ax, 8, 4.5, 28, 9.5, "Retraining Trigger Hook", "POST /monitoring/trigger-retrain\n-> GitHub Actions retrain.yml", "#fee2e2", "#dc2626")

    arrow(ax, 86, 22.2, 86, 14.4, "/metrics", color="#d97706")
    arrow(ax, 75.2, 9.2, 69.3, 9.2, "PSI / Z", color="#ea580c")
    arrow(ax, 44.7, 9.2, 36.4, 9.2, "drift alert", color="#dc2626")
    # Route retraining feedback arrow cleanly around the left edge so it never crosses boxes
    ax.plot([8.0, 1.0, 1.0, 4.2], [9.2, 9.2, 47.2, 47.2], color="#dc2626", lw=2.0, ls="--", zorder=5)
    ax.annotate(
        "",
        xy=(4.5, 47.2),
        xytext=(3.2, 47.2),
        arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.4", color="#dc2626", lw=2.0),
        zorder=6,
    )
    ax.text(
        1.0,
        37.5,
        "retrain.yml\n(dvc repro)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#dc2626",
        rotation=90,
        bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="#fecaca"),
        zorder=6,
    )

    out_path = Path("reports/figures/architecture_diagram.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram -> {out_path}")


if __name__ == "__main__":
    main()
