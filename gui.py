import csv
import os
import subprocess
import threading
import time
import traceback
from pathlib import Path

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None
import matplotlib
matplotlib.use("TkAgg")
import numpy as np
import torch
import tkinter as tk
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from tkinter import messagebox, scrolledtext, ttk

from utils import load_model as project_load_model


APP_DIR = Path(__file__).resolve().parent
RESULT_DIR = APP_DIR / "result"
MODEL_PATHS = {
    20: APP_DIR / "pretrained" / "tsp_20",
    50: APP_DIR / "pretrained" / "tsp_50",
    100: APP_DIR / "pretrained" / "tsp_100",
}
MODEL_CACHE = {}

BG = "#14181d"
PANEL_BG = "#171d24"
CARD_BG = "#1f2732"
CARD_ALT_BG = "#151b23"
TEXT = "#e7edf4"
MUTED = "#8c98a7"
ACCENT = "#62d0ff"
ACCENT_SOFT = "#173548"
ACCENT_2 = "#ff6b6b"
NODE_COLOR = "#4ade80"
CURRENT_NODE_COLOR = "#fde047"
GRID = "#344254"
BORDER = "#2c3745"
SUCCESS = "#22c55e"
BEST = "#fbbf24"


def ensure_result_dir():
    RESULT_DIR.mkdir(exist_ok=True)
    return RESULT_DIR


def load_model(num_nodes):
    if num_nodes not in MODEL_PATHS:
        raise ValueError(f"Unsupported node count: {num_nodes}")

    cached = MODEL_CACHE.get(num_nodes)
    if cached is not None:
        return cached

    model_path = MODEL_PATHS[num_nodes]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, args = project_load_model(str(model_path))
    model = model.to(device)
    model.set_decode_type("greedy")

    model_info = {
        "model": model,
        "args": args,
        "device": device,
        "model_name": str(model_path / "epoch-99.pt"),
    }
    MODEL_CACHE[num_nodes] = model_info
    return model_info


def generate_data(num_nodes, randomize=True):
    if randomize:
        rng = np.random.default_rng()
    else:
        rng = np.random.default_rng(1234 + num_nodes)
    return rng.random((num_nodes, 2), dtype=np.float32)


def tour_length(points, tour):
    closed_tour = np.append(tour, tour[0])
    ordered = points[closed_tour]
    return float(np.linalg.norm(np.diff(ordered, axis=0), axis=1).sum())


def cumulative_distances(points, tour):
    closed_tour = np.append(tour, tour[0])
    ordered = points[closed_tour]
    cumdist = [0.0]
    running = 0.0
    for idx in range(1, len(ordered)):
        running += float(np.linalg.norm(ordered[idx] - ordered[idx - 1]))
        cumdist.append(running)
    return np.asarray(cumdist, dtype=float)


def random_baseline(points):
    start = time.perf_counter()
    tour = np.arange(len(points), dtype=int)
    np.random.default_rng().shuffle(tour)
    length = tour_length(points, tour)
    runtime_ms = (time.perf_counter() - start) * 1000.0
    return tour, length, runtime_ms


def nearest_neighbor(points, start_idx=0):
    start = time.perf_counter()
    num_nodes = len(points)
    remaining = set(range(num_nodes))
    remaining.remove(start_idx)
    tour = [start_idx]
    current = start_idx

    while remaining:
        current_point = points[current]
        next_node = min(
            remaining,
            key=lambda candidate: float(np.linalg.norm(points[candidate] - current_point)),
        )
        tour.append(next_node)
        remaining.remove(next_node)
        current = next_node

    tour = np.asarray(tour, dtype=int)
    length = tour_length(points, tour)
    runtime_ms = (time.perf_counter() - start) * 1000.0
    return tour, length, runtime_ms


def two_opt(points, initial_tour, max_passes=10):
    start = time.perf_counter()
    best_tour = initial_tour.copy()
    best_length = tour_length(points, best_tour)
    num_nodes = len(best_tour)
    improvement_count = 0

    if num_nodes < 4:
        runtime_ms = (time.perf_counter() - start) * 1000.0
        return best_tour, best_length, runtime_ms, improvement_count

    for _ in range(max_passes):
        improved = False
        for i in range(1, num_nodes - 2):
            for j in range(i + 1, num_nodes - 1):
                a = best_tour[i - 1]
                b = best_tour[i]
                c = best_tour[j]
                d = best_tour[(j + 1) % num_nodes]

                current = np.linalg.norm(points[a] - points[b]) + np.linalg.norm(points[c] - points[d])
                proposed = np.linalg.norm(points[a] - points[c]) + np.linalg.norm(points[b] - points[d])

                if proposed + 1e-12 < current:
                    candidate = best_tour.copy()
                    candidate[i:j + 1] = candidate[i:j + 1][::-1]
                    candidate_length = tour_length(points, candidate)
                    if candidate_length + 1e-12 < best_length:
                        best_tour = candidate
                        best_length = candidate_length
                        improvement_count += 1
                        improved = True
                        break
            if improved:
                break
        if not improved:
            break

    runtime_ms = (time.perf_counter() - start) * 1000.0
    return best_tour, best_length, runtime_ms, improvement_count


def run_inference(num_nodes, randomize=True):
    model_info = load_model(num_nodes)
    model = model_info["model"]
    device = model_info["device"]
    model_name = model_info["model_name"]

    points = generate_data(num_nodes, randomize=randomize)
    input_tensor = torch.from_numpy(points).unsqueeze(0).to(device)

    random_tour, random_distance, random_runtime = random_baseline(points)
    nn_tour, nn_distance, nn_runtime = nearest_neighbor(points)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    attn_start = time.perf_counter()
    with torch.no_grad():
        cost, _, pi = model(input_tensor, return_pi=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    attn_runtime = (time.perf_counter() - attn_start) * 1000.0
    attn_tour = pi[0].detach().cpu().numpy().astype(int)
    attn_distance = tour_length(points, attn_tour)

    opt_tour, opt_distance, opt_runtime, opt_improvement_count = two_opt(points, attn_tour)
    before_2opt_distance = attn_distance
    after_2opt_distance = opt_distance
    raw_improvement_pct = (
        ((before_2opt_distance - after_2opt_distance) / before_2opt_distance) * 100.0
        if before_2opt_distance > 0
        else 0.0
    )
    improvement_pct = max(0.0, raw_improvement_pct)

    distances = {
        "Random": random_distance,
        "Greedy / Nearest Neighbor": nn_distance,
        "Attention Model": attn_distance,
        "Attention + 2-opt": opt_distance,
    }
    runtimes = {
        "Random": random_runtime,
        "Greedy / Nearest Neighbor": nn_runtime,
        "Attention Model": attn_runtime,
        "Attention + 2-opt": attn_runtime + opt_runtime,
    }
    best_label = best_algorithm_label(distances)

    return {
        "points": points,
        "best_tour": opt_tour,
        "before_2opt_tour": attn_tour,
        "after_2opt_tour": opt_tour,
        "attention_tour": attn_tour,
        "random_tour": random_tour,
        "nn_tour": nn_tour,
        "distances": distances,
        "runtimes": runtimes,
        "best_distance": opt_distance,
        "attention_distance": attn_distance,
        "distance_before_2opt": before_2opt_distance,
        "distance_after_2opt": after_2opt_distance,
        "improvement_pct": improvement_pct,
        "two_opt_runtime_ms": opt_runtime,
        "two_opt_improvement_count": opt_improvement_count,
        "best_algorithm": best_label,
        "model_name": model_name,
        "device": str(device),
        "randomize": randomize,
        "num_nodes": num_nodes,
    }


def best_algorithm_label(distances):
    return min(distances, key=distances.get)


def style_axis(ax, grid_axis="both"):
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT, labelsize=10, pad=8)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    ax.grid(True, axis=grid_axis, color=GRID, alpha=0.22, linewidth=0.8)


def _plot_tour_frame(ax, points, tour, frame_index, total_distance, title="Đường đi tốt nhất"):
    style_axis(ax)
    ax.set_title(title, color=TEXT, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")

    closed_tour = np.append(tour, tour[0])
    cumulative = cumulative_distances(points, tour)
    visible_nodes = closed_tour[:frame_index + 1]
    visible_points = points[visible_nodes]
    current_node = closed_tour[min(frame_index, len(closed_tour) - 1)]
    current_distance = cumulative[min(frame_index, len(cumulative) - 1)]

    ax.scatter(points[:, 0], points[:, 1], s=45, c=NODE_COLOR, edgecolors="#0f172a", linewidths=0.6, zorder=2)
    if len(visible_points) > 1:
        ax.plot(visible_points[:, 0], visible_points[:, 1], color=ACCENT_2, linewidth=2.2, zorder=1)
    ax.scatter(
        points[current_node, 0],
        points[current_node, 1],
        s=140,
        c=CURRENT_NODE_COLOR,
        edgecolors="#111827",
        linewidths=1.0,
        zorder=3,
    )

    step = min(frame_index + 1, len(tour))
    ax.text(
        0.02,
        0.98,
        f"Step: {step}/{len(tour)}\nDistance: {current_distance:.4f} / {total_distance:.4f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        color=TEXT,
        fontsize=10,
        bbox={"facecolor": "#111827", "edgecolor": GRID, "alpha": 0.8, "boxstyle": "round,pad=0.4"},
    )
    ax.set_xlabel("X", color=MUTED)
    ax.set_ylabel("Y", color=MUTED)


def save_tour_assets(points, tour, total_distance, png_path, gif_path, title="Đường đi tốt nhất"):
    final_fig = Figure(figsize=(6.5, 6.5), dpi=120, facecolor=BG)
    final_canvas = FigureCanvasAgg(final_fig)
    final_ax = final_fig.add_subplot(111)
    _plot_tour_frame(final_ax, points, tour, len(tour), total_distance, title=title)
    final_fig.tight_layout()
    final_canvas.draw()
    final_fig.savefig(png_path, facecolor=BG, bbox_inches="tight")

    pil_frames = []
    for frame_index in range(len(tour) + 1):
        frame_fig = Figure(figsize=(6.5, 6.5), dpi=100, facecolor=BG)
        frame_canvas = FigureCanvasAgg(frame_fig)
        frame_ax = frame_fig.add_subplot(111)
        _plot_tour_frame(frame_ax, points, tour, frame_index, total_distance, title=title)
        frame_fig.tight_layout()
        frame_canvas.draw()
        rgba = np.asarray(frame_canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba).convert("RGB"))

    if imageio is not None:
        imageio.mimsave(gif_path, [np.asarray(frame) for frame in pil_frames], duration=0.35, loop=0)
    else:
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=350,
            loop=0,
        )


def animate_tour(figure, points, tour, total_distance, status_callback=None, title="Đường đi tốt nhất"):
    figure.clear()
    figure.set_facecolor(BG)
    ax = figure.add_subplot(111)

    closed_tour = np.append(tour, tour[0])
    cumulative = cumulative_distances(points, tour)

    style_axis(ax)
    ax.set_title(title, color=TEXT, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("X", color=MUTED)
    ax.set_ylabel("Y", color=MUTED)

    scatter = ax.scatter(points[:, 0], points[:, 1], s=45, c=NODE_COLOR, edgecolors="#0f172a", linewidths=0.6, zorder=2)
    del scatter
    line, = ax.plot([], [], color=ACCENT_2, linewidth=2.2, zorder=1)
    current_marker = ax.scatter([], [], s=140, c=CURRENT_NODE_COLOR, edgecolors="#111827", linewidths=1.0, zorder=3)
    info_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        color=TEXT,
        fontsize=10,
        bbox={"facecolor": "#111827", "edgecolor": GRID, "alpha": 0.8, "boxstyle": "round,pad=0.4"},
    )

    state = {"frame": 0}

    def init():
        line.set_data([], [])
        current_marker.set_offsets(points[[tour[0]]])
        info_text.set_text(f"Step: 1/{len(tour)}\nDistance: 0.0000 / {total_distance:.4f}")
        if status_callback:
            status_callback(1, total_distance, 0.0)
        return line, current_marker, info_text

    def update(frame_index):
        state["frame"] = frame_index
        visible_nodes = closed_tour[:frame_index + 1]
        visible_points = points[visible_nodes]
        current_node = closed_tour[min(frame_index, len(closed_tour) - 1)]
        current_distance = cumulative[min(frame_index, len(cumulative) - 1)]

        if len(visible_points) > 1:
            line.set_data(visible_points[:, 0], visible_points[:, 1])
        else:
            line.set_data([], [])
        current_marker.set_offsets(points[[current_node]])

        step = min(frame_index + 1, len(tour))
        info_text.set_text(
            f"Step: {step}/{len(tour)}\nDistance: {current_distance:.4f} / {total_distance:.4f}"
        )
        if status_callback:
            status_callback(step, total_distance, current_distance)
        return line, current_marker, info_text

    animation = FuncAnimation(
        figure,
        update,
        init_func=init,
        frames=range(len(tour) + 1),
        interval=350,
        repeat=False,
        blit=False,
    )

    return {"animation": animation, "state": state, "init": init, "update": update}


def draw_distance_chart(figure, distances, save_path):
    figure.clear()
    figure.set_facecolor(BG)
    ax = figure.add_subplot(111)
    style_axis(ax, grid_axis="y")

    labels = list(distances.keys())
    values = [distances[label] for label in labels]
    best_label = best_algorithm_label(distances)
    colors = [BEST if label == best_label else "#3b82f6" for label in labels]
    bars = ax.bar(labels, values, color=colors, edgecolor=BORDER, linewidth=1.0, width=0.56)

    ax.set_title("So sánh độ dài tour", color=TEXT, fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Distance", color=MUTED)
    ax.tick_params(axis="x", rotation=10)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)

    ymax = max(values) if values else 1.0
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.02,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=9,
        )

    ax.text(
        0.98,
        0.95,
        f"Best: {best_label}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=BEST,
        fontsize=10,
        fontweight="bold",
    )
    figure.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.18)
    figure.savefig(save_path, facecolor=BG, bbox_inches="tight")


def draw_runtime_chart(figure, runtimes, save_path):
    figure.clear()
    figure.set_facecolor(BG)
    ax = figure.add_subplot(111)
    style_axis(ax, grid_axis="y")

    labels = list(runtimes.keys())
    values = [runtimes[label] for label in labels]
    colors = ["#38bdf8", "#22c55e", "#fb7185", "#8b5cf6"]
    bars = ax.bar(labels, values, color=colors, edgecolor=BORDER, linewidth=1.0, width=0.56)

    ax.set_title("So sánh thời gian chạy", color=TEXT, fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("ms", color=MUTED)
    ax.tick_params(axis="x", rotation=10)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)

    ymax = max(values) if values else 1.0
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=9,
        )

    figure.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.18)
    figure.savefig(save_path, facecolor=BG, bbox_inches="tight")


def save_report(results):
    result_dir = ensure_result_dir()
    report_path = result_dir / "report.txt"
    csv_path = result_dir / "result.csv"

    with report_path.open("w", encoding="utf-8") as report:
        report.write("TSP Attention Model Analysis Report\n")
        report.write("=" * 40 + "\n")
        report.write(f"Number of nodes: {results['num_nodes']}\n")
        report.write(f"Random data: {results['randomize']}\n")
        report.write(f"Model: {results['model_name']}\n")
        report.write(f"Device: {results['device']}\n")
        report.write(f"Best algorithm: {results['best_algorithm']}\n")
        report.write(f"Total distance: {results['best_distance']:.6f}\n")
        report.write(f"Distance before 2-opt: {results['distance_before_2opt']:.6f}\n")
        report.write(f"Distance after 2-opt: {results['distance_after_2opt']:.6f}\n")
        report.write(f"Improvement (%): {results['improvement_pct']:.4f}\n")
        report.write(f"2-opt improvements count: {results['two_opt_improvement_count']}\n")
        report.write("\nDistances:\n")
        for label, value in results["distances"].items():
            report.write(f"- {label}: {value:.6f}\n")
        report.write("\nRuntimes (ms):\n")
        for label, value in results["runtimes"].items():
            report.write(f"- {label}: {value:.4f}\n")
        report.write("\nRoute before 2-opt:\n")
        report.write(
            " -> ".join(map(str, results["before_2opt_tour"].tolist()))
            + f" -> {int(results['before_2opt_tour'][0])}\n"
        )
        report.write("\nRoute after 2-opt:\n")
        report.write(
            " -> ".join(map(str, results["after_2opt_tour"].tolist()))
            + f" -> {int(results['after_2opt_tour'][0])}\n"
        )

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "algorithm",
                "distance",
                "runtime_ms",
                "num_nodes",
                "best_algorithm",
                "distance_before_2opt",
                "distance_after_2opt",
                "improvement_pct",
                "two_opt_improvement_count",
            ]
        )
        for label in results["distances"]:
            writer.writerow(
                [
                    label,
                    f"{results['distances'][label]:.6f}",
                    f"{results['runtimes'][label]:.4f}",
                    results["num_nodes"],
                    results["best_algorithm"],
                    f"{results['distance_before_2opt']:.6f}",
                    f"{results['distance_after_2opt']:.6f}",
                    f"{results['improvement_pct']:.4f}",
                    results["two_opt_improvement_count"],
                ]
            )

    return report_path, csv_path


class TSPGuiApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Attention Learn To Route - TSP Analyzer")
        self.root.geometry("1440x880")
        self.root.minsize(1240, 780)
        self.root.configure(bg=BG)

        self.current_results = None
        self.animation_bundle = None
        self.is_running = False

        self.node_var = tk.IntVar(value=20)
        self.random_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Sẵn sàng")
        self.step_var = tk.StringVar(value="Step: -")
        self.distance_var = tk.StringVar(value="Distance: -")
        self.progress_text_var = tk.StringVar(value="Idle")
        self.before_2opt_var = tk.StringVar(value="Before 2-opt: -")
        self.after_2opt_var = tk.StringVar(value="After 2-opt: -")
        self.improvement_var = tk.StringVar(value="Improvement (%): -")
        self.two_opt_count_var = tk.StringVar(value="2-opt improvements: -")
        self.route_view_var = tk.StringVar(value="View: Route sau 2-opt")

        self._configure_style()
        self._build_layout()
        self._render_placeholders()

    def _configure_style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(".", background=BG, foreground=TEXT)
        style.configure("App.TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("Card.TFrame", background=CARD_BG)
        style.configure("CardAlt.TFrame", background=CARD_ALT_BG)
        style.configure("Title.TLabel", background=PANEL_BG, foreground=TEXT, font=("Segoe UI Semibold", 19))
        style.configure("Section.TLabel", background=PANEL_BG, foreground=TEXT, font=("Segoe UI Semibold", 11))
        style.configure("CardTitle.TLabel", background=CARD_BG, foreground=TEXT, font=("Segoe UI Semibold", 11))
        style.configure("Meta.TLabel", background=CARD_BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=CARD_BG, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("TLabel", background=PANEL_BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("TCheckbutton", background=CARD_BG, foreground=TEXT, font=("Segoe UI", 10))
        style.map("TCheckbutton", background=[("active", PANEL_BG)], foreground=[("active", TEXT)])
        style.configure(
            "Accent.TButton",
            background=ACCENT,
            foreground="#0f172a",
            font=("Segoe UI Semibold", 10),
            padding=(12, 9),
            borderwidth=0,
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#93ddff"), ("disabled", "#365468")],
            foreground=[("disabled", "#9fb6c7"), ("active", "#071019")],
        )
        style.configure(
            "Secondary.TButton",
            background="#283241",
            foreground=TEXT,
            font=("Segoe UI Semibold", 10),
            padding=(12, 9),
            borderwidth=0,
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#334155"), ("disabled", "#1f2937")],
            foreground=[("disabled", "#6b7280")],
        )
        style.configure(
            "TCombobox",
            fieldbackground="#111827",
            background="#111827",
            foreground=TEXT,
            arrowsize=16,
            padding=6,
        )
        style.map("TCombobox", fieldbackground=[("readonly", "#111827")], selectbackground=[("readonly", "#111827")])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background="#223042", foreground=TEXT, padding=(18, 10), font=("Segoe UI Semibold", 10))
        style.map("TNotebook.Tab", background=[("selected", CARD_BG)], foreground=[("selected", TEXT)])
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor="#10161d",
            bordercolor="#10161d",
            background=ACCENT,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=8,
        )
        style.configure(
            "Dashboard.Treeview",
            background=CARD_ALT_BG,
            foreground=TEXT,
            fieldbackground=CARD_ALT_BG,
            rowheight=28,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Dashboard.Treeview.Heading",
            background="#243041",
            foreground=TEXT,
            relief="flat",
            font=("Segoe UI Semibold", 10),
            padding=(8, 8),
        )
        style.map(
            "Dashboard.Treeview",
            background=[("selected", "#1d4d66")],
            foreground=[("selected", TEXT)],
        )
        style.map(
            "Dashboard.Treeview.Heading",
            background=[("active", "#2b3a4d")],
            foreground=[("active", TEXT)],
        )

    def _build_layout(self):
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        left_panel = ttk.Frame(self.root, style="Panel.TFrame", padding=(18, 18, 12, 18))
        left_panel.grid(row=0, column=0, sticky="nsw")
        left_panel.configure(width=320)

        right_panel = ttk.Frame(self.root, style="App.TFrame", padding=(8, 18, 18, 18))
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=1)

        ttk.Label(left_panel, text="Dữ liệu TSP", style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 16))

        control_card = ttk.Frame(left_panel, style="Card.TFrame", padding=14)
        control_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        control_card.columnconfigure(0, weight=1)
        ttk.Label(control_card, text="Thiết lập phân tích", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(control_card, text="Số lượng node", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(12, 4))
        self.node_combo = ttk.Combobox(control_card, textvariable=self.node_var, values=(20, 50, 100), state="readonly", width=14)
        self.node_combo.grid(row=2, column=0, sticky="ew")
        self.random_check = ttk.Checkbutton(control_card, text="Generate random data", variable=self.random_var)
        self.random_check.grid(row=3, column=0, sticky="w", pady=(10, 12))

        button_bar = ttk.Frame(control_card, style="Card.TFrame")
        button_bar.grid(row=4, column=0, sticky="ew")
        button_bar.columnconfigure(0, weight=1)
        button_bar.columnconfigure(1, weight=1)
        self.run_button = ttk.Button(button_bar, text="Chạy phân tích", style="Accent.TButton", command=self.start_analysis)
        self.run_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.reset_button = ttk.Button(button_bar, text="Reset", style="Secondary.TButton", command=self.reset_ui)
        self.reset_button.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        self.open_button = ttk.Button(control_card, text="Mở thư mục result", style="Secondary.TButton", command=self.open_result_folder)
        self.open_button.grid(row=5, column=0, sticky="ew", pady=(10, 0))

        status_card = ttk.Frame(left_panel, style="Card.TFrame", padding=14)
        status_card.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        status_card.columnconfigure(0, weight=1)
        ttk.Label(status_card, text="Trạng thái chạy", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(status_card, textvariable=self.status_var, style="Meta.TLabel").grid(row=1, column=0, sticky="w", pady=(10, 2))
        ttk.Label(status_card, textvariable=self.progress_text_var, style="Muted.TLabel").grid(row=2, column=0, sticky="w")
        self.progress_bar = ttk.Progressbar(status_card, mode="indeterminate", style="Horizontal.TProgressbar")
        self.progress_bar.grid(row=3, column=0, sticky="ew", pady=(10, 10))
        ttk.Label(status_card, textvariable=self.step_var, style="Meta.TLabel").grid(row=4, column=0, sticky="w", pady=(0, 4))
        ttk.Label(status_card, textvariable=self.distance_var, style="Meta.TLabel").grid(row=5, column=0, sticky="w", pady=(0, 4))
        ttk.Label(status_card, textvariable=self.before_2opt_var, style="Muted.TLabel").grid(row=6, column=0, sticky="w", pady=(2, 2))
        ttk.Label(status_card, textvariable=self.after_2opt_var, style="Muted.TLabel").grid(row=7, column=0, sticky="w", pady=(0, 2))
        ttk.Label(status_card, textvariable=self.improvement_var, style="Muted.TLabel").grid(row=8, column=0, sticky="w", pady=(0, 2))
        ttk.Label(status_card, textvariable=self.two_opt_count_var, style="Muted.TLabel").grid(row=9, column=0, sticky="w")

        comparison_card = ttk.Frame(left_panel, style="Card.TFrame", padding=14)
        comparison_card.grid(row=3, column=0, sticky="nsew", pady=(0, 12))
        comparison_card.columnconfigure(0, weight=1)
        comparison_card.rowconfigure(1, weight=1)
        ttk.Label(comparison_card, text="So sánh kết quả", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 10))
        self.comparison_table = ttk.Treeview(
            comparison_card,
            columns=("algorithm", "distance", "runtime"),
            show="headings",
            height=5,
            style="Dashboard.Treeview",
        )
        self.comparison_table.heading("algorithm", text="Algorithm")
        self.comparison_table.heading("distance", text="Distance")
        self.comparison_table.heading("runtime", text="Runtime (ms)")
        self.comparison_table.column("algorithm", width=172, anchor="w")
        self.comparison_table.column("distance", width=84, anchor="center")
        self.comparison_table.column("runtime", width=90, anchor="center")
        self.comparison_table.tag_configure("best", background="#3f3208", foreground="#ffe08a")
        self.comparison_table.tag_configure("normal", background=CARD_ALT_BG, foreground=TEXT)
        self.comparison_table.grid(row=1, column=0, sticky="nsew")

        ttk.Label(left_panel, text="Log", style="Section.TLabel").grid(row=4, column=0, sticky="w", pady=(0, 6))
        self.log_text = scrolledtext.ScrolledText(
            left_panel,
            height=10,
            wrap=tk.WORD,
            bg="#0f141a",
            fg=TEXT,
            insertbackground=TEXT,
            relief=tk.FLAT,
            font=("Consolas", 10),
            padx=12,
            pady=12,
        )
        self.log_text.grid(row=5, column=0, sticky="nsew")
        left_panel.rowconfigure(3, weight=0)
        left_panel.rowconfigure(5, weight=1)
        left_panel.columnconfigure(0, weight=1)

        self.notebook = ttk.Notebook(right_panel)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.best_tab = ttk.Frame(self.notebook, style="App.TFrame", padding=0)
        self.distance_tab = ttk.Frame(self.notebook, style="App.TFrame", padding=0)
        self.runtime_tab = ttk.Frame(self.notebook, style="App.TFrame", padding=0)
        self.notebook.add(self.best_tab, text="Đường đi tốt nhất")
        self.notebook.add(self.distance_tab, text="Khoảng cách")
        self.notebook.add(self.runtime_tab, text="Thời gian")

        for tab in (self.best_tab, self.distance_tab, self.runtime_tab):
            tab.columnconfigure(0, weight=1)
            tab.rowconfigure(0, weight=1)

        self.best_chart_card = ttk.Frame(self.best_tab, style="Card.TFrame", padding=(18, 16, 18, 14))
        self.best_chart_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.best_chart_card.columnconfigure(0, weight=1)
        self.best_chart_card.rowconfigure(1, weight=1)
        ttk.Label(self.best_chart_card, text="AI Tour Visualization", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 12))

        self.distance_chart_card = ttk.Frame(self.distance_tab, style="Card.TFrame", padding=(18, 16, 18, 14))
        self.distance_chart_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.distance_chart_card.columnconfigure(0, weight=1)
        self.distance_chart_card.rowconfigure(1, weight=1)
        ttk.Label(self.distance_chart_card, text="Distance Comparison", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 12))

        self.runtime_chart_card = ttk.Frame(self.runtime_tab, style="Card.TFrame", padding=(18, 16, 18, 14))
        self.runtime_chart_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.runtime_chart_card.columnconfigure(0, weight=1)
        self.runtime_chart_card.rowconfigure(1, weight=1)
        ttk.Label(self.runtime_chart_card, text="Runtime Comparison", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 12))

        self.best_fig = Figure(figsize=(6.8, 5.3), dpi=100, facecolor=BG)
        self.distance_fig = Figure(figsize=(6.8, 5.0), dpi=100, facecolor=BG)
        self.runtime_fig = Figure(figsize=(6.8, 5.0), dpi=100, facecolor=BG)

        self.best_canvas = FigureCanvasTkAgg(self.best_fig, master=self.best_chart_card)
        self.distance_canvas = FigureCanvasTkAgg(self.distance_fig, master=self.distance_chart_card)
        self.runtime_canvas = FigureCanvasTkAgg(self.runtime_fig, master=self.runtime_chart_card)

        self.best_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")
        self.distance_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")
        self.runtime_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")

        for canvas in (self.best_canvas, self.distance_canvas, self.runtime_canvas):
            widget = canvas.get_tk_widget()
            widget.configure(background=CARD_BG, highlightthickness=0, bd=0)

        control_bar = ttk.Frame(self.best_chart_card, style="Card.TFrame")
        control_bar.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        control_bar.columnconfigure(0, weight=1)
        control_bar.columnconfigure(1, weight=1)
        control_bar.columnconfigure(2, weight=1)
        control_bar.columnconfigure(3, weight=1)
        ttk.Label(self.best_chart_card, textvariable=self.route_view_var, style="Muted.TLabel").grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.play_button = ttk.Button(control_bar, text="Play", style="Secondary.TButton", command=self.play_animation)
        self.pause_button = ttk.Button(control_bar, text="Pause", style="Secondary.TButton", command=self.pause_animation)
        self.restart_button = ttk.Button(control_bar, text="Restart animation", style="Secondary.TButton", command=self.restart_animation)
        self.compare_button = ttk.Button(control_bar, text="Compare before/after", style="Secondary.TButton", command=self.toggle_route_view)
        self.play_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.pause_button.grid(row=0, column=1, sticky="ew", padx=6)
        self.restart_button.grid(row=0, column=2, sticky="ew", padx=6)
        self.compare_button.grid(row=0, column=3, sticky="ew", padx=(6, 0))

    def _render_placeholders(self):
        for figure, title in (
            (self.best_fig, "Chờ kết quả tour"),
            (self.distance_fig, "Chờ biểu đồ khoảng cách"),
            (self.runtime_fig, "Chờ biểu đồ thời gian"),
        ):
            figure.clear()
            figure.set_facecolor(BG)
            ax = figure.add_subplot(111)
            ax.set_facecolor(CARD_BG)
            ax.axis("off")
            ax.text(0.5, 0.5, title, ha="center", va="center", color=MUTED, fontsize=16, transform=ax.transAxes)

        self.best_canvas.draw_idle()
        self.distance_canvas.draw_idle()
        self.runtime_canvas.draw_idle()
        self._populate_comparison_table(None)
        self.play_button.configure(state=tk.DISABLED)
        self.pause_button.configure(state=tk.DISABLED)
        self.restart_button.configure(state=tk.DISABLED)
        self.compare_button.configure(state=tk.DISABLED)

    def append_log(self, message):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)

    def _current_route_payload(self, results):
        if self.route_view_var.get().endswith("trước 2-opt"):
            return {
                "tour": results["before_2opt_tour"],
                "distance": results["distance_before_2opt"],
                "title": "Route trước 2-opt",
            }
        return {
            "tour": results["after_2opt_tour"],
            "distance": results["distance_after_2opt"],
            "title": "Route sau 2-opt",
        }

    def toggle_route_view(self):
        if self.current_results is None:
            return
        if self.route_view_var.get().endswith("sau 2-opt"):
            self.route_view_var.set("View: Route trước 2-opt")
        else:
            self.route_view_var.set("View: Route sau 2-opt")
        self._setup_best_tour_animation(self.current_results)

    def _populate_comparison_table(self, results):
        for item in self.comparison_table.get_children():
            self.comparison_table.delete(item)

        if results is None:
            placeholders = [
                ("Random", "-", "-"),
                ("Greedy / Nearest Neighbor", "-", "-"),
                ("Attention Model", "-", "-"),
                ("Attention + 2-opt", "-", "-"),
            ]
            for row in placeholders:
                self.comparison_table.insert("", tk.END, values=row, tags=("normal",))
            return

        best_label = best_algorithm_label(results["distances"])
        for label in results["distances"]:
            tags = ("best",) if label == best_label else ("normal",)
            self.comparison_table.insert(
                "",
                tk.END,
                values=(
                    label,
                    f"{results['distances'][label]:.4f}",
                    f"{results['runtimes'][label]:.2f}",
                ),
                tags=tags,
            )

    def set_running_state(self, running):
        self.is_running = running
        state = tk.DISABLED if running else tk.NORMAL
        combo_state = "disabled" if running else "readonly"
        self.run_button.configure(state=state)
        self.reset_button.configure(state=state)
        self.open_button.configure(state=state)
        self.random_check.configure(state=state)
        self.node_combo.configure(state=combo_state)
        if running:
            self.progress_text_var.set("Running pretrained attention model...")
            self.progress_bar.start(10)
        else:
            self.progress_bar.stop()

    def start_analysis(self):
        if self.is_running:
            return

        num_nodes = int(self.node_var.get())
        randomize = bool(self.random_var.get())

        self.pause_animation()
        self.route_view_var.set("View: Route sau 2-opt")
        self.play_button.configure(state=tk.DISABLED)
        self.pause_button.configure(state=tk.DISABLED)
        self.restart_button.configure(state=tk.DISABLED)
        self.compare_button.configure(state=tk.DISABLED)
        self.status_var.set("Đang chạy phân tích...")
        self.step_var.set("Step: đang tính")
        self.distance_var.set("Distance: đang tính")
        self.before_2opt_var.set("Before 2-opt: đang tính")
        self.after_2opt_var.set("After 2-opt: đang tính")
        self.improvement_var.set("Improvement (%): đang tính")
        self.two_opt_count_var.set("2-opt improvements: đang tính")
        self.append_log(f"Bắt đầu phân tích TSP với {num_nodes} node")
        self.append_log(f"Generate random data: {randomize}")
        self.set_running_state(True)

        worker = threading.Thread(target=self._analysis_worker, args=(num_nodes, randomize), daemon=True)
        worker.start()

    def _analysis_worker(self, num_nodes, randomize):
        try:
            results = run_inference(num_nodes, randomize=randomize)
            ensure_result_dir()

            before_png_path = RESULT_DIR / "route_before_2opt.png"
            before_gif_path = RESULT_DIR / "route_before_2opt.gif"
            after_png_path = RESULT_DIR / "route_after_2opt.png"
            after_gif_path = RESULT_DIR / "route_after_2opt.gif"
            png_path = RESULT_DIR / "best_tour.png"
            gif_path = RESULT_DIR / "best_tour.gif"
            distance_chart_path = RESULT_DIR / "distance_chart.png"
            runtime_chart_path = RESULT_DIR / "runtime_chart.png"

            save_tour_assets(
                results["points"],
                results["before_2opt_tour"],
                results["distance_before_2opt"],
                before_png_path,
                before_gif_path,
                title="Route trước 2-opt",
            )
            save_tour_assets(
                results["points"],
                results["after_2opt_tour"],
                results["distance_after_2opt"],
                after_png_path,
                after_gif_path,
                title="Route sau 2-opt",
            )
            save_tour_assets(
                results["points"],
                results["after_2opt_tour"],
                results["distance_after_2opt"],
                png_path,
                gif_path,
                title="Route sau 2-opt",
            )
            report_path, csv_path = save_report(results)

            self.root.after(
                0,
                lambda: self._on_analysis_success(
                    results,
                    before_png_path,
                    before_gif_path,
                    after_png_path,
                    after_gif_path,
                    png_path,
                    gif_path,
                    distance_chart_path,
                    runtime_chart_path,
                    report_path,
                    csv_path,
                ),
            )
        except Exception as exc:
            error_text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.root.after(0, lambda: self._on_analysis_error(error_text))

    def _on_analysis_success(
        self,
        results,
        before_png_path,
        before_gif_path,
        after_png_path,
        after_gif_path,
        png_path,
        gif_path,
        distance_chart_path,
        runtime_chart_path,
        report_path,
        csv_path,
    ):
        self.current_results = results
        self._populate_comparison_table(results)

        draw_distance_chart(self.distance_fig, results["distances"], distance_chart_path)
        draw_runtime_chart(self.runtime_fig, results["runtimes"], runtime_chart_path)
        self.distance_canvas.draw_idle()
        self.runtime_canvas.draw_idle()

        self._setup_best_tour_animation(results)

        self.status_var.set("Hoàn tất")
        self.progress_text_var.set(f"Best algorithm: {results['best_algorithm']}")
        self.distance_var.set(f"Distance: {results['distance_after_2opt']:.4f}")
        self.before_2opt_var.set(f"Before 2-opt: {results['distance_before_2opt']:.4f}")
        self.after_2opt_var.set(f"After 2-opt: {results['distance_after_2opt']:.4f}")
        self.improvement_var.set(f"Improvement (%): {results['improvement_pct']:.2f}%")
        self.two_opt_count_var.set(f"2-opt improvements: {results['two_opt_improvement_count']}")
        self.append_log(f"Model: {results['model_name']}")
        self.append_log(f"Số node: {results['num_nodes']}")
        self.append_log(f"Thuật toán tốt nhất: {results['best_algorithm']}")
        for label in results["distances"]:
            self.append_log(f"Distance {label}: {results['distances'][label]:.4f}")
        for label in results["runtimes"]:
            self.append_log(f"Runtime {label}: {results['runtimes'][label]:.2f} ms")
        self.append_log(f"Distance before 2-opt: {results['distance_before_2opt']:.4f}")
        self.append_log(f"Distance after 2-opt: {results['distance_after_2opt']:.4f}")
        self.append_log(f"Improvement: {results['improvement_pct']:.2f}%")
        self.append_log(f"Số lần cải thiện 2-opt: {results['two_opt_improvement_count']}")
        self.append_log(
            f"Route sau 2-opt: {' -> '.join(map(str, results['after_2opt_tour'].tolist()))} -> {int(results['after_2opt_tour'][0])}"
        )
        self.append_log(f"Saved PNG before 2-opt: {before_png_path}")
        self.append_log(f"Saved GIF before 2-opt: {before_gif_path}")
        self.append_log(f"Saved PNG after 2-opt: {after_png_path}")
        self.append_log(f"Saved GIF after 2-opt: {after_gif_path}")
        self.append_log(f"Saved PNG best: {png_path}")
        self.append_log(f"Saved GIF best: {gif_path}")
        self.append_log(f"Saved chart: {distance_chart_path}")
        self.append_log(f"Saved chart: {runtime_chart_path}")
        self.append_log(f"Saved report: {report_path}")
        self.append_log(f"Saved csv: {csv_path}")
        self.set_running_state(False)
        self.notebook.select(self.best_tab)

    def _on_analysis_error(self, error_text):
        self.status_var.set("Lỗi khi chạy")
        self.step_var.set("Step: lỗi")
        self.distance_var.set("Distance: lỗi")
        self.progress_text_var.set("Analysis failed")
        self.before_2opt_var.set("Before 2-opt: lỗi")
        self.after_2opt_var.set("After 2-opt: lỗi")
        self.improvement_var.set("Improvement (%): lỗi")
        self.two_opt_count_var.set("2-opt improvements: lỗi")
        self.append_log(f"Lỗi: {error_text}")
        self.set_running_state(False)
        messagebox.showerror("TSP GUI", error_text)

    def _setup_best_tour_animation(self, results):
        self.pause_animation()
        route_payload = self._current_route_payload(results)

        def status_callback(step, total_distance, current_distance):
            self.step_var.set(f"Step: {step}/{results['num_nodes']}")
            self.distance_var.set(f"Distance: {current_distance:.4f} / {total_distance:.4f}")

        self.animation_bundle = animate_tour(
            self.best_fig,
            results["points"],
            route_payload["tour"],
            route_payload["distance"],
            status_callback=status_callback,
            title=route_payload["title"],
        )
        self.play_button.configure(state=tk.NORMAL)
        self.pause_button.configure(state=tk.NORMAL)
        self.restart_button.configure(state=tk.NORMAL)
        self.compare_button.configure(state=tk.NORMAL)
        self.best_canvas.draw_idle()
        self.play_animation()

    def play_animation(self):
        if self.animation_bundle is None:
            return
        self.animation_bundle["animation"].event_source.start()

    def pause_animation(self):
        if self.animation_bundle is None:
            return
        self.animation_bundle["animation"].event_source.stop()

    def restart_animation(self):
        if self.current_results is None:
            return
        self._setup_best_tour_animation(self.current_results)

    def reset_ui(self):
        self.pause_animation()
        self.set_running_state(False)
        self.animation_bundle = None
        self.current_results = None
        self.status_var.set("Sẵn sàng")
        self.step_var.set("Step: -")
        self.distance_var.set("Distance: -")
        self.progress_text_var.set("Idle")
        self.before_2opt_var.set("Before 2-opt: -")
        self.after_2opt_var.set("After 2-opt: -")
        self.improvement_var.set("Improvement (%): -")
        self.two_opt_count_var.set("2-opt improvements: -")
        self.route_view_var.set("View: Route sau 2-opt")
        self.log_text.delete("1.0", tk.END)
        self._render_placeholders()

    def open_result_folder(self):
        ensure_result_dir()
        try:
            os.startfile(str(RESULT_DIR))
        except AttributeError:
            subprocess.Popen(["explorer", str(RESULT_DIR)])


def main():
    os.chdir(APP_DIR)
    ensure_result_dir()
    root = tk.Tk()
    app = TSPGuiApp(root)
    del app
    root.mainloop()


if __name__ == "__main__":
    main()
