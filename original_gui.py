"""
CIA-1 Component-2: Intelligent Agent GUI - PURE CANVAS MASTERCLASS
Design and Performance Analysis of an Intelligent Agent
--------------------------------------------------------------------------------------------
A breathtaking, highly interactive Tkinter desktop application that:
  - Supports Uninformed Search (BFS, DFS, UCS, DLS, IDDFS, Bidirectional)
  - Supports AI/Informed Search (A* Search, Greedy Best-First Search)
  - NO DEPENDENCIES (Pure Tkinter) but looks like a modern web app!
  - High-Tech Grid Background and Pulsing Goal Animations.
  - DRAG AND DROP nodes to visually restructure the graph!
  - DYNAMIC HEURISTICS calculated on-the-fly based on Euclidean distance.
  - INTERACTIVE START/GOAL selection (Right-Click for Start, Shift-Click for Goal).
  - STEP-BY-STEP playback (Pause, Resume, Step).
  - Custom Canvas-drawn Rounded Rectangle Dashboard Cards.
"""

import tkinter as tk
from tkinter import ttk
from collections import deque
import heapq
import time
import math

# ============================================================================
# 1. ENVIRONMENT / STATE-SPACE DEFINITION
# ============================================================================
GRAPH = {
    'A': ['B', 'C'],
    'B': ['A', 'D', 'E'],
    'C': ['A', 'F', 'G'],
    'D': ['B'],
    'E': ['B'],
    'F': ['C'],
    'G': ['C', 'H'],
    'H': ['G'],
}

WEIGHTED_GRAPH = {
    'A': [('B', 2), ('C', 1)],
    'B': [('A', 2), ('D', 2), ('E', 3)],
    'C': [('A', 1), ('F', 4), ('G', 1)],
    'D': [('B', 2)],
    'E': [('B', 3)],
    'F': [('C', 4)],
    'G': [('C', 1), ('H', 2)],
    'H': [('G', 2)],
}

POSITIONS = {
    'A': (430, 80),
    'B': (260, 200), 'C': (600, 200),
    'D': (160, 320), 'E': (340, 320), 'F': (510, 320), 'G': (700, 320),
    'H': (700, 440),
}
EDGES = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('B', 'E'),
          ('C', 'F'), ('C', 'G'), ('G', 'H')]

# Masterclass Color Palette
BG_MAIN = "#0F111A"           # Deep space dark
BG_PANEL = "#1A1D27"          # Card background
BG_CARD = "#232736"           # Lighter card background
FG_TEXT = "#E2E8F0"
FG_MUTED = "#94A3B8"
ACCENT = "#8B5CF6"            # Vibrant Violet

COL_DEFAULT = "#334155"
COL_START = "#10B981"         # Emerald Green
COL_GOAL = "#F43F5E"          # Rose Red
COL_EXPANDING = "#FBBF24"     # Amber
COL_EXPANDED = "#3B82F6"      # Blue
COL_EXPANDED_B = "#D946EF"    # Fuchsia
COL_PATH = "#06B6D4"          # Cyan
COL_EDGE_DEFAULT = "#334155"
COL_EDGE_PATH = "#06B6D4"
COL_HOVER = "#F59E0B"

# ============================================================================
# 2. SEARCH ALGORITHMS (Generators)
# ============================================================================

def bfs_gen(start, goal, **kwargs):
    frontier = deque([[start]])
    visited = set()
    nodes_expanded = 0
    while frontier:
        path = frontier.popleft()
        node = path[-1]
        if node in visited: continue
        visited.add(node)
        nodes_expanded += 1
        yield ('expand', node, nodes_expanded)
        if node == goal:
            yield ('result', path, len(path) - 1, nodes_expanded)
            return
        for nxt in GRAPH[node]:
            if nxt not in visited: frontier.append(path + [nxt])
    yield ('result', None, None, nodes_expanded)

def dfs_gen(start, goal, **kwargs):
    stack = [[start]]
    visited = set()
    nodes_expanded = 0
    while stack:
        path = stack.pop()
        node = path[-1]
        if node in visited: continue
        visited.add(node)
        nodes_expanded += 1
        yield ('expand', node, nodes_expanded)
        if node == goal:
            yield ('result', path, len(path) - 1, nodes_expanded)
            return
        for nxt in reversed(GRAPH[node]):
            if nxt not in visited: stack.append(path + [nxt])
    yield ('result', None, None, nodes_expanded)

def ucs_gen(start, goal, **kwargs):
    counter = 0
    frontier = [(0, counter, [start])]
    best_cost = {start: 0}
    nodes_expanded = 0
    while frontier:
        cost, _, path = heapq.heappop(frontier)
        node = path[-1]
        if cost > best_cost.get(node, float('inf')): continue
        nodes_expanded += 1
        yield ('expand', node, nodes_expanded)
        if node == goal:
            yield ('result', path, cost, nodes_expanded)
            return
        for nxt, w in WEIGHTED_GRAPH[node]:
            new_cost = cost + w
            if nxt not in best_cost or new_cost < best_cost[nxt]:
                best_cost[nxt] = new_cost
                counter += 1
                heapq.heappush(frontier, (new_cost, counter, path + [nxt]))
    yield ('result', None, None, nodes_expanded)

def astar_gen(start, goal, get_h, **kwargs):
    counter = 0
    frontier = [(get_h(start), counter, 0, [start])]
    best_g = {start: 0}
    nodes_expanded = 0
    while frontier:
        f_score, _, g_score, path = heapq.heappop(frontier)
        node = path[-1]
        if g_score > best_g.get(node, float('inf')): continue
        nodes_expanded += 1
        yield ('expand', node, nodes_expanded)
        if node == goal:
            yield ('result', path, g_score, nodes_expanded)
            return
        for nxt, w in WEIGHTED_GRAPH[node]:
            new_g = g_score + w
            if nxt not in best_g or new_g < best_g[nxt]:
                best_g[nxt] = new_g
                f_n = new_g + get_h(nxt)
                counter += 1
                heapq.heappush(frontier, (f_n, counter, new_g, path + [nxt]))
    yield ('result', None, None, nodes_expanded)

def greedy_gen(start, goal, get_h, **kwargs):
    counter = 0
    frontier = [(get_h(start), counter, 0, [start])]
    visited = set()
    nodes_expanded = 0
    while frontier:
        h_score, _, g_score, path = heapq.heappop(frontier)
        node = path[-1]
        if node in visited: continue
        visited.add(node)
        nodes_expanded += 1
        yield ('expand', node, nodes_expanded)
        if node == goal:
            yield ('result', path, g_score, nodes_expanded)
            return
        for nxt, w in WEIGHTED_GRAPH[node]:
            if nxt not in visited:
                counter += 1
                heapq.heappush(frontier, (get_h(nxt), counter, g_score + w, path + [nxt]))
    yield ('result', None, None, nodes_expanded)

def dls_gen(start, goal, limit, **kwargs):
    nodes_expanded_count = 0
    def recurse(path, depth):
        nonlocal nodes_expanded_count
        node = path[-1]
        nodes_expanded_count += 1
        yield ('expand', node, nodes_expanded_count)
        if node == goal: return path
        if depth == limit: return 'cutoff'
        cutoff_occurred = False
        for nxt in GRAPH[node]:
            if nxt not in path:
                result = yield from recurse(path + [nxt], depth + 1)
                if result == 'cutoff': cutoff_occurred = True
                elif result is not None: return result
        return 'cutoff' if cutoff_occurred else None
    result = yield from recurse([start], 0)
    if result in ('cutoff', None): yield ('result', None, None, nodes_expanded_count, limit)
    else: yield ('result', result, len(result) - 1, nodes_expanded_count, limit)

def iddfs_gen(start, goal, max_depth=6, **kwargs):
    total_expanded = 0
    for limit in range(max_depth + 1):
        yield ('limit_start', limit)
        last_result = None
        for event in dls_gen(start, goal, limit):
            if event[0] == 'expand': yield event
            elif event[0] == 'result': last_result = event
        _, path, cost, expanded, _limit = last_result
        total_expanded += expanded
        if path is not None:
            yield ('result', path, cost, total_expanded, limit)
            return
    yield ('result', None, None, total_expanded, max_depth)

def bidirectional_gen(start, goal, **kwargs):
    if start == goal: yield ('result', [start], 0, 1); return
    frontier_f, frontier_b = deque([start]), deque([goal])
    parent_f, parent_b = {start: None}, {goal: None}
    nodes_expanded = 0
    def build_path(meet):
        left, node = [], meet
        while node is not None: left.append(node); node = parent_f[node]
        left.reverse()
        right, node = [], parent_b[meet]
        while node is not None: right.append(node); node = parent_b[node]
        return left + right
    while frontier_f and frontier_b:
        for _ in range(len(frontier_f)):
            node = frontier_f.popleft()
            nodes_expanded += 1
            yield ('expand_f', node, nodes_expanded)
            for nxt in GRAPH[node]:
                if nxt not in parent_f:
                    parent_f[nxt] = node
                    frontier_f.append(nxt)
                    if nxt in parent_b:
                        path = build_path(nxt)
                        yield ('result', path, len(path) - 1, nodes_expanded)
                        return
        for _ in range(len(frontier_b)):
            node = frontier_b.popleft()
            nodes_expanded += 1
            yield ('expand_b', node, nodes_expanded)
            for nxt in GRAPH[node]:
                if nxt not in parent_b:
                    parent_b[nxt] = node
                    frontier_b.append(nxt)
                    if nxt in parent_f:
                        path = build_path(nxt)
                        yield ('result', path, len(path) - 1, nodes_expanded)
                        return
    yield ('result', None, None, nodes_expanded)

ALGORITHMS = ["A* Search (AI)", "Greedy Best-First (AI)", "BFS", "DFS", "UCS", "DLS", "IDDFS", "Bidirectional"]

# ============================================================================
# HELPER: Custom Rounded Rectangle for Canvas
# ============================================================================
def create_round_rect(canvas, x1, y1, x2, y2, radius=20, **kwargs):
    points = [x1+radius, y1, x1+radius, y1, x2-radius, y1, x2-radius, y1,
              x2, y1, x2, y1+radius, x2, y1+radius, x2, y2-radius,
              x2, y2-radius, x2, y2, x2-radius, y2, x2-radius, y2,
              x1+radius, y2, x1+radius, y2, x1, y2, x1, y2-radius,
              x1, y2-radius, x1, y1+radius, x1, y1+radius, x1, y1]
    return canvas.create_polygon(points, **kwargs, smooth=True)

# ============================================================================
# 3. GUI APPLICATION - PURE CANVAS MASTERCLASS
# ============================================================================
class AgentGUI:
    def __init__(self, root):
        self.root = root
        root.title("Intelligent AI Agent \u2014 Pure Canvas Masterclass")
        root.geometry("1400x860")
        root.minsize(1200, 720)
        root.configure(bg=BG_MAIN)
        
        self.start_node = 'A'
        self.goal_node = 'H'
        
        self.configure_styles()
        self._init_vars()
        self._build_layout()
        self._draw_graph()
        self._reset_stats()
        
        self.log_intro()
        self._animate_pulse()

    def _init_vars(self):
        self.node_items = {}
        self.text_items = {}
        self.heuristic_items = {}
        self.glow_items = {}
        self.edge_lines = {}
        self.edge_labels = {}
        self.edge_label_bgs = {}
        
        self.gen = None
        self.running = False
        self.paused = False
        self.step_requested = False
        self.start_time = None
        
        self.drag_data = {"node": None, "x": 0, "y": 0}
        self.pulse_radius = 28
        self.pulse_dir = 0.5

    def configure_styles(self):
        style = ttk.Style()
        try: style.theme_use("clam")
        except tk.TclError: pass
        font_family = "Segoe UI"
        style.configure("TLabel", background=BG_PANEL, foreground=FG_TEXT, font=(font_family, 11))
        style.configure("Header.TLabel", background=BG_MAIN, font=(font_family, 24, "bold"), foreground=ACCENT)
        style.configure("Sub.TLabel", background=BG_MAIN, font=(font_family, 12), foreground=FG_MUTED)
        style.configure("TButton", font=(font_family, 12, "bold"), padding=8, background=ACCENT, foreground="white", borderwidth=0)
        style.map("TButton", background=[("active", "#A78BFA"), ("disabled", "#334155")])
        style.configure("Action.TButton", font=(font_family, 12, "bold"), padding=8, background=COL_START, foreground="white", borderwidth=0)
        style.map("Action.TButton", background=[("active", "#34D399"), ("disabled", "#334155")])
        style.configure("TCombobox", fieldbackground=BG_CARD, background=BG_CARD, foreground="black", font=(font_family, 11), borderwidth=0)
        style.configure("Treeview", background=BG_CARD, foreground=FG_TEXT, fieldbackground=BG_CARD, rowheight=32, font=(font_family, 11), borderwidth=0)
        style.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', "white")])
        style.configure("Treeview.Heading", font=(font_family, 12, "bold"), background=BG_PANEL, foreground=ACCENT, borderwidth=0)

    def _build_layout(self):
        header_frame = tk.Frame(self.root, bg=BG_MAIN)
        header_frame.pack(side=tk.TOP, fill=tk.X, padx=30, pady=(24, 12))
        ttk.Label(header_frame, text="\u2728 Intelligence Visualized", style="Header.TLabel").pack(anchor="w")
        ttk.Label(header_frame, text="Interactive Graph Simulator \u2022 Drag Nodes \u2022 Right-Click Start \u2022 Shift-Click Goal", style="Sub.TLabel").pack(anchor="w", pady=(4, 0))

        main = tk.Frame(self.root, bg=BG_MAIN)
        main.pack(fill=tk.BOTH, expand=True, padx=30, pady=(0, 30))

        # ---- LEFT PANEL (Canvas) ----
        left = tk.Frame(main, bg=BG_MAIN)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(left, bg=BG_MAIN, highlightthickness=0, width=820, height=520)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._draw_grid()

        legend = tk.Frame(left, bg=BG_MAIN)
        legend.pack(fill=tk.X, pady=(16, 0))
        for text, color in [("Start", COL_START), ("Goal", COL_GOAL), ("Expanding", COL_EXPANDING), ("Expanded", COL_EXPANDED), ("Solution", COL_PATH)]:
            chip = tk.Frame(legend, bg=BG_MAIN)
            chip.pack(side=tk.LEFT, padx=(0, 20))
            sw = tk.Canvas(chip, width=16, height=16, highlightthickness=0, bg=BG_MAIN)
            sw.pack(side=tk.LEFT, pady=2)
            sw.create_oval(2, 2, 14, 14, fill=color, outline="")
            tk.Label(chip, text=" " + text, bg=BG_MAIN, fg=FG_TEXT, font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)

        # ---- RIGHT PANEL (Controls & Dashboard) ----
        right = tk.Frame(main, bg=BG_MAIN, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(30, 0))
        right.pack_propagate(False)

        # Controls Card
        ctrl = tk.Canvas(right, bg=BG_MAIN, highlightthickness=0, height=360)
        ctrl.pack(fill=tk.X, pady=(0, 16))
        ctrl.update_idletasks()
        create_round_rect(ctrl, 2, 2, 378, 358, radius=20, fill=BG_PANEL, outline="")
        
        tk.Label(ctrl, text="ALGORITHM SETTINGS", font=("Segoe UI", 11, "bold"), bg=BG_PANEL, fg=ACCENT).place(x=20, y=20)
        
        self.algo_var = tk.StringVar(value=ALGORITHMS[0])
        self.algo_combo = ttk.Combobox(ctrl, textvariable=self.algo_var, values=ALGORITHMS, state="readonly", font=("Segoe UI", 12))
        self.algo_combo.place(x=20, y=50, width=340)
        self.algo_combo.bind("<<ComboboxSelected>>", lambda e: self._on_algo_change())

        self.limit_var = tk.IntVar(value=3)
        self.limit_lbl = tk.Label(ctrl, text="Depth limit:", bg=BG_PANEL, fg=FG_TEXT, font=("Segoe UI", 11))
        self.limit_spn = ttk.Spinbox(ctrl, from_=0, to=8, width=5, textvariable=self.limit_var, font=("Segoe UI", 11))
        
        self.maxdepth_var = tk.IntVar(value=6)
        self.maxdepth_lbl = tk.Label(ctrl, text="Max depth:", bg=BG_PANEL, fg=FG_TEXT, font=("Segoe UI", 11))
        self.maxdepth_spn = ttk.Spinbox(ctrl, from_=1, to=10, width=5, textvariable=self.maxdepth_var, font=("Segoe UI", 11))

        tk.Label(ctrl, text="Simulation Speed", font=("Segoe UI", 11), bg=BG_PANEL, fg=FG_MUTED).place(x=20, y=100)
        self.speed_var = tk.IntVar(value=300)
        ttk.Scale(ctrl, from_=1000, to=20, orient="horizontal", variable=self.speed_var).place(x=20, y=130, width=340)
        
        self.run_btn = ttk.Button(ctrl, text="\u25B6 RUN", style="Action.TButton", command=self._run)
        self.run_btn.place(x=20, y=180, width=340, height=44)
        
        self.pause_btn = ttk.Button(ctrl, text="\u23F8 PAUSE", command=self._toggle_pause, state="disabled")
        self.pause_btn.place(x=20, y=234, width=165, height=44)
        
        self.step_btn = ttk.Button(ctrl, text="\u23ED STEP", command=self._step_forward, state="disabled")
        self.step_btn.place(x=195, y=234, width=165, height=44)

        ttk.Button(ctrl, text="\u21BA RESET ENVIRONMENT", command=self._reset).place(x=20, y=288, width=340, height=44)

        # Dashboard Stats Cards
        self.stats_cvs = tk.Canvas(right, bg=BG_MAIN, highlightthickness=0, height=180)
        self.stats_cvs.pack(fill=tk.X, pady=(0, 16))
        create_round_rect(self.stats_cvs, 2, 2, 378, 178, radius=20, fill=BG_PANEL, outline="")
        tk.Label(self.stats_cvs, text="LIVE METRICS", font=("Segoe UI", 11, "bold"), bg=BG_PANEL, fg=ACCENT).place(x=20, y=16)

        self.stat_labels = {}
        y_offset = 50
        for key in ["Status", "Optimal Path", "Cost", "Nodes Expanded", "Time Taken"]:
            tk.Label(self.stats_cvs, text=key.upper(), bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).place(x=20, y=y_offset)
            lbl = tk.Label(self.stats_cvs, text="\u2014", bg=BG_PANEL, fg=COL_PATH, font=("Segoe UI", 12, "bold"))
            lbl.place(x=160, y=y_offset-2)
            self.stat_labels[key] = lbl
            y_offset += 24

        self.compare_btn = ttk.Button(right, text="\U0001F4CA COMPARE ALL ALGORITHMS", command=self._compare_all)
        self.compare_btn.pack(fill=tk.X, ipady=4)
        
        self._on_algo_change()

    def _draw_grid(self):
        """Draws a high-tech dot grid background on the canvas."""
        self.canvas.delete("grid")
        w, h = 2000, 2000
        for i in range(0, w, 30):
            for j in range(0, h, 30):
                self.canvas.create_oval(i, j, i+2, j+2, fill="#1E293B", outline="", tags="grid")
        self.canvas.tag_lower("grid")

    def _animate_pulse(self):
        """Creates a smooth pulsing effect around the Goal node."""
        if not self.running:
            self.pulse_radius += self.pulse_dir
            if self.pulse_radius > 45 or self.pulse_radius < 28:
                self.pulse_dir *= -1
            
            if self.goal_node in self.glow_items:
                x, y = POSITIONS[self.goal_node]
                r = self.pulse_radius
                self.canvas.coords(self.glow_items[self.goal_node], x-r, y-r, x+r, y+r)
        
        self.root.after(40, self._animate_pulse)

    def log_intro(self):
        print("Sandbox Initialized. Welcome to Intelligent Agent Masterclass.")

    def _on_algo_change(self):
        algo = self.algo_var.get()
        self.limit_lbl.place_forget(); self.limit_spn.place_forget()
        self.maxdepth_lbl.place_forget(); self.maxdepth_spn.place_forget()
        
        if algo == "DLS":
            self.limit_lbl.place(x=20, y=85); self.limit_spn.place(x=120, y=85, width=60)
        elif algo == "IDDFS":
            self.maxdepth_lbl.place(x=20, y=85); self.maxdepth_spn.place(x=120, y=85, width=60)

    # ---------------------------------------------------------------- logic
    def get_dynamic_heuristic(self, node):
        if node == self.goal_node: return 0
        x1, y1 = POSITIONS[node]
        x2, y2 = POSITIONS[self.goal_node]
        dist = math.hypot(x2 - x1, y2 - y1)
        return int(dist / 35)

    def update_all_heuristics_display(self):
        for node in GRAPH:
            h_val = self.get_dynamic_heuristic(node)
            self.canvas.itemconfig(self.heuristic_items[node], text=f"h={h_val}")

    # ---------------------------------------------------------------- drawing
    def _draw_graph(self):
        self.canvas.delete("node_element")
        self.node_items.clear()
        self.text_items.clear()
        self.edge_lines.clear()
        self.heuristic_items.clear()
        self.glow_items.clear()
        
        # Edges
        for u, v in EDGES:
            x1, y1 = POSITIONS[u]
            x2, y2 = POSITIONS[v]
            line = self.canvas.create_line(x1, y1, x2, y2, fill=COL_EDGE_DEFAULT, width=4, capstyle="round", tags="node_element")
            self.edge_lines[(u, v)] = line
            
            weight = next((w for n, w in WEIGHTED_GRAPH[u] if n == v), None)
            if weight is not None:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                rect = self.canvas.create_rectangle(mx-12, my-12, mx+12, my+12, fill=BG_MAIN, outline=COL_EDGE_DEFAULT, width=2, tags="node_element")
                txt = self.canvas.create_text(mx, my, text=str(weight), fill=FG_TEXT, font=("Segoe UI", 10, "bold"), tags="node_element")
                self.edge_label_bgs[(u,v)] = rect
                self.edge_labels[(u,v)] = txt

        # Nodes
        for node, (x, y) in POSITIONS.items():
            color = COL_START if node == self.start_node else COL_GOAL if node == self.goal_node else COL_DEFAULT
            
            # Glow / Pulse Ring
            glow_color = color if node in [self.start_node, self.goal_node] else BG_MAIN
            glow = self.canvas.create_oval(x - 30, y - 30, x + 30, y + 30, fill="", outline=glow_color, width=2, tags=("node_element", f"n_{node}"))
            self.glow_items[node] = glow
            
            oval = self.canvas.create_oval(x - 28, y - 28, x + 28, y + 28, fill=color, outline=BG_MAIN, width=4, tags=("node_element", f"n_{node}"))
            text = self.canvas.create_text(x, y, text=node, fill="white", font=("Segoe UI", 16, "bold"), tags=("node_element", f"n_{node}"))
            
            hx, hy = x + 24, y - 24
            badge_bg = self.canvas.create_oval(hx-12, hy-12, hx+12, hy+12, fill=BG_CARD, outline=ACCENT, width=2, tags=("node_element", f"n_{node}"))
            badge_txt = self.canvas.create_text(hx, hy, text=f"h={self.get_dynamic_heuristic(node)}", fill=FG_TEXT, font=("Segoe UI", 8, "bold"), tags=("node_element", f"n_{node}"))

            self.node_items[node] = oval
            self.text_items[node] = text
            self.heuristic_items[node] = badge_txt
            
            # Interactive Bindings
            self.canvas.tag_bind(f"n_{node}", "<ButtonPress-1>", lambda e, n=node: self.on_drag_start(e, n))
            self.canvas.tag_bind(f"n_{node}", "<B1-Motion>", self.on_drag_motion)
            self.canvas.tag_bind(f"n_{node}", "<ButtonRelease-1>", self.on_drag_stop)
            self.canvas.tag_bind(f"n_{node}", "<Button-3>", lambda e, n=node: self.set_start_node(n))
            self.canvas.tag_bind(f"n_{node}", "<Shift-ButtonPress-1>", lambda e, n=node: self.set_goal_node(n))
            self.canvas.tag_bind(f"n_{node}", "<Enter>", lambda e, n=node: self.on_hover(n, True))
            self.canvas.tag_bind(f"n_{node}", "<Leave>", lambda e, n=node: self.on_hover(n, False))

    # ---- INTERACTIVE BINDINGS ----
    def set_start_node(self, node):
        if self.running: return
        self._set_node_color(self.start_node, COL_DEFAULT)
        self.canvas.itemconfig(self.glow_items[self.start_node], outline=BG_MAIN)
        self.start_node = node
        self._set_node_color(self.start_node, COL_START)
        self.canvas.itemconfig(self.glow_items[self.start_node], outline=COL_START)
        self.update_all_heuristics_display()

    def set_goal_node(self, node):
        if self.running: return
        self._set_node_color(self.goal_node, COL_DEFAULT)
        self.canvas.itemconfig(self.glow_items[self.goal_node], outline=BG_MAIN)
        self.goal_node = node
        self._set_node_color(self.goal_node, COL_GOAL)
        self.canvas.itemconfig(self.glow_items[self.goal_node], outline=COL_GOAL)
        self.pulse_radius = 28
        self.update_all_heuristics_display()

    def on_hover(self, node, entering):
        if self.running: return
        color = COL_HOVER if entering else (COL_START if node == self.start_node else COL_GOAL if node == self.goal_node else COL_DEFAULT)
        self.canvas.itemconfig(self.node_items[node], fill=color)

    def on_drag_start(self, event, node):
        if self.running: return
        self.drag_data["node"] = node
        self.drag_data["x"] = event.x
        self.drag_data["y"] = event.y

    def on_drag_motion(self, event):
        if self.running or not self.drag_data["node"]: return
        dx = event.x - self.drag_data["x"]
        dy = event.y - self.drag_data["y"]
        node = self.drag_data["node"]
        
        self.canvas.move(f"n_{node}", dx, dy)
        
        ox, oy = POSITIONS[node]
        POSITIONS[node] = (ox + dx, oy + dy)
        
        for u, v in EDGES:
            if u == node or v == node:
                x1, y1 = POSITIONS[u]
                x2, y2 = POSITIONS[v]
                self.canvas.coords(self.edge_lines[(u, v)], x1, y1, x2, y2)
                if (u,v) in self.edge_labels:
                    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                    self.canvas.coords(self.edge_labels[(u,v)], mx, my)
                    self.canvas.coords(self.edge_label_bgs[(u,v)], mx-12, my-12, mx+12, my+12)

        self.drag_data["x"] = event.x
        self.drag_data["y"] = event.y
        self.update_all_heuristics_display()

    def on_drag_stop(self, event):
        self.drag_data["node"] = None
        self.update_all_heuristics_display()

    def _set_node_color(self, node, color):
        self.canvas.itemconfig(self.node_items[node], fill=color)

    def _highlight_path(self, path):
        if not path: return
        for n in path:
            self._set_node_color(n, COL_PATH)
        for u, v in zip(path, path[1:]):
            key = (u, v) if (u, v) in self.edge_lines else (v, u)
            if key in self.edge_lines:
                self.canvas.itemconfig(self.edge_lines[key], fill=COL_EDGE_PATH, width=6)
        self._set_node_color(self.start_node, COL_START)
        self._set_node_color(self.goal_node, COL_GOAL)

    def _reset_stats(self):
        for k in self.stat_labels:
            self.stat_labels[k].configure(text="\u2014", fg=COL_PATH)

    # ---------------------------------------------------------------- playback
    def _reset(self):
        self.running = False
        self.paused = False
        self.step_requested = False
        self.gen = None
        self._draw_graph()
        self._reset_stats()
        self.run_btn.configure(state="normal")
        self.pause_btn.configure(state="disabled", text="\u23F8 PAUSE")
        self.step_btn.configure(state="disabled")
        self.compare_btn.configure(state="normal")

    def _toggle_pause(self):
        if not self.running: return
        self.paused = not self.paused
        if self.paused:
            self.pause_btn.configure(text="\u25B6 RESUME")
            self.step_btn.configure(state="normal")
            self.stat_labels["Status"].configure(text="PAUSED", fg=COL_EXPANDING)
        else:
            self.pause_btn.configure(text="\u23F8 PAUSE")
            self.step_btn.configure(state="disabled")
            self.stat_labels["Status"].configure(text="SEARCHING...", fg=COL_EXPANDED)
            self._step()

    def _step_forward(self):
        if self.paused and self.running:
            self.step_requested = True
            self._step()

    def _make_generator(self):
        algo = self.algo_var.get()
        args = {"start": self.start_node, "goal": self.goal_node, "get_h": self.get_dynamic_heuristic,
                "limit": self.limit_var.get(), "max_depth": self.maxdepth_var.get()}
        if algo == "A* Search (AI)": return astar_gen(**args)
        if algo == "Greedy Best-First (AI)": return greedy_gen(**args)
        if algo == "BFS": return bfs_gen(**args)
        if algo == "DFS": return dfs_gen(**args)
        if algo == "UCS": return ucs_gen(**args)
        if algo == "DLS": return dls_gen(**args)
        if algo == "IDDFS": return iddfs_gen(**args)
        if algo == "Bidirectional": return bidirectional_gen(**args)

    def _run(self):
        if self.running: return
        self._draw_graph()
        self._reset_stats()
        
        self.gen = self._make_generator()
        self.running = True
        self.paused = False
        self.run_btn.configure(state="disabled")
        self.pause_btn.configure(state="normal", text="\u23F8 PAUSE")
        self.step_btn.configure(state="disabled")
        self.compare_btn.configure(state="disabled")
        self.stat_labels["Status"].configure(text="SEARCHING...", fg=COL_EXPANDED)
        
        self.start_time = time.perf_counter()
        self._step()

    def _step(self):
        if not self.running: return
        if self.paused and not self.step_requested: return
        self.step_requested = False
        
        try: event = next(self.gen)
        except StopIteration: self._end_execution(); return

        kind = event[0]
        if kind in ['expand', 'expand_f', 'expand_b']:
            node, count = event[1], event[2]
            color = COL_EXPANDING
            self._set_node_color(node, color)
            self.stat_labels["Nodes Expanded"].configure(text=str(count))
            settle_col = COL_EXPANDED_B if kind == 'expand_b' else COL_EXPANDED
            self.root.after(int(self.speed_var.get() * 0.55), lambda n=node: self._settle(n, settle_col))
        elif kind == 'limit_start':
            self.root.after(10, self._step)
            return
        elif kind == 'result':
            elapsed = (time.perf_counter() - self.start_time) * 1000
            path, cost, expanded = event[1], event[2], event[3]
            self._finish(path, cost, expanded, elapsed)
            self._end_execution()
            return

        if not self.paused: self.root.after(self.speed_var.get(), self._step)

    def _settle(self, node, color):
        if node not in (self.start_node, self.goal_node):
            self._set_node_color(node, color)
        else:
            self._set_node_color(node, COL_START if node == self.start_node else COL_GOAL)

    def _finish(self, path, cost, expanded, elapsed_ms):
        if path:
            self._highlight_path(path)
            self.stat_labels["Status"].configure(text="FOUND \u2713", fg=COL_START)
            self.stat_labels["Optimal Path"].configure(text=" \u2192 ".join(path))
            self.stat_labels["Cost"].configure(text=str(cost))
        else:
            self.stat_labels["Status"].configure(text="NOT FOUND \u2717", fg=COL_GOAL)
            self.stat_labels["Optimal Path"].configure(text="\u2014")
            self.stat_labels["Cost"].configure(text="\u2014")
            
        self.stat_labels["Nodes Expanded"].configure(text=str(expanded))
        self.stat_labels["Time Taken"].configure(text=f"{elapsed_ms:.1f} ms")

    def _end_execution(self):
        self.running = False
        self.run_btn.configure(state="normal")
        self.pause_btn.configure(state="disabled")
        self.step_btn.configure(state="disabled")
        self.compare_btn.configure(state="normal")

    # ---------------------------------------------------------------- compare
    def _compare_all(self):
        rows = []
        for algo in ALGORITHMS:
            t0 = time.perf_counter()
            self.algo_var.set(algo)
            gen = self._make_generator()
            result = None
            for event in gen:
                if event[0] == 'result': result = event
            elapsed = (time.perf_counter() - t0) * 1000
            path, cost, expanded = result[1], result[2], result[3]
            path_str = " \u2192 ".join(path) if path else "Not found"
            rows.append((algo, path_str, cost if cost is not None else "-", expanded, f"{elapsed:.3f}"))
        self._show_compare_window(rows)

    def _show_compare_window(self, rows):
        win = tk.Toplevel(self.root)
        win.title("AI Benchmark Tool")
        win.geometry("1000x420")
        win.configure(bg=BG_MAIN)
        ttk.Label(win, text="\U0001F4CA Interactive Algorithm Benchmark", style="Header.TLabel").pack(anchor="w", padx=20, pady=(20, 10))
        cols = ("Algorithm", "Optimal Path", "Cost", "Nodes Expanded", "Time (ms)")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (200, 260, 80, 150, 120)):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center" if c != "Optimal Path" else "w")
        for row in rows: tree.insert("", "end", values=row)
        tree.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)


def main():
    root = tk.Tk()
    app = AgentGUI(root)
    root.mainloop()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass