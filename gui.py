"""
gui.py  —  Rocket Simulation GUI
Dark-themed engineering cockpit.  Tabs: Configure → Run → Results → Compare

Run:   python gui.py
"""

import sys, os, threading, math, copy
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors

# ── Pull in sim modules from same directory ──────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atmosphere import Atmosphere
from aerodynamics import AeroModel
from geometry import (RocketGeometry, NoseCone, FinSet,
                      Protuberance, Parachute)
from motor import Motor
from rocket import Rocket

# ════════════════════════════════════════════════════════════════════════════
#  PALETTE
# ════════════════════════════════════════════════════════════════════════════
BG      = "#0f1117"   # near-black
PANEL   = "#1a1d27"   # card background
BORDER  = "#2a2d3a"   # subtle divider
TEXT    = "#e2e8f0"   # primary text
MUTED   = "#64748b"   # secondary / labels
AMBER   = "#f59e0b"   # accent / highlight
AMBER_D = "#d97706"   # hover amber
RED     = "#ef4444"   # error / sim curve
BLUE    = "#3b82f6"   # compare curve
GREEN   = "#10b981"   # good / stable
MONO    = "Consolas"
SANS    = "Segoe UI" if sys.platform == "win32" else "Helvetica Neue"

# matplotlib style
plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    BORDER,
    "axes.labelcolor":   MUTED,
    "axes.titlecolor":   TEXT,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        TEXT,
    "grid.color":        BORDER,
    "grid.linewidth":    0.6,
    "legend.facecolor":  PANEL,
    "legend.edgecolor":  BORDER,
    "legend.labelcolor": TEXT,
    "font.family":       "monospace",
})

# ════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════════════

def styled_entry(parent, textvariable, width=12, justify="right"):
    e = tk.Entry(parent, textvariable=textvariable, width=width,
                 bg=PANEL, fg=TEXT, insertbackground=AMBER,
                 relief="flat", bd=4, font=(MONO, 10),
                 highlightthickness=1, highlightcolor=AMBER,
                 highlightbackground=BORDER, justify=justify)
    return e

def styled_label(parent, text, font_size=10, color=MUTED, **kw):
    return tk.Label(parent, text=text, bg=BG, fg=color,
                    font=(SANS, font_size), **kw)

def section_label(parent, text):
    f = tk.Frame(parent, bg=BG)
    tk.Label(f, text=text, bg=BG, fg=AMBER,
             font=(SANS, 10, "bold")).pack(side="left")
    tk.Frame(f, bg=BORDER, height=1).pack(side="left", fill="x",
                                           expand=True, padx=(8, 0), pady=6)
    return f

def amber_button(parent, text, command, width=16):
    b = tk.Button(parent, text=text, command=command,
                  bg=AMBER, fg="#000000", activebackground=AMBER_D,
                  activeforeground="#000000", font=(SANS, 10, "bold"),
                  relief="flat", bd=0, padx=14, pady=6, cursor="hand2",
                  width=width)
    return b

def ghost_button(parent, text, command, width=14):
    b = tk.Button(parent, text=text, command=command,
                  bg=PANEL, fg=TEXT, activebackground=BORDER,
                  activeforeground=TEXT, font=(SANS, 10),
                  relief="flat", bd=0, padx=10, pady=5,
                  highlightthickness=1, highlightbackground=BORDER,
                  cursor="hand2", width=width)
    return b

def form_row(parent, label, var, unit="", width=10, choices=None):
    """Single label + input row inside a parent frame."""
    row = tk.Frame(parent, bg=BG)
    tk.Label(row, text=label, bg=BG, fg=MUTED,
             font=(SANS, 9), width=26, anchor="w").pack(side="left")
    if choices:
        om = ttk.Combobox(row, textvariable=var, values=choices,
                          width=width - 2, state="readonly",
                          font=(MONO, 10))
        om.pack(side="left", padx=(0, 4))
    else:
        styled_entry(row, var, width=width).pack(side="left", padx=(0, 4))
    if unit:
        tk.Label(row, text=unit, bg=BG, fg=MUTED,
                 font=(SANS, 9)).pack(side="left")
    return row

def scrollable_frame(parent):
    canvas = tk.Canvas(parent, bg=BG, highlightthickness=0)
    sb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
    inner = tk.Frame(canvas, bg=BG)
    inner.bind("<Configure>",
               lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=inner, anchor="nw")
    canvas.configure(yscrollcommand=sb.set)
    canvas.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    canvas.bind_all("<MouseWheel>",
                    lambda e: canvas.yview_scroll(-1*(e.delta//120), "units"))
    return inner

# ════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ════════════════════════════════════════════════════════════════════════════

class RocketApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Rocket Sim — Competition Edition")
        self.configure(bg=BG)
        self.geometry("1280x820")
        self.minsize(1000, 700)

        self._sim_log    = []
        self._sim_geom   = None
        self._compare_df = None   # loaded comparison CSV

        # Pre-initialize StringVars read before their widgets are created
        self._stab_var   = tk.StringVar(value="—")
        self._status_var = tk.StringVar(value="Ready")

        self._setup_styles()
        self._build_ui()

    # ── ttk style ────────────────────────────────────────────────────────────

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED,
                        padding=[16, 8], font=(SANS, 10),
                        borderwidth=0, focuscolor=BG)
        style.map("TNotebook.Tab",
                  background=[("selected", BG)],
                  foreground=[("selected", AMBER)])
        style.configure("TCombobox", fieldbackground=PANEL,
                        background=PANEL, foreground=TEXT,
                        arrowcolor=AMBER, borderwidth=0)
        style.map("TCombobox",
                  fieldbackground=[("readonly", PANEL)],
                  foreground=[("readonly", TEXT)])
        style.configure("TScrollbar", background=PANEL,
                        troughcolor=BG, arrowcolor=MUTED)

    # ── Top-level layout ─────────────────────────────────────────────────────

    def _build_ui(self):
        # Header bar
        hdr = tk.Frame(self, bg=PANEL, height=54)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="⬡  ROCKET SIM", bg=PANEL, fg=AMBER,
                 font=(SANS, 14, "bold")).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, textvariable=self._status_var, bg=PANEL, fg=MUTED,
                 font=(MONO, 10)).pack(side="right", padx=20)

        # Notebook
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=0, pady=0)

        self._tab_config  = tk.Frame(self.nb, bg=BG)
        self._tab_run     = tk.Frame(self.nb, bg=BG)
        self._tab_results = tk.Frame(self.nb, bg=BG)
        self._tab_compare = tk.Frame(self.nb, bg=BG)

        self.nb.add(self._tab_config,  text="  Configure  ")
        self.nb.add(self._tab_run,     text="  Run  ")
        self.nb.add(self._tab_results, text="  Results  ")
        self.nb.add(self._tab_compare, text="  Compare CSV  ")

        self._build_config_tab()
        self._build_run_tab()
        self._build_results_tab()
        self._build_compare_tab()

    # ════════════════════════════════════════════════════════════════════════
    #  TAB 1 — CONFIGURE
    # ════════════════════════════════════════════════════════════════════════

    def _build_config_tab(self):
        # Two-column layout: left = form, right = schematic preview
        left  = tk.Frame(self._tab_config, bg=BG)
        right = tk.Frame(self._tab_config, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        right.pack(side="right", fill="y", padx=(0, 16))

        scroll = scrollable_frame(left)
        p = scroll   # shorthand

        # ── Motor file ──────────────────────────────────────────────────────
        section_label(p, "MOTOR").pack(fill="x", padx=16, pady=(20, 4))

        mf = tk.Frame(p, bg=BG)
        mf.pack(fill="x", padx=16, pady=4)
        tk.Label(mf, text="Motor .eng file", bg=BG, fg=MUTED,
                 font=(SANS, 9), width=26, anchor="w").pack(side="left")
        self._motor_path = tk.StringVar(value="")
        tk.Entry(mf, textvariable=self._motor_path, width=28,
                 bg=PANEL, fg=TEXT, insertbackground=AMBER,
                 relief="flat", bd=4, font=(MONO, 9),
                 highlightthickness=1, highlightcolor=AMBER,
                 highlightbackground=BORDER).pack(side="left", padx=(0, 4))
        ghost_button(mf, "Browse…", self._browse_motor, width=8).pack(side="left")

        # ISP
        self._isp = tk.DoubleVar(value=220.0)
        form_row(p, "Specific impulse (Isp)", self._isp, "s").pack(
            fill="x", padx=16, pady=2)

        # ── Airframe ────────────────────────────────────────────────────────
        section_label(p, "AIRFRAME").pack(fill="x", padx=16, pady=(16, 4))

        self._body_length   = tk.DoubleVar(value=2.40)
        self._body_diameter = tk.DoubleVar(value=0.107)
        self._dry_mass      = tk.DoubleVar(value=8.6)
        self._cg_from_nose  = tk.DoubleVar(value=1.10)
        self._roughness     = tk.DoubleVar(value=3e-6)
        self._site_alt      = tk.DoubleVar(value=0.0)

        for label, var, unit in [
            ("Body length",             self._body_length,   "m"),
            ("Body diameter (OD)",      self._body_diameter, "m"),
            ("Dry mass (no prop)",      self._dry_mass,      "kg"),
            ("CG from nose (loaded)",   self._cg_from_nose,  "m"),
            ("Surface roughness Ra",    self._roughness,     "m"),
            ("Launch site alt (MSL)",   self._site_alt,      "m"),
        ]:
            form_row(p, label, var, unit).pack(fill="x", padx=16, pady=2)

        # ── Nose cone ───────────────────────────────────────────────────────
        section_label(p, "NOSE CONE").pack(fill="x", padx=16, pady=(16, 4))

        self._nose_shape  = tk.StringVar(value="ogive")
        self._nose_length = tk.DoubleVar(value=0.40)
        self._nose_mass   = tk.DoubleVar(value=0.30)

        form_row(p, "Shape", self._nose_shape,
                 choices=["ogive", "conical", "parabolic", "haack"],
                 width=12).pack(fill="x", padx=16, pady=2)
        form_row(p, "Length", self._nose_length, "m").pack(fill="x", padx=16, pady=2)
        form_row(p, "Mass",   self._nose_mass,   "kg").pack(fill="x", padx=16, pady=2)

        # ── Fins ────────────────────────────────────────────────────────────
        section_label(p, "FIN SET").pack(fill="x", padx=16, pady=(16, 4))

        self._fin_n          = tk.IntVar(value=4)
        self._fin_root       = tk.DoubleVar(value=0.250)
        self._fin_tip        = tk.DoubleVar(value=0.120)
        self._fin_span       = tk.DoubleVar(value=0.120)
        self._fin_sweep      = tk.DoubleVar(value=0.080)
        self._fin_thickness  = tk.DoubleVar(value=0.006)
        self._fin_xrle       = tk.DoubleVar(value=1.95)
        self._fin_mass       = tk.DoubleVar(value=0.50)
        self._fin_xsec       = tk.StringVar(value="airfoil")

        for label, var, unit, ch in [
            ("Number of fins",          self._fin_n,         "",   None),
            ("Root chord",              self._fin_root,      "m",  None),
            ("Tip chord",               self._fin_tip,       "m",  None),
            ("Span (body surf → tip)",  self._fin_span,      "m",  None),
            ("LE sweep offset",         self._fin_sweep,     "m",  None),
            ("Thickness",               self._fin_thickness, "m",  None),
            ("Root LE from nose tip",   self._fin_xrle,      "m",  None),
            ("Fin set mass",            self._fin_mass,      "kg", None),
            ("Cross-section",           self._fin_xsec,      "",
             ["rectangular", "rounded", "airfoil"]),
        ]:
            form_row(p, label, var, unit, choices=ch).pack(fill="x", padx=16, pady=2)

        # ── Protuberances ───────────────────────────────────────────────────
        section_label(p, "PROTUBERANCES (bolts, buttons, lugs)").pack(
            fill="x", padx=16, pady=(16, 4))

        self._prot_frame = tk.Frame(p, bg=BG)
        self._prot_frame.pack(fill="x", padx=16)
        self._prot_rows  = []

        # Default two rows
        self._add_protuberance_row(
            name="e-bay screws (#10)", count=4, area=2.83e-5, cd=1.17, intf=1.05)
        self._add_protuberance_row(
            name="rail buttons 1010",  count=2, area=4.50e-5, cd=0.70, intf=1.02)

        ghost_button(p, "+ Add protuberance",
                     self._add_protuberance_row, width=20).pack(
            padx=16, pady=(4, 2), anchor="w")

        # ── Parachutes ──────────────────────────────────────────────────────
        section_label(p, "PARACHUTES").pack(fill="x", padx=16, pady=(16, 4))

        # Drogue
        self._drogue_dia   = tk.DoubleVar(value=0.457)
        self._drogue_cd    = tk.DoubleVar(value=0.97)
        tk.Label(p, text="Drogue (deploys at apogee)", bg=BG,
                 fg=MUTED, font=(SANS, 9, "italic")).pack(
            anchor="w", padx=16)
        form_row(p, "Drogue diameter",    self._drogue_dia, "m").pack(
            fill="x", padx=16, pady=2)
        form_row(p, "Drogue Cd",          self._drogue_cd,  "").pack(
            fill="x", padx=16, pady=2)

        # Main
        self._main_dia    = tk.DoubleVar(value=1.219)
        self._main_cd     = tk.DoubleVar(value=0.97)
        self._main_alt    = tk.DoubleVar(value=300.0)
        tk.Label(p, text="Main (deploys at altitude)", bg=BG,
                 fg=MUTED, font=(SANS, 9, "italic")).pack(
            anchor="w", padx=16, pady=(8, 0))
        form_row(p, "Main diameter",      self._main_dia,  "m").pack(
            fill="x", padx=16, pady=2)
        form_row(p, "Main Cd",            self._main_cd,   "").pack(
            fill="x", padx=16, pady=2)
        form_row(p, "Deploy altitude AGL", self._main_alt, "m").pack(
            fill="x", padx=16, pady=2)

        # ── Launch conditions ───────────────────────────────────────────────
        section_label(p, "LAUNCH CONDITIONS").pack(fill="x", padx=16, pady=(16, 4))

        self._rail_length  = tk.DoubleVar(value=5.0)
        self._wind_speed   = tk.DoubleVar(value=0.0)
        self._wind_dir     = tk.DoubleVar(value=270.0)
        self._dt           = tk.DoubleVar(value=0.005)

        for label, var, unit in [
            ("Launch rail length",  self._rail_length, "m"),
            ("Wind speed (surface)",self._wind_speed,  "m/s"),
            ("Wind from (met deg)", self._wind_dir,    "°"),
            ("Time step (dt)",      self._dt,          "s"),
        ]:
            form_row(p, label, var, unit).pack(fill="x", padx=16, pady=2)

        # Spacer + save/load
        tk.Frame(p, bg=BG, height=20).pack()
        btnf = tk.Frame(p, bg=BG)
        btnf.pack(padx=16, pady=8, anchor="w")
        amber_button(btnf, "▶  Run Simulation",
                     self._run_simulation, width=18).pack(side="left", padx=(0, 8))
        ghost_button(btnf, "↻ Reset Defaults",
                     self._reset_defaults, width=14).pack(side="left")
        tk.Frame(p, bg=BG, height=30).pack()

        # ── Right: schematic (canvas) ────────────────────────────────────────
        self._schema_canvas = tk.Canvas(right, bg=BG, width=220, height=500,
                                         highlightthickness=0)
        self._schema_canvas.pack(pady=20)
        self._draw_schematic()

        # Stability readout
        tk.Label(right, textvariable=self._stab_var, bg=BG, fg=GREEN,
                 font=(MONO, 11, "bold")).pack(pady=4)
        tk.Label(right, text="Stability margin (cal)", bg=BG, fg=MUTED,
                 font=(SANS, 9)).pack()

        ghost_button(right, "↻ Update preview",
                     self._update_preview, width=16).pack(pady=12)

    def _add_protuberance_row(self, name="", count=1, area=2.83e-5,
                               cd=1.17, intf=1.05):
        row = tk.Frame(self._prot_frame, bg=PANEL, pady=4, padx=6)
        row.pack(fill="x", pady=2)

        n_var    = tk.StringVar(value=name)
        cnt_var  = tk.IntVar(value=count)
        area_var = tk.DoubleVar(value=area)
        cd_var   = tk.DoubleVar(value=cd)
        if_var   = tk.DoubleVar(value=intf)

        tk.Label(row, text="Name", bg=PANEL, fg=MUTED, font=(SANS, 8)).grid(
            row=0, column=0, sticky="w")
        tk.Entry(row, textvariable=n_var, width=16, bg=BG, fg=TEXT,
                 insertbackground=AMBER, relief="flat", bd=2,
                 font=(MONO, 9)).grid(row=1, column=0, padx=(0, 4))

        for col, (lbl, v, w) in enumerate([
            ("Count", cnt_var, 4),
            ("Area m²", area_var, 8),
            ("Cd", cd_var, 5),
            ("Intf×", if_var, 5),
        ], start=1):
            tk.Label(row, text=lbl, bg=PANEL, fg=MUTED,
                     font=(SANS, 8)).grid(row=0, column=col, sticky="w")
            tk.Entry(row, textvariable=v, width=w, bg=BG, fg=TEXT,
                     insertbackground=AMBER, relief="flat", bd=2,
                     font=(MONO, 9), justify="right").grid(
                row=1, column=col, padx=(0, 4))

        def _remove():
            self._prot_rows.remove(entry)
            row.destroy()

        tk.Button(row, text="✕", command=_remove, bg=PANEL, fg=RED,
                  relief="flat", font=(SANS, 9), bd=0, cursor="hand2").grid(
            row=0, column=5, rowspan=2, padx=4)

        entry = (n_var, cnt_var, area_var, cd_var, if_var)
        self._prot_rows.append(entry)

    def _browse_motor(self):
        path = filedialog.askopenfilename(
            title="Select motor .eng file",
            filetypes=[("RASP engine files", "*.eng"), ("All files", "*.*")])
        if path:
            self._motor_path.set(path)

    def _reset_defaults(self):
        self._body_length.set(2.40);  self._body_diameter.set(0.107)
        self._dry_mass.set(8.6);      self._cg_from_nose.set(1.10)
        self._roughness.set(3e-6);    self._site_alt.set(0.0)
        self._nose_shape.set("ogive"); self._nose_length.set(0.40)
        self._nose_mass.set(0.30)
        self._fin_n.set(4);           self._fin_root.set(0.250)
        self._fin_tip.set(0.120);     self._fin_span.set(0.120)
        self._fin_sweep.set(0.080);   self._fin_thickness.set(0.006)
        self._fin_xrle.set(1.95);     self._fin_mass.set(0.50)
        self._fin_xsec.set("airfoil")
        self._drogue_dia.set(0.457);  self._drogue_cd.set(0.97)
        self._main_dia.set(1.219);    self._main_cd.set(0.97)
        self._main_alt.set(300.0)
        self._rail_length.set(5.0);   self._wind_speed.set(0.0)
        self._wind_dir.set(270.0);    self._dt.set(0.005)
        self._isp.set(220.0)
        self._draw_schematic()

    def _update_preview(self):
        self._draw_schematic()

    def _draw_schematic(self):
        c = self._schema_canvas
        c.delete("all")
        W, H = 220, 500
        cx = W // 2

        try:
            L    = self._body_length.get()
            D    = self._body_diameter.get()
            NL   = self._nose_length.get()
            FR   = self._fin_root.get()
            FT   = self._fin_tip.get()
            FSPAN= self._fin_span.get()
            FSW  = self._fin_sweep.get()
            XRLE = self._fin_xrle.get()
        except Exception:
            return

        # Scale to fit
        scale = min((H - 60) / L, (W // 2 - 20) / (D / 2 + FSPAN)) * 0.9
        body_px  = int(L * scale)
        body_r   = max(4, int(D / 2 * scale))
        nose_px  = int(NL * scale)
        top_y    = 30

        # Body
        c.create_rectangle(cx - body_r, top_y + nose_px,
                            cx + body_r, top_y + body_px,
                            fill=PANEL, outline=AMBER, width=2)

        # Nose (ogive approximation as triangle+arc)
        c.create_polygon(cx, top_y,
                         cx - body_r, top_y + nose_px,
                         cx + body_r, top_y + nose_px,
                         fill="#334155", outline=AMBER, width=2, smooth=True)

        # Fins
        fspan_px = int(FSPAN * scale)
        fr_px    = int(FR * scale)
        ft_px    = int(FT * scale)
        fsw_px   = int(FSW * scale)
        xrle_px  = int(XRLE * scale)

        # Left fin
        x0 = cx - body_r
        fy = top_y + xrle_px
        c.create_polygon(x0, fy,
                         x0 - fsw_px, fy + ft_px,
                         x0 - fspan_px - fsw_px, fy + ft_px,
                         x0 - fspan_px, fy + fr_px,
                         x0, fy + fr_px,
                         fill="#1e3a5f", outline=BLUE, width=1.5, smooth=False)
        # Right fin (mirror)
        x1 = cx + body_r
        c.create_polygon(x1, fy,
                         x1 + fsw_px, fy + ft_px,
                         x1 + fspan_px + fsw_px, fy + ft_px,
                         x1 + fspan_px, fy + fr_px,
                         x1, fy + fr_px,
                         fill="#1e3a5f", outline=BLUE, width=1.5, smooth=False)

        # Dimension labels
        c.create_text(cx, top_y - 10, text=f"L={L:.2f}m  D={int(D*1000)}mm",
                      fill=MUTED, font=(MONO, 8))

        # Stability
        try:
            geom = self._build_geom()
            sm = geom.stability_margin_calibres(self._cg_from_nose.get())
            color = GREEN if sm >= 1.5 else (AMBER if sm >= 1.0 else RED)
            self._stab_var.set(f"{sm:.2f} cal")
            c.itemconfig("all")   # trigger redraw
            # Patch label colour
            for widget in self._tab_config.winfo_children():
                pass   # can't easily reach the label; handled via StringVar
        except Exception:
            self._stab_var.set("—")

    # ════════════════════════════════════════════════════════════════════════
    #  BUILD GEOMETRY OBJECT
    # ════════════════════════════════════════════════════════════════════════

    def _build_geom(self):
        prots = []
        for (n_v, cnt_v, area_v, cd_v, if_v) in self._prot_rows:
            try:
                prots.append(Protuberance(
                    name=n_v.get(), count=cnt_v.get(),
                    frontal_area_m2=area_v.get(),
                    Cd_protuberance=cd_v.get(),
                    interference_factor=if_v.get()))
            except Exception:
                pass

        return RocketGeometry(
            name="GUI Rocket",
            body_length=self._body_length.get(),
            body_diameter=self._body_diameter.get(),
            nose=NoseCone(
                shape=self._nose_shape.get(),
                length=self._nose_length.get(),
                base_diameter=self._body_diameter.get(),
                mass_kg=self._nose_mass.get()),
            fins=FinSet(
                n=self._fin_n.get(),
                root_chord=self._fin_root.get(),
                tip_chord=self._fin_tip.get(),
                span=self._fin_span.get(),
                sweep_le=self._fin_sweep.get(),
                thickness=self._fin_thickness.get(),
                cross_section=self._fin_xsec.get(),
                x_root_le=self._fin_xrle.get(),
                mass_kg=self._fin_mass.get()),
            dry_mass_kg=self._dry_mass.get(),
            CG_from_nose_m=self._cg_from_nose.get(),
            protuberances=prots,
            parachutes=[
                Parachute("drogue", Cd=self._drogue_cd.get(),
                          diameter=self._drogue_dia.get(),
                          deploy_event="apogee"),
                Parachute("main", Cd=self._main_cd.get(),
                          diameter=self._main_dia.get(),
                          deploy_event="altitude",
                          deploy_altitude_m=self._main_alt.get()),
            ],
            launch_site_altitude_msl=self._site_alt.get(),
            surface_roughness_m=self._roughness.get(),
        )

    # ════════════════════════════════════════════════════════════════════════
    #  TAB 2 — RUN
    # ════════════════════════════════════════════════════════════════════════

    def _build_run_tab(self):
        top = tk.Frame(self._tab_run, bg=BG)
        top.pack(fill="x", padx=20, pady=16)

        tk.Label(top, text="Preflight summary", bg=BG, fg=AMBER,
                 font=(SANS, 11, "bold")).pack(anchor="w")

        self._preflight_text = tk.Text(top, bg=PANEL, fg=TEXT,
                                        font=(MONO, 10), height=10,
                                        relief="flat", bd=8,
                                        highlightthickness=1,
                                        highlightbackground=BORDER,
                                        state="disabled")
        self._preflight_text.pack(fill="x", pady=8)

        btn_row = tk.Frame(self._tab_run, bg=BG)
        btn_row.pack(padx=20, anchor="w")
        amber_button(btn_row, "▶  Run Simulation",
                     self._run_simulation, width=20).pack(side="left", padx=(0, 12))
        ghost_button(btn_row, "Compute preflight",
                     self._compute_preflight, width=16).pack(side="left")

        # Progress / live altitude ticker
        self._progress_var = tk.DoubleVar(value=0)
        pb = ttk.Progressbar(self._tab_run, variable=self._progress_var,
                              maximum=100, mode="determinate", length=400)
        pb.pack(padx=20, pady=12, anchor="w")

        self._run_log = tk.Text(self._tab_run, bg=PANEL, fg=TEXT,
                                 font=(MONO, 9), height=14,
                                 relief="flat", bd=8,
                                 highlightthickness=1,
                                 highlightbackground=BORDER,
                                 state="disabled")
        self._run_log.pack(fill="both", expand=True, padx=20, pady=(0, 16))

    def _log_run(self, msg):
        self._run_log.configure(state="normal")
        self._run_log.insert("end", msg + "\n")
        self._run_log.see("end")
        self._run_log.configure(state="disabled")

    def _compute_preflight(self):
        try:
            geom = self._build_geom()
        except Exception as e:
            messagebox.showerror("Config error", str(e))
            return

        motor_path = self._motor_path.get()
        motor_info = ""
        if motor_path and os.path.exists(motor_path):
            try:
                m = Motor.load_from_eng(motor_path)
                T_max = float(np.max(m.thrusts))
                m0    = geom.dry_mass_kg + m.prop_mass
                motor_info = (f"Motor:       {m.name}\n"
                              f"Total impulse:{m.total_impulse:.0f} N·s\n"
                              f"Avg thrust:  {m.avg_thrust:.0f} N\n"
                              f"Burn time:   {m.burn_time:.2f} s\n"
                              f"Prop mass:   {m.prop_mass:.3f} kg\n"
                              f"T/W (launch):{T_max / (m0*9.81):.2f}\n")
            except Exception as e:
                motor_info = f"Motor error: {e}\n"
        else:
            motor_info = "No motor file loaded.\n"

        sm = geom.stability_margin_calibres(self._cg_from_nose.get())
        cp = geom.barrowman_CP()
        stab_flag = "✓ STABLE" if sm >= 1.5 else ("⚠ MARGINAL" if sm >= 1.0 else "✗ UNSTABLE")

        summary = (
            f"{'='*52}\n"
            f"  PREFLIGHT — {geom.name}\n"
            f"{'='*52}\n"
            f"Body:        {geom.body_length:.2f} m × {geom.body_diameter*1000:.0f} mm\n"
            f"Dry mass:    {geom.dry_mass_kg:.2f} kg\n"
            f"CG loaded:   {self._cg_from_nose.get():.3f} m from nose\n"
            f"CP (Barrowman):{cp:.3f} m from nose\n"
            f"Stability:   {sm:.2f} cal  {stab_flag}\n"
            f"Protuberances: {len(geom.protuberances)} items\n"
            f"\n{motor_info}"
            f"{'='*52}\n"
        )

        self._preflight_text.configure(state="normal")
        self._preflight_text.delete("1.0", "end")
        self._preflight_text.insert("end", summary)
        self._preflight_text.configure(state="disabled")

    def _run_simulation(self):
        motor_path = self._motor_path.get()
        if not motor_path or not os.path.exists(motor_path):
            messagebox.showerror("No motor file",
                                 "Please select a .eng motor file in Configure.")
            return
        try:
            geom  = self._build_geom()
            motor = Motor.load_from_eng(motor_path)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self._compute_preflight()
        self.nb.select(1)   # stay on run tab
        self._progress_var.set(0)
        self._run_log.configure(state="normal")
        self._run_log.delete("1.0", "end")
        self._run_log.configure(state="disabled")
        self._status_var.set("Simulating…")

        def _worker():
            rocket = Rocket(
                geom=geom, motor=motor,
                Isp=self._isp.get(),
                launch_rail_length=self._rail_length.get(),
                wind_speed_mps=self._wind_speed.get(),
                wind_direction_deg=self._wind_dir.get())

            dt      = self._dt.get()
            MAX_T   = 400.0
            tick    = 0
            last_pct= 0

            while rocket.time < MAX_T:
                rocket.update(dt)
                tick += 1

                # Log every ~1 s
                if tick % max(1, int(1.0 / dt)) == 0:
                    alt  = rocket.position[2]
                    spd  = float(np.linalg.norm(rocket.velocity))
                    chutes = ", ".join(c.name for c in rocket._deployed_chutes) or "none"
                    self.after(0, self._log_run,
                               f"t={rocket.time:6.1f}s  alt={alt:7.1f}m  "
                               f"v={spd:6.1f}m/s  chutes={chutes}")

                    # Progress: based on apogee estimate
                    if not rocket._apogee_reached:
                        pct = min(48, tick * dt / max(motor.burn_time, 1) * 40)
                    else:
                        pct = min(98, 50 + rocket.time / MAX_T * 50)
                    if pct > last_pct:
                        last_pct = pct
                        self.after(0, self._progress_var.set, pct)

                if rocket.position[2] <= 0.0 and rocket.time > 2.0:
                    break

            self._sim_log  = rocket.log
            self._sim_geom = geom
            self.after(0, self._sim_done, rocket)

        threading.Thread(target=_worker, daemon=True).start()

    def _sim_done(self, rocket):
        self._progress_var.set(100)
        log = self._sim_log
        alts  = [s['altitude'] for s in log]
        machs = [s['Mach']     for s in log]
        self._log_run(
            f"\n{'='*52}\n"
            f"  DONE — Apogee {max(alts):.0f} m ({max(alts)/0.3048:.0f} ft)\n"
            f"  Max Mach {max(machs):.3f}   Flight time {rocket.time:.1f} s\n"
            f"{'='*52}")
        self._status_var.set(
            f"Done  |  Apogee {max(alts):.0f} m  |  Mach {max(machs):.3f}")
        self._build_results_plots()
        self.nb.select(2)

    # ════════════════════════════════════════════════════════════════════════
    #  TAB 3 — RESULTS
    # ════════════════════════════════════════════════════════════════════════

    def _build_results_tab(self):
        self._results_fig = Figure(figsize=(12, 8), dpi=96)
        self._results_canvas = FigureCanvasTkAgg(
            self._results_fig, master=self._tab_results)
        self._results_canvas.get_tk_widget().pack(fill="both", expand=True,
                                                   padx=8, pady=8)
        btn = tk.Frame(self._tab_results, bg=BG)
        btn.pack(fill="x", padx=12, pady=4)
        ghost_button(btn, "Export PNG",
                     self._export_png, width=12).pack(side="right")
        ghost_button(btn, "Export CSV",
                     self._export_csv, width=12).pack(side="right", padx=4)

    def _build_results_plots(self):
        if not self._sim_log:
            return
        log = self._sim_log
        times = np.array([s['time']     for s in log])
        alts  = np.array([s['altitude'] for s in log])
        spds  = np.array([s['speed']    for s in log])
        machs = np.array([s['Mach']     for s in log])
        SMs   = np.array([s['SM']       for s in log])
        props = np.array([s['prop_mass']for s in log])
        dry   = self._sim_geom.dry_mass_kg

        # Cd breakdown
        aero = AeroModel(self._sim_geom)
        atm  = Atmosphere(self._sim_geom.launch_site_altitude_msl)
        cd_nose=[];cd_body=[];cd_fins=[];cd_base=[];cd_prot=[];cd_wave=[]
        for s in log:
            alt = s['altitude']; spd = s['speed']; M = s['Mach']
            rho = atm.density(alt)
            mu  = atm.dynamic_viscosity(alt)
            Re  = rho*spd*self._sim_geom.body_length/mu if mu>0 and spd>0 else 0
            bd  = aero.total_Cd(M, Re)
            cd_nose.append(bd['nose']); cd_body.append(bd['body_friction'])
            cd_fins.append(bd['fin_friction']+bd['fin_pressure'])
            cd_base.append(bd['base']); cd_prot.append(bd['protuberances'])
            cd_wave.append(bd['wave'])

        fig = self._results_fig
        fig.clear()
        gs  = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.38,
                               left=0.07, right=0.97, top=0.93, bottom=0.06)

        # 1. Altitude — Mach-colored line
        ax1 = fig.add_subplot(gs[0, :2])
        pts = np.array([times, alts]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        norm = mcolors.Normalize(vmin=0, vmax=max(machs.max(), 0.1))
        lc   = LineCollection(segs, cmap="plasma", norm=norm, linewidth=2)
        lc.set_array(machs[:-1])
        ax1.add_collection(lc)
        ax1.set_xlim(times[0], times[-1])
        ax1.set_ylim(0, alts.max() * 1.08)
        fig.colorbar(lc, ax=ax1, label="Mach", pad=0.01)
        ax1.set_title("Altitude  (color = Mach)", fontsize=9)
        ax1.set_xlabel("Time (s)", fontsize=8)
        ax1.set_ylabel("Altitude (m)", fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 2. Speed
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.plot(times, spds, color=AMBER, lw=1.6)
        ax2.set_title("Speed", fontsize=9)
        ax2.set_xlabel("Time (s)", fontsize=8)
        ax2.set_ylabel("m/s", fontsize=8)
        ax2.grid(True, alpha=0.3)

        # 3. Cd breakdown (stacked area)
        ax3 = fig.add_subplot(gs[1, :2])
        ax3.stackplot(times,
                      cd_nose, cd_body, cd_fins, cd_base, cd_prot, cd_wave,
                      labels=["Nose","Body","Fins","Base","Protuberances","Wave"],
                      colors=["#3b82f6","#8b5cf6","#10b981",
                               "#f59e0b","#ef4444","#e2e8f0"],
                      alpha=0.82)
        ax3.legend(fontsize=6, loc="upper right")
        ax3.set_title("Cd breakdown", fontsize=9)
        ax3.set_xlabel("Time (s)", fontsize=8)
        ax3.set_ylabel("Cd", fontsize=8)
        ax3.grid(True, alpha=0.3)

        # 4. Stability margin
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.plot(times, SMs, color=GREEN, lw=1.6)
        ax4.axhline(1.5, color=AMBER, ls="--", lw=1, label="1.5 cal min")
        ax4.set_title("Stability margin", fontsize=9)
        ax4.set_xlabel("Time (s)", fontsize=8)
        ax4.set_ylabel("Calibres", fontsize=8)
        ax4.legend(fontsize=7)
        ax4.grid(True, alpha=0.3)

        # 5. Mass
        ax5 = fig.add_subplot(gs[2, 0])
        ax5.stackplot(times, [dry]*len(times), props,
                      labels=["Dry","Propellant"],
                      colors=["#64748b", AMBER], alpha=0.85)
        ax5.set_title("Mass", fontsize=9)
        ax5.set_xlabel("Time (s)", fontsize=8)
        ax5.set_ylabel("kg", fontsize=8)
        ax5.legend(fontsize=7)
        ax5.grid(True, alpha=0.3)

        # 6. Mach
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.plot(times, machs, color="#a78bfa", lw=1.6)
        ax6.axhline(1.0, color=MUTED, ls=":", lw=1)
        ax6.set_title("Mach number", fontsize=9)
        ax6.set_xlabel("Time (s)", fontsize=8)
        ax6.set_ylabel("Mach", fontsize=8)
        ax6.grid(True, alpha=0.3)

        # 7. Summary stats box
        ax7 = fig.add_subplot(gs[2, 2])
        ax7.axis("off")
        max_alt = alts.max()
        summary = (
            f"Apogee\n{max_alt:.0f} m\n{max_alt/0.3048:.0f} ft\n\n"
            f"Max speed\n{spds.max():.0f} m/s\n\n"
            f"Max Mach\n{machs.max():.3f}\n\n"
            f"Min stab\n{SMs.min():.2f} cal"
        )
        ax7.text(0.5, 0.5, summary, transform=ax7.transAxes,
                 ha="center", va="center", fontsize=10,
                 color=TEXT, fontfamily="monospace",
                 bbox=dict(facecolor=PANEL, edgecolor=AMBER,
                           boxstyle="round,pad=0.8"))

        self._results_canvas.draw()

    def _export_png(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile="simulation_results.png")
        if path:
            self._results_fig.savefig(path, dpi=150, bbox_inches="tight",
                                       facecolor=BG)
            self._status_var.set(f"Saved {os.path.basename(path)}")

    def _export_csv(self):
        if not self._sim_log:
            messagebox.showinfo("No data", "Run a simulation first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile="simulation_output.csv")
        if not path:
            return
        import csv
        keys = ["time","altitude","speed","Mach","prop_mass","mass","CG","SM"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys,
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(self._sim_log)
        self._status_var.set(f"Exported {os.path.basename(path)}")

    # ════════════════════════════════════════════════════════════════════════
    #  TAB 4 — COMPARE CSV
    # ════════════════════════════════════════════════════════════════════════

    def _build_compare_tab(self):
        # Split: top = controls, bottom = plot
        ctrl = tk.Frame(self._tab_compare, bg=BG)
        ctrl.pack(fill="x", padx=16, pady=12)

        tk.Label(ctrl, text="Load a CSV to compare against simulation",
                 bg=BG, fg=AMBER, font=(SANS, 11, "bold")).pack(anchor="w")
        tk.Label(ctrl,
                 text="Works with flight-computer exports (AltusMetrum, RRC3, Eggtimer…),\n"
                      "OpenRocket CSV exports, RASAero exports, or any custom CSV.",
                 bg=BG, fg=MUTED, font=(SANS, 9)).pack(anchor="w", pady=(2, 8))

        # File row
        frow = tk.Frame(ctrl, bg=BG)
        frow.pack(fill="x", pady=4)
        self._cmp_path = tk.StringVar(value="")
        tk.Entry(frow, textvariable=self._cmp_path, width=46,
                 bg=PANEL, fg=TEXT, insertbackground=AMBER,
                 relief="flat", bd=4, font=(MONO, 9),
                 highlightthickness=1, highlightcolor=AMBER,
                 highlightbackground=BORDER).pack(side="left", padx=(0, 6))
        ghost_button(frow, "Browse CSV…", self._browse_compare_csv, width=12).pack(side="left")
        amber_button(frow, "Load & Preview", self._load_compare_csv, width=14).pack(
            side="left", padx=(6, 0))

        # Column mapping (shown after load)
        self._cmp_map_frame = tk.Frame(ctrl, bg=BG)
        self._cmp_map_frame.pack(fill="x", pady=8)

        tk.Label(self._cmp_map_frame,
                 text="Map CSV columns → channels  (leave blank to skip)",
                 bg=BG, fg=MUTED, font=(SANS, 9, "italic")).grid(
            row=0, column=0, columnspan=6, sticky="w", pady=(0, 6))

        self._cmp_cols = []   # will be populated after load
        self._cmp_time_var  = tk.StringVar()
        self._cmp_alt_var   = tk.StringVar()
        self._cmp_vel_var   = tk.StringVar()
        self._cmp_mach_var  = tk.StringVar()
        self._cmp_cd_var    = tk.StringVar()
        self._cmp_thrust_var= tk.StringVar()

        self._cmp_label = tk.StringVar(value="Comparison data")
        self._cmp_source_label = tk.Label(self._cmp_map_frame,
                                           text="Source label:", bg=BG, fg=MUTED,
                                           font=(SANS, 9))
        self._cmp_source_label.grid(row=1, column=0, sticky="w", padx=(0,4))
        tk.Entry(self._cmp_map_frame, textvariable=self._cmp_label, width=20,
                 bg=PANEL, fg=TEXT, insertbackground=AMBER,
                 relief="flat", bd=4, font=(MONO, 9),
                 highlightthickness=1, highlightbackground=BORDER).grid(
            row=1, column=1, sticky="w", padx=(0, 16))

        # Unit selector for altitude
        self._cmp_alt_unit = tk.StringVar(value="m")
        tk.Label(self._cmp_map_frame, text="Alt unit:", bg=BG, fg=MUTED,
                 font=(SANS, 9)).grid(row=1, column=2, sticky="w")
        ttk.Combobox(self._cmp_map_frame, textvariable=self._cmp_alt_unit,
                     values=["m", "ft"], width=5, state="readonly",
                     font=(MONO, 9)).grid(row=1, column=3, padx=(0, 16))

        # Velocity unit
        self._cmp_vel_unit = tk.StringVar(value="m/s")
        tk.Label(self._cmp_map_frame, text="Vel unit:", bg=BG, fg=MUTED,
                 font=(SANS, 9)).grid(row=1, column=4, sticky="w")
        ttk.Combobox(self._cmp_map_frame, textvariable=self._cmp_vel_unit,
                     values=["m/s", "ft/s", "mph", "km/h"], width=7,
                     state="readonly", font=(MONO, 9)).grid(row=1, column=5)

        # Time offset
        self._cmp_t0 = tk.DoubleVar(value=0.0)
        tk.Label(self._cmp_map_frame, text="Time offset (s):", bg=BG,
                 fg=MUTED, font=(SANS, 9)).grid(row=2, column=0, sticky="w", pady=(6,0))
        tk.Entry(self._cmp_map_frame, textvariable=self._cmp_t0, width=8,
                 bg=PANEL, fg=TEXT, insertbackground=AMBER,
                 relief="flat", bd=4, font=(MONO, 9),
                 highlightthickness=1, highlightbackground=BORDER).grid(
            row=2, column=1, sticky="w", pady=(6,0))

        # Channel dropdowns — built after CSV load
        self._cmp_combo_frame = tk.Frame(ctrl, bg=BG)
        self._cmp_combo_frame.pack(fill="x")

        # Plot + error button row
        brow2 = tk.Frame(ctrl, bg=BG)
        brow2.pack(fill="x", pady=8)
        amber_button(brow2, "↺  Plot Comparison",
                     self._plot_comparison, width=18).pack(side="left", padx=(0, 8))
        ghost_button(brow2, "Compute Error Metrics",
                     self._compute_errors, width=18).pack(side="left")

        # Error metrics text
        self._err_var = tk.StringVar(value="")
        tk.Label(ctrl, textvariable=self._err_var, bg=BG, fg=GREEN,
                 font=(MONO, 9), justify="left").pack(anchor="w")

        # Plot area
        self._cmp_fig = Figure(figsize=(12, 6.5), dpi=96)
        self._cmp_canvas = FigureCanvasTkAgg(
            self._cmp_fig, master=self._tab_compare)
        self._cmp_canvas.get_tk_widget().pack(fill="both", expand=True,
                                               padx=8, pady=(0, 8))

    def _browse_compare_csv(self):
        path = filedialog.askopenfilename(
            title="Select comparison CSV",
            filetypes=[("CSV files", "*.csv *.CSV"), ("All files", "*.*")])
        if path:
            self._cmp_path.set(path)

    def _load_compare_csv(self):
        import pandas as pd
        path = self._cmp_path.get()
        if not path or not os.path.exists(path):
            messagebox.showerror("Error", "File not found.")
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("CSV error", str(e))
            return

        self._compare_df = df
        cols = ["(none)"] + list(df.columns)

        # Clear and rebuild combo frame
        for w in self._cmp_combo_frame.winfo_children():
            w.destroy()

        channels = [
            ("Time column",    self._cmp_time_var),
            ("Altitude col",   self._cmp_alt_var),
            ("Velocity col",   self._cmp_vel_var),
            ("Mach col",       self._cmp_mach_var),
            ("Cd col",         self._cmp_cd_var),
            ("Thrust col",     self._cmp_thrust_var),
        ]

        for i, (lbl, var) in enumerate(channels):
            c = i % 3
            r = i // 3
            frm = tk.Frame(self._cmp_combo_frame, bg=BG)
            frm.grid(row=r, column=c, padx=(0, 16), pady=3, sticky="w")
            tk.Label(frm, text=lbl, bg=BG, fg=MUTED,
                     font=(SANS, 9)).pack(anchor="w")
            cb = ttk.Combobox(frm, textvariable=var, values=cols,
                               width=20, state="readonly", font=(MONO, 9))
            cb.pack()

        # Auto-detect common column names
        def _try(var, *candidates):
            for c in candidates:
                for col in df.columns:
                    if c.lower() in col.lower():
                        var.set(col)
                        return

        _try(self._cmp_time_var,   "time", "t(", "t ")
        _try(self._cmp_alt_var,    "altitude", "alt", "height", "apogee")
        _try(self._cmp_vel_var,    "velocity", "vel", "speed")
        _try(self._cmp_mach_var,   "mach")
        _try(self._cmp_cd_var,     " cd", "drag coef")
        _try(self._cmp_thrust_var, "thrust", "force")

        self._status_var.set(
            f"Loaded {os.path.basename(path)}  —  {len(df)} rows, {len(df.columns)} cols")
        messagebox.showinfo("CSV loaded",
                            f"Loaded {len(df)} rows × {len(df.columns)} columns.\n"
                            f"Columns: {', '.join(df.columns[:8])}{'…' if len(df.columns)>8 else ''}\n\n"
                            "Map columns above, then click 'Plot Comparison'.")

    def _get_compare_series(self, df, var, unit_var=None):
        """Extract a numpy array from df column, applying unit conversion."""
        col = var.get()
        if not col or col == "(none)" or col not in df.columns:
            return None
        arr = df[col].values.astype(float)

        if unit_var is not None:
            unit = unit_var.get()
            if unit == "ft":
                arr = arr * 0.3048
            elif unit == "ft/s":
                arr = arr * 0.3048
            elif unit == "mph":
                arr = arr * 0.44704
            elif unit == "km/h":
                arr = arr / 3.6

        return arr

    def _plot_comparison(self):
        if self._compare_df is None:
            messagebox.showinfo("No CSV", "Load a comparison CSV first.")
            return
        if not self._sim_log:
            messagebox.showinfo("No simulation", "Run a simulation first.")
            return

        df   = self._compare_df
        log  = self._sim_log
        label= self._cmp_label.get() or "Comparison"

        sim_t    = np.array([s['time']     for s in log])
        sim_alt  = np.array([s['altitude'] for s in log])
        sim_spd  = np.array([s['speed']    for s in log])
        sim_mach = np.array([s['Mach']     for s in log])

        cmp_t     = self._get_compare_series(df, self._cmp_time_var)
        cmp_alt   = self._get_compare_series(df, self._cmp_alt_var,  self._cmp_alt_unit)
        cmp_vel   = self._get_compare_series(df, self._cmp_vel_var,  self._cmp_vel_unit)
        cmp_mach  = self._get_compare_series(df, self._cmp_mach_var)
        cmp_cd    = self._get_compare_series(df, self._cmp_cd_var)
        cmp_thrust= self._get_compare_series(df, self._cmp_thrust_var)

        # Apply time offset
        t_offset = self._cmp_t0.get()
        if cmp_t is not None:
            cmp_t = cmp_t - cmp_t[0] + t_offset  # normalise to 0 + offset

        # Determine how many subplots we need
        channels = [
            (sim_alt,  cmp_alt,    cmp_t, "Altitude (m)"),
            (sim_spd,  cmp_vel,    cmp_t, "Speed (m/s)"),
            (sim_mach, cmp_mach,   cmp_t, "Mach"),
            (None,     cmp_cd,     cmp_t, "Cd"),
            (None,     cmp_thrust, cmp_t, "Thrust (N)"),
        ]
        active = [(s, c, t, lbl) for (s, c, t, lbl) in channels
                  if s is not None or c is not None]

        n = len(active)
        if n == 0:
            messagebox.showinfo("Nothing to plot",
                                "Map at least one column above.")
            return

        fig = self._cmp_fig
        fig.clear()
        cols_g = min(n, 3)
        rows_g = math.ceil(n / cols_g)
        gs = fig.add_gridspec(rows_g, cols_g,
                              hspace=0.55, wspace=0.35,
                              left=0.07, right=0.97,
                              top=0.92, bottom=0.08)

        for idx, (sim_y, cmp_y, t_cmp, ch_label) in enumerate(active):
            r, c = divmod(idx, cols_g)
            ax = fig.add_subplot(gs[r, c])

            if sim_y is not None:
                ax.plot(sim_t, sim_y, color=AMBER, lw=1.8, label="Simulation")
            if cmp_y is not None and t_cmp is not None:
                ax.plot(t_cmp, cmp_y, color=BLUE, lw=1.6, ls="--",
                        label=label)
            elif cmp_y is not None:
                ax.plot(np.arange(len(cmp_y)), cmp_y, color=BLUE,
                        lw=1.6, ls="--", label=label)

            ax.set_title(ch_label, fontsize=9)
            ax.set_xlabel("Time (s)", fontsize=8)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"Simulation vs {label}", color=TEXT,
                     fontsize=10, fontweight="bold")
        self._cmp_canvas.draw()

    def _compute_errors(self):
        if self._compare_df is None or not self._sim_log:
            return
        from scipy.interpolate import interp1d
        df  = self._compare_df
        log = self._sim_log

        sim_t   = np.array([s['time']     for s in log])
        sim_alt = np.array([s['altitude'] for s in log])

        cmp_t   = self._get_compare_series(df, self._cmp_time_var)
        cmp_alt = self._get_compare_series(df, self._cmp_alt_var, self._cmp_alt_unit)

        if cmp_t is None or cmp_alt is None:
            self._err_var.set("Map a Time and Altitude column to compute errors.")
            return

        t_offset = self._cmp_t0.get()
        cmp_t = cmp_t - cmp_t[0] + t_offset

        # Interpolate sim onto comparison time grid
        f_sim = interp1d(sim_t, sim_alt, bounds_error=False, fill_value=0)
        sim_at_cmp = f_sim(cmp_t)

        valid = cmp_alt > 10
        if valid.sum() < 5:
            self._err_var.set("Not enough valid altitude data (>10 m) for error metrics.")
            return

        diff = sim_at_cmp[valid] - cmp_alt[valid]
        rmse = np.sqrt(np.mean(diff**2))
        mae  = np.mean(np.abs(diff))
        max_err = np.max(np.abs(diff))
        bias = np.mean(diff)

        sim_apex = sim_alt.max()
        cmp_apex = cmp_alt.max()

        self._err_var.set(
            f"Altitude error vs '{self._cmp_label.get()}':\n"
            f"  RMSE = {rmse:.1f} m   MAE = {mae:.1f} m   "
            f"Max = {max_err:.1f} m   Bias = {bias:+.1f} m\n"
            f"  Sim apogee = {sim_apex:.0f} m   "
            f"Compare apogee = {cmp_apex:.0f} m   "
            f"Δ = {sim_apex-cmp_apex:+.0f} m  ({(sim_apex-cmp_apex)/cmp_apex*100:+.1f}%)"
        )


# ════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = RocketApp()
    app.mainloop()
