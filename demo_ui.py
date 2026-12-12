# -*- coding: utf-8 -*-
"""
  1) «Один робочий день» — покрокова анімація черг і обслуговування
     (відтворюється з журналу подій моделі, trace=True);
  2) «Серія днів» — N прогонів, середні та 95 % довірчі інтервали
     (базовий варіант, N = 114, seed 1001 -> таблиця 6.1 ПЗ);
  3) «Сценарії» — альтернативні варіанти організації роботи
     (N = 114, seed 3001 -> таблиця 7.1 ПЗ).
"""
import math
import statistics as st
import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from clinic_sim import Params, ClinicModel, replicate, STREAM_NAMES, WORK_DAY

try:
    from scipy import stats

    def t_crit(n):
        return float(stats.t.ppf(0.975, n - 1))
except ImportError:                      # без scipy — нормальне наближення
    def t_crit(n):
        return 1.96

COLORS = {1: "#2a6fdb", 2: "#e8742a", 3: "#2f9e57"}     # кольори потоків
RES_KEYS = ("REG", "NURSE", "DOC")


def fmt(x, nd=2):
    """Число з десятковою комою, як у ПЗ."""
    return f"{x:.{nd}f}".replace(".", ",")


def clock(t):
    """Модельний час (хв від 08:00) -> 'гг:хх'."""
    m = int(round(t))
    return f"{8 + m // 60:02d}:{m % 60:02d}"


# ------------------------------------------------------------------ параметри
FIELDS = [
    # ключ Params, підпис, тип
    ("slot", "Інтервал запису, хв", float),
    ("lam_walkin", "λ2 – без запису, пац/год", float),
    ("lam_prescr", "λ3 – рецепти/довідки, пац/год", float),
    ("doc_mean_app", "Прийом записаного, хв", float),
    ("doc_mean_walk", "Прийом без запису, хв", float),
    ("no_show", "Імовірність неявки", float),
    ("n_registrars", "Реєстраторів", int),
    ("n_nurses", "Медсестер", int),
    ("n_doctors", "Лікарів", int),
]
RUN_FIELDS = [
    ("days", "Кількість днів N", int, 114),
    ("seed", "Початковий seed серії", int, 1001),
    ("day_seed", "Seed для одного дня", int, 5),
]

SCENARIOS = [
    ("Базовий варіант", {}),
    ("Високий потік без запису (λ2 = 1,5)", dict(lam_walkin=1.5)),
    ("λ2 = 1,5; друга медсестра", dict(lam_walkin=1.5, n_nurses=2)),
    ("λ2 = 1,5; інтервал запису 45 хв", dict(lam_walkin=1.5, slot=45.0)),
    ("λ2 = 1,5; прийом записаних 10 хв", dict(lam_walkin=1.5, doc_mean_app=10.0)),
    ("λ2 = 1,5; 2/3 рецептів онлайн (λ3 = 0,5)", dict(lam_walkin=1.5, lam_prescr=0.5)),
    ("λ2 = 1,5; другий лікар", dict(lam_walkin=1.5, n_doctors=2)),
]


class ParamPanel(ttk.LabelFrame):
    def __init__(self, master):
        super().__init__(master, text="Параметри моделі", padding=8)
        self.vars = {}
        base = Params()
        r = 0
        for key, label, _typ in FIELDS:
            ttk.Label(self, text=label).grid(row=r, column=0, sticky="w", pady=2)
            v = tk.StringVar(value=self._show(getattr(base, key)))
            ttk.Entry(self, textvariable=v, width=8).grid(row=r, column=1, pady=2)
            self.vars[key] = v
            r += 1
            if key == "slot":
                self.lam1 = ttk.Label(self, foreground="#555")
                self.lam1.grid(row=r, column=0, columnspan=2, sticky="w")
                v.trace_add("write", lambda *_: self._upd_lam1())
                r += 1
        ttk.Separator(self).grid(row=r, column=0, columnspan=2, sticky="ew", pady=6)
        r += 1
        for key, label, _typ, dflt in RUN_FIELDS:
            ttk.Label(self, text=label).grid(row=r, column=0, sticky="w", pady=2)
            v = tk.StringVar(value=str(dflt))
            ttk.Entry(self, textvariable=v, width=8).grid(row=r, column=1, pady=2)
            self.vars[key] = v
            r += 1
        ttk.Button(self, text="Базовий варіант (як у ПЗ)", command=self.reset).grid(
            row=r, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self._upd_lam1()

    @staticmethod
    def _show(x):
        if isinstance(x, float) and x.is_integer():
            return str(int(x))
        return str(x).replace(".", ",")

    def _upd_lam1(self):
        try:
            s = float(self.vars["slot"].get().replace(",", "."))
            self.lam1.config(text=f"   λ1 = 60 / інтервал = {fmt(60 / s)} пац/год")
        except (ValueError, ZeroDivisionError):
            self.lam1.config(text="   λ1 = —")

    def reset(self):
        base = Params()
        for key, _l, _t in FIELDS:
            self.vars[key].set(self._show(getattr(base, key)))
        for key, _l, _t, dflt in RUN_FIELDS:
            self.vars[key].set(str(dflt))

    def _get(self, key, typ):
        raw = self.vars[key].get().strip().replace(",", ".")
        try:
            return typ(float(raw)) if typ is int else typ(raw)
        except ValueError:
            raise ValueError(f"Некоректне значення: «{self.vars[key].get()}»")

    def params(self, **override):
        kw = {key: self._get(key, typ) for key, _l, typ in FIELDS}
        kw.update(override)
        if kw["slot"] <= 0:
            raise ValueError("Інтервал запису має бути більшим за 0")
        return Params(**kw)

    def run_value(self, key):
        return self._get(key, int)


# ------------------------------------------------------------ один день
class DayTab(ttk.Frame):
    W, H = 920, 360
    X = {"REG": 250, "NURSE": 500, "DOC": 750}      # центри пунктів
    BOX_W, BOX_H = 120, 110
    Y = 190

    def __init__(self, master, panel):
        super().__init__(master, padding=6)
        self.panel = panel
        self.cv = tk.Canvas(self, width=self.W, height=self.H, bg="white",
                            highlightthickness=1, highlightbackground="#ccc")
        self.cv.pack(fill="x")

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=6)
        ttk.Button(bar, text="Новий день", command=self.new_day).pack(side="left")
        self.btn_play = ttk.Button(bar, text="▶ Старт", command=self.toggle)
        self.btn_play.pack(side="left", padx=4)
        ttk.Button(bar, text="Наступна подія", command=self.step).pack(side="left")
        ttk.Button(bar, text="До кінця дня", command=self.to_end).pack(side="left", padx=4)
        ttk.Label(bar, text="   Швидкість, хв моделі за 1 с:").pack(side="left")
        self.speed = tk.DoubleVar(value=20)
        ttk.Scale(bar, from_=1, to=120, variable=self.speed, length=180).pack(side="left")
        self.speed_lbl = ttk.Label(bar, width=4)
        self.speed_lbl.pack(side="left")
        self.speed.trace_add("write", lambda *_: self.speed_lbl.config(text=str(int(self.speed.get()))))
        self.speed_lbl.config(text="20")

        cols = ("t", "time", "what", "pid", "stream", "where", "dur", "q")
        heads = ("t, хв", "Годинник", "Подія", "Пацієнт", "Потік", "Пункт", "Тривалість, хв",
                 "Черги Р / М / Л")
        widths = (60, 75, 110, 65, 120, 110, 105, 115)
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=8)
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="both", expand=True)
        self.result = ttk.Label(self, text="", foreground="#333", wraplength=self.W)
        self.result.pack(fill="x", pady=(6, 0))

        self.running = False
        self.model = None
        self.new_day()

    # ---- підготовка дня: прогін моделі з журналом подій
    def new_day(self):
        self.running = False
        self.btn_play.config(text="▶ Старт")
        try:
            p = self.panel.params()
            seed = self.panel.run_value("day_seed")
        except ValueError as e:
            messagebox.showerror("Параметри", str(e))
            return
        self.model = ClinicModel(p, seed=seed, trace=True)
        self.day_res = self.model.run()
        self.events = self.model.log
        self.names = {r.name: k for k, r in self.model.res.items()}
        self.channels = {k: r.channels for k, r in self.model.res.items()}
        self.i = 0
        self.t_now = 0.0
        self.queue = {k: [] for k in RES_KEYS}
        self.service = {k: [] for k in RES_KEYS}
        self.arrived = self.left = 0
        self.maxq_doc = 0
        self.tree.delete(*self.tree.get_children())
        self.result.config(text=f"День змодельовано (seed {seed}): {len(self.events)} подій. "
                                f"Натисніть «Старт» або «Наступна подія».")
        self.draw()

    def apply(self, ev):
        t, what, pid, stream, where, dur, q = ev
        k = self.names.get(where)
        if what == "надходження":
            self.arrived += 1
        elif what == "у чергу":
            self.queue[k].append((pid, stream))
        elif what == "початок обсл.":
            self.queue[k] = [x for x in self.queue[k] if x[0] != pid]
            self.service[k].append((pid, stream))
        elif what == "кінець обсл.":
            self.service[k] = [x for x in self.service[k] if x[0] != pid]
        elif what == "вихід":
            self.left += 1
        self.maxq_doc = max(self.maxq_doc, len(self.queue["DOC"]))
        qs = f"{q['REG']} / {q['NURSE']} / {q['DOC']}"
        iid = self.tree.insert("", "end", values=(
            fmt(t), clock(t), what, pid, STREAM_NAMES[stream], where,
            "" if dur is None else fmt(dur), qs))
        self.tree.see(iid)

    def advance_to(self, t_target):
        while self.i < len(self.events) and self.events[self.i][0] <= t_target:
            self.apply(self.events[self.i])
            self.i += 1
        self.t_now = t_target
        if self.i >= len(self.events):
            self.finish()
        self.draw()

    def finish(self):
        self.running = False
        self.btn_play.config(text="▶ Старт")
        self.t_now = self.events[-1][0] if self.events else 0.0
        r = self.day_res
        self.result.config(text=(
            f"Кінець дня о {clock(r['t_end'])}.  Обслужено {r['n']} пацієнтів "
            f"(П1 {r['n_1']}, П2 {r['n_2']}, П3 {r['n_3']}).  Сер. час перебування {fmt(r['sojourn'])} хв, "
            f"очікування лікаря {fmt(r['wait_doc'])} хв.  Завантаження Р / М / Л: "
            f"{fmt(r['util_REG'], 2)} / {fmt(r['util_NURSE'], 2)} / {fmt(r['util_DOC'], 2)}.  "
            f"Понаднормово {fmt(r['overtime'], 1)} хв."))

    def step(self):
        if self.model and self.i < len(self.events):
            self.running = False
            self.btn_play.config(text="▶ Старт")
            self.advance_to(self.events[self.i][0])

    def to_end(self):
        if self.model and self.events:
            self.running = False
            self.advance_to(self.events[-1][0])

    def toggle(self):
        if not self.model:
            return
        if self.i >= len(self.events):
            self.new_day()
        self.running = not self.running
        self.btn_play.config(text="⏸ Пауза" if self.running else "▶ Старт")
        if self.running:
            self.tick()

    def tick(self):
        if not self.running:
            return
        self.advance_to(self.t_now + self.speed.get() * 0.05)
        if self.running:
            self.after(50, self.tick)

    # ---- малювання
    def dot(self, x, y, stream, pid, r=11):
        self.cv.create_oval(x - r, y - r, x + r, y + r, fill=COLORS[stream], outline="")
        self.cv.create_text(x, y, text=str(pid), fill="white", font=("Segoe UI", 7, "bold"))

    def draw(self):
        cv = self.cv
        cv.delete("all")
        over = self.t_now > WORK_DAY
        cv.create_text(20, 22, anchor="w", font=("Segoe UI", 18, "bold"),
                       fill="#c0392b" if over else "#222",
                       text=f"{clock(self.t_now)}   (t = {fmt(self.t_now, 1)} хв)")
        if over:
            cv.create_text(330, 22, anchor="w", fill="#c0392b", font=("Segoe UI", 10),
                           text="понаднормова робота")
        in_sys = self.arrived - self.left
        cv.create_text(self.W - 20, 22, anchor="e", font=("Segoe UI", 11),
                       text=f"Прибуло: {self.arrived}   У відділенні: {in_sys}   Вийшло: {self.left}")
        # легенда
        x = 20
        for s in (1, 2, 3):
            cv.create_oval(x, 47, x + 12, 59, fill=COLORS[s], outline="")
            cv.create_text(x + 17, 53, anchor="w", text=STREAM_NAMES[s], font=("Segoe UI", 9))
            x += 150
        cv.create_text(x + 10, 53, anchor="w", fill="#666", font=("Segoe UI", 9),
                       text="число в кружечку – номер пацієнта; ліворуч від пункту – черга")
        # вхід / вихід
        cv.create_text(45, self.Y, text="Вхід", font=("Segoe UI", 11, "bold"))
        cv.create_text(self.W - 40, self.Y, text=f"Вихід\n{self.left}", justify="center",
                       font=("Segoe UI", 11, "bold"))
        titles = {"REG": "Реєстратура", "NURSE": "Медсестра", "DOC": "Лікар"}
        prev_x = 70
        for k in RES_KEYS:
            cx = self.X[k]
            x0, x1 = cx - self.BOX_W / 2, cx + self.BOX_W / 2
            y0, y1 = self.Y - self.BOX_H / 2, self.Y + self.BOX_H / 2
            cv.create_line(prev_x, self.Y + 90, x0 - 5, self.Y + 90, arrow="last", fill="#bbb")
            prev_x = x1 + 5
            busy = len(self.service[k])
            fill = "#fdecea" if busy >= self.channels[k] else "#eef6ee"
            cv.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#888", width=2)
            cv.create_text(cx, y0 - 14, text=f"{titles[k]} ({self.channels[k]} кан.)",
                           font=("Segoe UI", 10, "bold"))
            extra = f", макс. {self.maxq_doc}" if k == "DOC" else ""
            cv.create_text(cx, y1 + 14, font=("Segoe UI", 9),
                           text=f"зайнято {busy}/{self.channels[k]}, черга {len(self.queue[k])}{extra}")
            # в обслуговуванні
            for j, (pid, s) in enumerate(self.service[k][:6]):
                self.dot(cx - 30 + 30 * (j % 3), self.Y - 15 + 30 * (j // 3), s, pid, r=13)
            # черга: перший у черзі — найближче до пункту
            q = self.queue[k]
            show = q[:12]
            for j, (pid, s) in enumerate(show):
                col, row = j % 4, j // 4
                self.dot(x0 - 18 - 25 * col, self.Y - 25 + 25 * row, s, pid)
            if len(q) > len(show):
                cv.create_text(x0 - 60, self.Y + 55, text=f"+{len(q) - len(show)}")
        cv.create_line(prev_x, self.Y + 90, self.W - 70, self.Y + 90, arrow="last", fill="#bbb")
        cv.create_text(self.W / 2, self.H - 16, fill="#666", font=("Segoe UI", 9),
                       text="Маршрут: П1, П2 – реєстратура → медсестра (огляд) → лікар → "
                            "[медсестра, процедура];  П3 – реєстратура → лікар")


# ------------------------------------------------------------ серія днів
ROWS = [  # ключ, підпис, знаків
    ("n", "Кількість обслужених пацієнтів за день", 1),
    ("n_1", "   у т. ч. П1 (за записом)", 1),
    ("n_2", "   у т. ч. П2 (без запису)", 1),
    ("n_3", "   у т. ч. П3 (рецепти, довідки)", 1),
    ("sojourn", "Середній час перебування пацієнта, хв", 2),
    ("sojourn_1", "   П1 (за записом), хв", 2),
    ("sojourn_2", "   П2 (без запису), хв", 2),
    ("sojourn_3", "   П3 (рецепти, довідки), хв", 2),
    ("wait_doc", "Сер. очікування прийому лікаря, хв", 2),
    ("util_REG", "Завантаження реєстратора", 3),
    ("util_NURSE", "Завантаження медсестри", 3),
    ("util_DOC", "Завантаження лікаря", 3),
    ("lq_REG", "Сер. довжина черги до реєстратора", 3),
    ("lq_NURSE", "Сер. довжина черги до медсестри", 3),
    ("lq_DOC", "Сер. довжина черги до лікаря", 3),
    ("maxq_DOC", "Середня за днями макс. черга до лікаря", 2),
    ("overtime", "Понаднормова робота, хв", 2),
]


class SeriesTab(ttk.Frame):
    def __init__(self, master, panel):
        super().__init__(master, padding=6)
        self.panel = panel
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Button(top, text="Прогнати N днів", command=self.run).pack(side="left")
        self.info = ttk.Label(top, text="  Базовий варіант, N = 114, seed 1001 → таблиця 6.1 та "
                                        "рисунок 6.1 ПЗ (ȳ = 24,94 ± 0,96 хв).", foreground="#555")
        self.info.pack(side="left")
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, pady=6)
        self.tree = ttk.Treeview(body, columns=("k", "m", "hw"), show="headings", height=18)
        for c, h, w, a in (("k", "Показник", 300, "w"), ("m", "Середнє", 80, "center"),
                           ("hw", "± 95 % ДІ", 80, "center")):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor=a)
        self.tree.pack(side="left", fill="y")
        self.fig = Figure(figsize=(4.6, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True, padx=(8, 0))

    def run(self):
        try:
            p = self.panel.params()
            n = self.panel.run_value("days")
            seed = self.panel.run_value("seed")
            if n < 2:
                raise ValueError("Кількість днів має бути не менше 2")
        except ValueError as e:
            messagebox.showerror("Параметри", str(e))
            return
        rs = replicate(p, n, seed0=seed)
        tc = t_crit(n)
        self.tree.delete(*self.tree.get_children())
        for key, label, nd in ROWS:
            v = [r[key] for r in rs if not (isinstance(r[key], float) and math.isnan(r[key]))]
            if len(v) < 2:
                self.tree.insert("", "end", values=(label, "—", "—"))
                continue
            m, s = st.mean(v), st.stdev(v)
            self.tree.insert("", "end", values=(label, fmt(m, nd), fmt(tc * s / math.sqrt(len(v)), nd)))
        y = [r["sojourn"] for r in rs]
        self.ax.clear()
        self.ax.hist(y, bins=15, color="#2a6fdb", edgecolor="white")
        self.ax.axvline(st.mean(y), color="#c0392b", lw=1.5,
                        label=f"середнє {fmt(st.mean(y))} хв")
        self.ax.set_xlabel("Середній за день час перебування, хв")
        self.ax.set_ylabel("Кількість днів")
        self.ax.set_title(f"Розподіл за {n} днями", fontsize=10)
        self.ax.legend(fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw()


# ------------------------------------------------------------ сценарії
class ScenTab(ttk.Frame):
    COLS = [("n", "Пацієнтів", 1), ("sojourn", "Перебув., хв", 1),
            ("sojourn_2", "Перебув. П2", 1), ("wait_doc", "Очік. лікаря", 1),
            ("util_DOC", "ρ лікаря", 2), ("util_NURSE", "ρ медсестри", 2),
            ("overtime", "Понаднорм.", 1)]

    def __init__(self, master, panel):
        super().__init__(master, padding=6)
        self.panel = panel
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Button(top, text="Порівняти варіанти", command=self.run).pack(side="left")
        ttk.Label(top, foreground="#555",
                  text="  N днів з панелі, seed 3001; при N = 114 → таблиця 7.1 та рисунок 7.1 ПЗ. "
                       "Інші параметри – базові.").pack(side="left")
        cols = ["name"] + [c for c, _h, _n in self.COLS]
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=7)
        self.tree.heading("name", text="Варіант")
        self.tree.column("name", width=285, anchor="w")
        for c, h, _n in self.COLS:
            self.tree.heading(c, text=h)
            self.tree.column(c, width=92, anchor="center")
        self.tree.pack(fill="x", pady=6)
        self.fig = Figure(figsize=(9, 3.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def run(self):
        try:
            n = self.panel.run_value("days")
            if n < 1:
                raise ValueError("Кількість днів має бути не менше 1")
        except ValueError as e:
            messagebox.showerror("Параметри", str(e))
            return
        self.tree.delete(*self.tree.get_children())
        names, soj, wd = [], [], []
        for name, kw in SCENARIOS:
            rs = replicate(Params(**kw), n, seed0=3001)
            m = {k: st.mean(r[k] for r in rs) for k, _h, _n in self.COLS}
            self.tree.insert("", "end", values=[name] + [fmt(m[k], nd) for k, _h, nd in self.COLS])
            names.append(name); soj.append(m["sojourn"]); wd.append(m["wait_doc"])
        self.ax.clear()
        yy = range(len(names))
        self.ax.barh([y - 0.2 for y in yy], soj, height=0.4, color="#2a6fdb", label="час перебування")
        self.ax.barh([y + 0.2 for y in yy], wd, height=0.4, color="#e8742a", label="очікування лікаря")
        self.ax.set_yticks(list(yy))
        self.ax.set_yticklabels(names, fontsize=8)
        self.ax.invert_yaxis()
        self.ax.set_xlabel("хв")
        self.ax.legend(fontsize=8, loc="lower right")
        self.fig.tight_layout()
        self.canvas.draw()


# ------------------------------------------------------------ вікно
def main():
    root = tk.Tk()
    root.title("Імітаційна модель приймального відділення сімейного лікаря — Русаченко А. В., ІС-31")
    root.geometry("1300x800")
    panel = ParamPanel(root)
    panel.pack(side="left", fill="y", padx=8, pady=8)
    nb = ttk.Notebook(root)
    nb.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
    nb.add(DayTab(nb, panel), text="Один робочий день")
    nb.add(SeriesTab(nb, panel), text="Серія днів")
    nb.add(ScenTab(nb, panel), text="Сценарії")
    root.mainloop()


if __name__ == "__main__":
    main()
