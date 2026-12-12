# -*- coding: utf-8 -*-
"""
Імітаційна модель приймального відділення сімейного лікаря.
Багатопотокова мережа масового обслуговування з очікуванням.
Спосіб просування модельного часу: за особливими станами (подіями).
"""
import heapq
import math
import random
from dataclasses import dataclass, field

WORK_DAY = 480.0

# Номери потоків пацієнтів
S_APPOINT, S_WALKIN, S_PRESCR = 1, 2, 3
STREAM_NAMES = {1: "за записом", 2: "без запису", 3: "рецепти/довідки"}

# Типи подій
EV_ARRIVAL, EV_END_SERVICE = 0, 1


@dataclass
class Params:
    """Параметри моделі (базовий варіант)."""
    slot: float = 35.0           # інтервал запису пацієнтів, хв (фактор x3)
    no_show: float = 0.10        # імовірність неявки записаного пацієнта
    early: float = 10.0          # макс. випередження приходу записаного, хв
    late: float = 5.0            # макс. запізнення записаного, хв
    lam_walkin: float = 1.0      # інтенсивність потоку без запису, пац/год (фактор x1)
    lam_prescr: float = 1.5      # інтенсивність потоку за рецептами, пац/год
    doc_mean_app: float = 12.0   # сер. тривалість прийому записаного, хв (фактор x2)
    doc_mean_walk: float = 15.0  # сер. тривалість прийому без запису, хв
    doc_cv: float = 0.25         # коеф. варіації часу прийому
    p_proc_app: float = 0.20     # імов. направлення у процедурний (записані)
    p_proc_walk: float = 0.30    # імов. направлення у процедурний (без запису)
    n_registrars: int = 1
    n_nurses: int = 1
    n_doctors: int = 1
    # режим верифікації: тільки пуассонівський потік і показниковий час у лікаря
    mm1_mode: bool = False
    mm1_lambda: float = 4.0      # пац/год
    mm1_mu: float = 5.0          # пац/год
    horizon: float = WORK_DAY


@dataclass
class Patient:
    pid: int
    stream: int
    t_arrive: float
    route: list = field(default_factory=list)   # залишок маршруту: (ресурс, етап)
    t_queue_in: float = 0.0
    wait: dict = field(default_factory=dict)    # час очікування за ресурсами
    t_leave: float = None


class Resource:
    """Багатоканальний обслуговуючий прилад з чергою FIFO."""

    def __init__(self, name, channels):
        self.name = name
        self.channels = channels
        self.busy = 0
        self.queue = []
        self.busy_area = 0.0     # інтеграл кількості зайнятих каналів за часом
        self.queue_area = 0.0    # інтеграл довжини черги за часом
        self.max_queue = 0
        self.t_last = 0.0
        self.served = 0

    def update_stats(self, t):
        dt = t - self.t_last
        self.busy_area += self.busy * dt
        self.queue_area += len(self.queue) * dt
        self.t_last = t


class ClinicModel:
    def __init__(self, params: Params, seed=None, trace=False):
        self.p = params
        self.rng = random.Random(seed)
        self.t = 0.0
        self.fel = []            # список майбутніх подій (future event list)
        self.ev_counter = 0
        self.pid = 0
        self.res = {
            "REG": Resource("Реєстратура", params.n_registrars),
            "NURSE": Resource("Медсестра", params.n_nurses),
            "DOC": Resource("Лікар", params.n_doctors),
        }
        self.done = []
        self.trace = trace
        self.log = []

    # ---------------- генератори випадкових величин ----------------
    def uniform(self, a, b):
        return a + (b - a) * self.rng.random()

    def expo(self, mean):
        return -mean * math.log(1.0 - self.rng.random())

    def normal_trunc(self, mean, sd, low):
        while True:
            x = self.rng.gauss(mean, sd)
            if x >= low:
                return x

    def service_time(self, patient, res, stage):
        p, s = self.p, patient.stream
        if p.mm1_mode:
            return self.expo(60.0 / p.mm1_mu)
        if res == "REG":
            return {1: self.uniform(1, 3), 2: self.uniform(3, 7), 3: self.uniform(2, 4)}[s]
        if res == "NURSE":
            return self.uniform(3, 7) if stage == "огляд" else self.uniform(5, 15)
        if res == "DOC":
            if s == S_APPOINT:
                return self.normal_trunc(p.doc_mean_app, p.doc_cv * p.doc_mean_app, 2.0)
            if s == S_WALKIN:
                return self.normal_trunc(p.doc_mean_walk, p.doc_cv * p.doc_mean_walk, 3.0)
            return self.uniform(3, 6)
        raise ValueError(res)

    def make_route(self, stream):
        if self.p.mm1_mode:
            return [("DOC", "прийом")]
        if stream == S_PRESCR:
            return [("REG", "реєстрація"), ("DOC", "прийом")]
        route = [("REG", "реєстрація"), ("NURSE", "огляд"), ("DOC", "прийом")]
        p_proc = self.p.p_proc_app if stream == S_APPOINT else self.p.p_proc_walk
        if self.rng.random() < p_proc:
            route.append(("NURSE", "процедура"))
        return route

    # ---------------- робота зі списком подій ----------------
    def schedule(self, t, ev_type, data):
        self.ev_counter += 1
        heapq.heappush(self.fel, (t, self.ev_counter, ev_type, data))

    def generate_arrivals(self):
        """Формування моментів надходження пацієнтів усіх потоків на день."""
        p = self.p
        if p.mm1_mode:
            t = self.expo(60.0 / p.mm1_lambda)
            while t < p.horizon:
                self.schedule(t, EV_ARRIVAL, S_WALKIN)
                t += self.expo(60.0 / p.mm1_lambda)
            return
        # потік 1: пацієнти за записом (детерміновані слоти з випадковим відхиленням)
        k = 0
        while k * p.slot <= p.horizon - p.slot:
            if self.rng.random() >= p.no_show:
                t = max(0.0, k * p.slot + self.uniform(-p.early, p.late))
                self.schedule(t, EV_ARRIVAL, S_APPOINT)
            k += 1
        # потоки 2 і 3: найпростіші (пуассонівські) потоки
        for stream, lam in ((S_WALKIN, p.lam_walkin), (S_PRESCR, p.lam_prescr)):
            if lam <= 0:
                continue
            t = self.expo(60.0 / lam)
            while t < p.horizon:
                self.schedule(t, EV_ARRIVAL, stream)
                t += self.expo(60.0 / lam)

    # ---------------- логіка переходів ----------------
    def send_to_next(self, patient):
        if not patient.route:
            patient.t_leave = self.t
            self.done.append(patient)
            self._log("вихід", patient, "-")
            return
        res_name, stage = patient.route[0]
        r = self.res[res_name]
        r.update_stats(self.t)
        patient.t_queue_in = self.t
        if r.busy < r.channels:
            self.start_service(patient, r, res_name, stage)
        else:
            r.queue.append(patient)
            r.max_queue = max(r.max_queue, len(r.queue))
            self._log("у чергу", patient, r.name)

    def start_service(self, patient, r, res_name, stage):
        r.busy += 1
        w = self.t - patient.t_queue_in
        patient.wait[res_name] = patient.wait.get(res_name, 0.0) + w
        dur = self.service_time(patient, res_name, stage)
        self.schedule(self.t + dur, EV_END_SERVICE, (patient, res_name))
        self._log("початок обсл.", patient, r.name, dur)

    def end_service(self, patient, res_name):
        r = self.res[res_name]
        r.update_stats(self.t)
        r.busy -= 1
        r.served += 1
        self._log("кінець обсл.", patient, r.name)
        patient.route.pop(0)
        if r.queue:
            nxt = r.queue.pop(0)
            self.start_service(nxt, r, res_name, nxt.route[0][1])
        self.send_to_next(patient)

    def _log(self, what, patient, where, dur=None):
        if self.trace:
            self.log.append((round(self.t, 2), what, patient.pid, patient.stream, where,
                             None if dur is None else round(dur, 2),
                             {k: len(v.queue) for k, v in self.res.items()}))

    # ---------------- головний цикл ----------------
    def run(self):
        self.generate_arrivals()
        while self.fel:
            t, _, ev_type, data = heapq.heappop(self.fel)
            self.t = t
            if ev_type == EV_ARRIVAL:
                self.pid += 1
                pat = Patient(self.pid, data, t, self.make_route(data))
                self._log("надходження", pat, "-")
                self.send_to_next(pat)
            else:
                self.end_service(*data)
        for r in self.res.values():
            r.update_stats(self.t)
        return self.results()

    def results(self):
        T = max(self.t, self.p.horizon)
        pts = self.done
        n = len(pts)
        soj = [x.t_leave - x.t_arrive for x in pts]
        out = {
            "n": n,
            "sojourn": sum(soj) / n if n else 0.0,
            "wait_doc": sum(x.wait.get("DOC", 0.0) for x in pts) / n if n else 0.0,
            "t_end": self.t,
            "overtime": max(0.0, self.t - self.p.horizon),
        }
        for s in (1, 2, 3):
            ss = [x.t_leave - x.t_arrive for x in pts if x.stream == s]
            out[f"sojourn_{s}"] = sum(ss) / len(ss) if ss else float("nan")
            out[f"n_{s}"] = len(ss)
        for k, r in self.res.items():
            out[f"util_{k}"] = r.busy_area / (r.channels * T)
            out[f"lq_{k}"] = r.queue_area / T
            out[f"maxq_{k}"] = r.max_queue
        return out


def replicate(params, n, seed0=1):
    """n незалежних прогонів (робочих днів) моделі."""
    return [ClinicModel(params, seed=seed0 + i).run() for i in range(n)]


if __name__ == "__main__":
    res = replicate(Params(), 200)
    keys = ["n", "sojourn", "sojourn_1", "sojourn_2", "sojourn_3", "wait_doc",
            "util_REG", "util_NURSE", "util_DOC", "lq_DOC", "overtime"]
    for k in keys:
        v = [r[k] for r in res]
        print(f"{k:12s} {sum(v)/len(v):8.3f}")
