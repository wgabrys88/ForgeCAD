import math

import numpy as np
import warp as wp

import boiling
import liquid
import thermal
from assembly import Assembly, sources
from domain import Matter
from elasticity import Elasticity
from lattice import Wind
from liquid import Liquid
from rigid import Dynamics
from settings import CFL, FPS, G, Kind, Options
from voxel import Canvas


@wp.kernel
def inspect_state(state: Matter, bad: wp.array(dtype=int)) -> None:
    i = wp.tid()
    t = state.temperature[i]
    gas = state.gas[i]
    if not (wp.isfinite(t) and t > wp.float64(0.0) and wp.isfinite(wp.dot(gas, gas))):
        wp.atomic_max(bad, 0, 1)


@wp.kernel
def inspect_flow(flow: wp.array(dtype=wp.vec4), bad: wp.array(dtype=int)) -> None:
    value = flow[wp.tid()]
    if not (wp.isfinite(wp.dot(value, value)) and value[3] > -1.0):
        wp.atomic_max(bad, 0, 1)


class Simulation:
    def __init__(self, cfg: Options, scene: Assembly) -> None:
        self.cfg, self.scene = cfg, scene
        self.canvas = c = Canvas(cfg, scene)
        self.rigid = Dynamics(cfg, c)
        self.sources = sources(cfg, scene.domain)
        self.law = thermal.gas_law(cfg)
        self.frame = 0
        self.stride = len(scene.domain.air)
        self.feasible_speed = math.sqrt(2 * G * c.grid.h * c.grid.shape[2])
        for r in cfg.regions:
            if r.kind == Kind.JET:
                self.feasible_speed = max(self.feasible_speed, r.a)
            elif r.kind == Kind.OUTLET:
                self.feasible_speed = max(self.feasible_speed, math.sqrt(2 * abs(r.a) / cfg.air["density"]))
        self.steps = self.substeps(cfg.wind)
        self.wind = Wind(cfg, scene.domain.air, c, self.speed)
        self.fea = Elasticity(cfg, c) if cfg.constraints else None
        wet = bool(scene.pools) or any(r.kind == Kind.WATER for r in cfg.regions)
        self.pool = Liquid(cfg, scene, c) if wet else None
        self.fill = self.pool.w.units if wet else wp.empty(0, dtype=int)
        if wet:
            self.wind.air.water = self.pool.w.units
            self.wind.air.current = self.pool.velocity
            self.wind.refresh(c)
        self.bad = wp.zeros(1, dtype=int)
        for module in ([thermal, boiling, liquid] if wet else [thermal]):
            wp.load_module(module=module, device="cuda:0")
        self.graphs: dict[int, wp.Graph] = {}
        self.current = cfg.wind.copy()

    @property
    def speed(self) -> float:
        return self.cfg.h * FPS * self.steps * self.stride

    def substeps(self, wind: np.ndarray) -> int:
        peak = max(self.feasible_speed, np.linalg.norm(wind))
        for p in self.canvas.parts:
            radius = np.linalg.norm(np.ptp(p.bounds, axis=0))
            peak = max(peak, np.linalg.norm(p.velocity) + radius * np.linalg.norm(p.spin))
        return 2 * math.ceil(peak / (CFL * FPS * self.cfg.h * self.stride))

    def pair(self) -> None:
        c = self.canvas
        dt = 1 / (FPS * self.steps * self.stride)
        for _ in range(2):
            for sub in range(self.stride):
                self.wind.step(c, self.sources, sub)
                wp.launch(thermal.exchange, c.grid.size, [c.geo, c.bodies, self.wind.air, self.law, self.sources,
                                                         self.fill, c.state, c.scratch, dt])
                if len(self.sources.diffusion):
                    wp.launch(thermal.transport, c.state.tracer.shape, [c.geo, self.wind.air, self.sources,
                                                                        c.state, c.scratch, dt])
                c.state, c.scratch = c.scratch, c.state
                if self.pool:
                    self.pool.advance(c, self.wind.air, dt)

    def geometry(self) -> None:
        if self.canvas.update():
            self.wind.refresh(self.canvas)
            if self.pool:
                self.pool.move(self.canvas)
            if self.fea and any(not np.array_equal(p.pose, self.fea.pose[p.obj.name])
                                for p in self.canvas.parts if p.obj.name in self.cfg.constraints):
                self.fea = Elasticity(self.cfg, self.canvas)

    def step(self, wind: np.ndarray) -> None:
        c = self.canvas
        held = self.rigid.read_drag()
        self.geometry()
        steps = max(self.steps, self.substeps(wind))
        if steps != self.steps or not np.array_equal(wind, self.current):
            self.steps, self.current = steps, wind.copy()
            self.wind.configure(wind, self.speed)
            self.graphs.clear()
        key = id(c.state)
        if key not in self.graphs:
            with wp.ScopedCapture(device="cuda:0") as capture:
                self.pair()
            self.graphs[key] = capture.graph
        c.bodies.impulse.zero_()
        c.bodies.moment.zero_()
        for _ in range(self.steps // 2):
            wp.capture_launch(self.graphs[key])
        self.bad.zero_()
        wp.launch(inspect_state, c.grid.size, [c.state, self.bad])
        for level in self.wind.levels:
            wp.launch(inspect_flow, len(level.flow), [level.flow, self.bad])
        if self.bad.numpy()[0]:
            raise FloatingPointError(f"Invalid flow or temperature at frame {self.frame + 1}")
        self.rigid.advance(held)
        if self.cfg.dynamic - held:
            self.geometry()
        if self.fea:
            self.fea.solve(c)
            self.fea.displace(c)
        if self.pool:
            self.pool.balance()
        self.frame += 1
        print(f"Frame {self.frame} at {self.frame / FPS:.6f} s, {self.steps * self.stride} fine steps", flush=True)
