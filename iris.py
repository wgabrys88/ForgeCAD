"""Iris Xe field. Vulkan compute. This file does not run on NVIDIA."""

import gpu
import numpy as np

STRUCT = """
struct Domain {
  vec4 n;
  vec4 timing;
  vec4 air;
  vec4 wind;
  vec4 moist;
  vec4 rho;
  vec4 cp;
  vec4 conduct;
  vec4 heating;
};
"""

SOURCE = """
const int STRIDE = 9;

int nx() { return int(domain.n.x + 0.5); }
int ny() { return int(domain.n.y + 0.5); }
int nz() { return int(domain.n.z + 0.5); }

int addr(ivec3 p) {
  if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= nx() || p.y >= ny() || p.z >= nz())
    return -1;
  return p.x + nx() * (p.y + ny() * p.z);
}

ivec3 cell_of(int i) {
  int x = nx();
  int y = ny();
  return ivec3(i % x, (i / x) % y, i / (x * y));
}

float ch(int i, int c) { return state[i * STRIDE + c]; }

float lane(vec4 packed, int m) {
  if (m == 1) return packed.y;
  if (m == 2) return packed.z;
  return packed.w;
}

float harmonic(float a, float b) { return 2.0 * a * b / (a + b); }

void store(int i, vec3 vel, float tg, float ts, float vapor, float soot, float fuel, float o2) {
  int b = i * STRIDE;
  nxt[b] = vel.x;
  nxt[b + 1] = vel.y;
  nxt[b + 2] = vel.z;
  nxt[b + 3] = tg;
  nxt[b + 4] = ts;
  nxt[b + 5] = vapor;
  nxt[b + 6] = soot;
  nxt[b + 7] = fuel;
  nxt[b + 8] = o2;
}

float blackbody(float kelvin) {
  float tamb = domain.air.w;
  return domain.timing.w * (kelvin * kelvin * kelvin * kelvin - tamb * tamb * tamb * tamb);
}

float burned_mass(int i, int m) {
  float heatv = lane(domain.heating, m);
  if (heatv < 0.0) return 0.0;
  float fuel = ch(i, 7);
  if (fuel <= 0.0) return 0.0;
  float burned = 0.0;
  ivec3 p = cell_of(i);
  float dt = domain.timing.y;
  float dx = domain.timing.x;
  for (int f = 0; f < 6; ++f) {
    int axis = f >> 1;
      int side = (f & 1) == 0 ? -1 : 1;
      ivec3 nb = p;
      nb[axis] += side;
      int j = addr(nb);
      if (j < 0 || kind[j] > 0.5) continue;
      vec3 dir = vec3(0.0);
      dir[axis] = float(side);
    vec3 vj = vec3(ch(j, 0), ch(j, 1), ch(j, 2));
    float toward = max(0.0, -dot(vj, dir));
    float incoming = ch(j, 8) * toward * dt / dx;
    burned += min(fuel / 6.0, incoming / domain.moist.z);
  }
  return burned;
}

void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (gid >= uint(domain.n.w + 0.5)) return;
  int i = int(gid);
  int m = int(kind[i] + 0.5);
  float dx = domain.timing.x;
  float dt = domain.timing.y;
  float k_air = domain.air.z;
  float tamb = domain.air.w;
  float t_ground = domain.wind.w;
  ivec3 p = cell_of(i);

  if (m == 4) {
    store(i, vec3(0.0), t_ground, t_ground, domain.moist.x, 0.0, 0.0, 0.0);
    radiation[i] = blackbody(t_ground);
    return;
  }

  if (m == 0) {
    vec3 vel = vec3(ch(i, 0), ch(i, 1), ch(i, 2));
    float tg = ch(i, 3);
    float vapor = ch(i, 5);
    float soot = ch(i, 6);
    float o2 = ch(i, 8);
    vec3 wind = domain.wind.xyz;
    for (int axis = 0; axis < 3; ++axis) {
      float delta = vel[axis] * dt / dx;
      if (delta == 0.0) continue;
      int hop = delta > 0.0 ? -1 : 1;
      float use = min(abs(delta), 1.0);
      ivec3 nb = p;
      nb[axis] += hop;
      int j = addr(nb);
      vec3 donor_v = vel;
      float donor_t = tg;
      float donor_q = vapor;
      float donor_s = soot;
      float donor_o = o2;
      if (j < 0) {
        donor_v = wind;
        donor_t = tamb;
        donor_q = 0.0;
        donor_s = 0.0;
        donor_o = domain.moist.y;
      } else if (kind[j] > 0.5) {
        donor_v = vec3(0.0);
      } else {
        donor_v = vec3(ch(j, 0), ch(j, 1), ch(j, 2));
        donor_t = ch(j, 3);
        donor_q = ch(j, 5);
        donor_s = ch(j, 6);
        donor_o = ch(j, 8);
      }
      vel = mix(vel, donor_v, use);
      tg = mix(tg, donor_t, use);
      vapor = mix(vapor, donor_q, use);
      soot = mix(soot, donor_s, use);
      o2 = mix(o2, donor_o, use);
    }
    float told = ch(i, 3);
    float qold = ch(i, 5);
    vel.z += dt * domain.timing.z * (1.0 - tamb / told);
    float qsum = 0.0;
    float vsum = 0.0;
    float o2_loss = 0.0;
    float alpha = k_air / (domain.air.x * domain.air.y);
    for (int f = 0; f < 6; ++f) {
      int axis = f >> 1;
      int side = (f & 1) == 0 ? -1 : 1;
      ivec3 nb = p;
      nb[axis] += side;
      int j = addr(nb);
      if (j < 0) continue;
      int mj = int(kind[j] + 0.5);
      if (mj == 4) {
        qsum += k_air * (t_ground - told) / dx;
        vsum += alpha * (domain.moist.x - qold) / (dx * dx);
      } else if (mj == 0) {
        qsum += k_air * (ch(j, 3) - told) / dx;
        vsum += alpha * (ch(j, 5) - qold) / (dx * dx);
      } else {
        float ks = lane(domain.conduct, mj);
        qsum += harmonic(k_air, ks) * (ch(j, 4) - told) / dx;
        if (mj == 3) {
          vec3 dir = vec3(0.0);
          dir[axis] = float(side);
          vec3 self_v = vec3(ch(i, 0), ch(i, 1), ch(i, 2));
          float toward = max(0.0, dot(self_v, dir));
          float incoming = ch(i, 8) * toward * dt / dx;
          float face = min(ch(j, 7) / 6.0, incoming / domain.moist.z);
          o2_loss += face * domain.moist.z;
        }
      }
    }
    tg += qsum * dt / (domain.air.x * domain.air.y * dx);
    vapor += vsum * dt;
    o2 -= o2_loss;
    // Emissivity was not returned. The blackbody difference is stored and is not applied.
    // Soot yield was not returned, so combustion adds none.
    store(i, vel, tg, tg, vapor, soot, 0.0, o2);
    radiation[i] = blackbody(tg);
    return;
  }

  float ks = lane(domain.conduct, m);
  float rho = lane(domain.rho, m);
  float heat_cap = lane(domain.cp, m);
  float told = ch(i, 4);
  float qsum = 0.0;
  for (int f = 0; f < 6; ++f) {
    int axis = f >> 1;
    int side = (f & 1) == 0 ? -1 : 1;
    ivec3 nb = p;
    nb[axis] += side;
    int j = addr(nb);
    if (j < 0) continue;
    int mj = int(kind[j] + 0.5);
    if (mj == 4) qsum += ks * (t_ground - told) / dx;
    else if (mj == 0) qsum += harmonic(ks, k_air) * (ch(j, 3) - told) / dx;
    else qsum += harmonic(ks, lane(domain.conduct, mj)) * (ch(j, 4) - told) / dx;
  }
  float burned = burned_mass(i, m);
  float ts = told + qsum * dt / (rho * heat_cap * dx);
  if (burned > 0.0) ts += burned * lane(domain.heating, m) / (rho * heat_cap);
  store(i, vec3(0.0), ts, ts, 0.0, 0.0, ch(i, 7) - burned, 0.0);
  radiation[i] = blackbody(ts);
}
"""


class Buffer:
    def __init__(self, values):
        flat = np.ascontiguousarray(values, np.float32).ravel()
        self.nbytes = flat.nbytes
        self.gpu = gpu.types.GPUStorageBuf(gpu.types.Buffer("FLOAT", (flat.size,), flat))

    def download(self):
        raw = memoryview(self.gpu.read()).tobytes()
        if len(raw) != self.nbytes:
            raise RuntimeError(f"Readback is {len(raw)} bytes, the buffer is {self.nbytes}")
        return np.frombuffer(raw, np.float32).copy()


class Uniform:
    def __init__(self):
        self.host = np.zeros(36, np.float32)
        self.gpu = gpu.types.GPUUniformBuf(gpu.types.Buffer("FLOAT", (36,), self.host))

    def upload(self, values):
        self.host[:] = values
        self.gpu.update(gpu.types.Buffer("FLOAT", (36,), self.host))


class Program:
    def __init__(self):
        info = gpu.types.GPUShaderCreateInfo()
        info.typedef_source(STRUCT)
        info.uniform_buf(0, "Domain", "domain")
        for slot, name in enumerate(("state", "nxt", "kind", "radiation"), start=1):
            info.storage_buf(slot, "float", f"{name}[]", qualifiers={"READ", "WRITE"})
        info.local_group_size(64, 1, 1)
        info.compute_source(SOURCE)
        self.shader = gpu.shader.create_from_info(info)

    def dispatch(self, count, uniform, bound):
        self.shader.bind()
        self.shader.uniform_block("domain", uniform.gpu)
        for name, buf in bound.items():
            self.shader.storage_block(name, buf.gpu)
        gpu.compute.dispatch(self.shader, (count + 63) // 64, 1, 1)


class Field:
    def __init__(self, shape, dx, dt, state, kind, const, rho, cp, conduct, heating):
        name = gpu.platform.renderer_get()
        backend = gpu.platform.backend_type_get()
        if "Iris" not in name:
            raise RuntimeError(f"Iris Xe is required, found {name}")
        if backend != "VULKAN":
            raise RuntimeError(f"Iris compute needs Vulkan, found {backend}")
        self.count = int(state.shape[0])
        self.shape = tuple(int(v) for v in shape)
        self.dx = float(dx)
        self.dt = float(dt)
        self.const = const
        self.rho = np.array(rho, np.float32)
        self.cp = np.array(cp, np.float32)
        self.conduct = np.array(conduct, np.float32)
        self.heating = np.array(heating, np.float32)
        self.state = Buffer(state)
        self.nxt = Buffer(np.zeros_like(state, dtype=np.float32))
        self.kind = Buffer(kind)
        self.radiation = Buffer(np.zeros(self.count, np.float32))
        self.uniform = Uniform()
        self.program = Program()
        print(f"Iris field {self.shape[0]}x{self.shape[1]}x{self.shape[2]}", flush=True)

    def pack(self, wind):
        data = np.zeros(36, np.float32)
        data[0:4] = (*self.shape, self.count)
        data[4:8] = (self.dx, self.dt, self.const["g"], self.const["sigma"])
        data[8:12] = (self.const["air_density"], self.const["air_cp"], self.const["air_k"], self.const["ambient_k"])
        data[12:16] = (wind[0], wind[1], wind[2], self.const["ground_k"])
        data[16:20] = (self.const["vapor_ground"], self.const["oxygen"], self.const["stoich"], 0.0)
        data[20:24] = self.rho
        data[24:28] = self.cp
        data[28:32] = self.conduct
        data[32:36] = self.heating
        return data

    def step(self, wind):
        self.uniform.upload(self.pack(wind))
        self.program.dispatch(self.count, self.uniform, {
            "state": self.state, "nxt": self.nxt, "kind": self.kind, "radiation": self.radiation})
        self.state, self.nxt = self.nxt, self.state

    def read(self):
        state = self.state.download()
        if state.size != self.count * 9:
            raise RuntimeError(f"Field length {state.size} is not {self.count * 9}")
        return state.reshape(self.count, 9), self.radiation.download()
