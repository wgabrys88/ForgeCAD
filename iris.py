"""Iris Xe path. Blender Vulkan compute. Do not import this on NVIDIA.

One resident march runs every lattice stage back to back. Python does not
re-enter between substeps, so the GPU stays busy for the whole dispatch.
"""

# Workgroups that barrier together. Iris Xe kept 80 of these resident.
MARCH_GROUPS = 64

import time

from engine import *

# Vulkan field. The Warp kernels above stay for CUDA; this machine dispatches the same
# mathematics as float32 storage buffers. Channel numbers are the Python constants.
WIND_OFFSET = 48
DOMAIN_GLSL = f"""
struct Domain {{
  ivec4 n;
  vec4 air;
  vec4 timing;
  vec4 oxidation;
  vec4 aerosol;
  vec4 eq;
  vec4 flow;
  vec4 porous;
  vec4 moment;
  vec4 viscosity;
  vec4 heat;
  vec4 transfer;
  vec4 wind;
  ivec4 direction[{Q}];
  vec4 weight[{WEIGHT_PACKS}];
  vec4 surface[{MAX_MATERIALS}];
  vec4 chemistry[{MAX_MATERIALS}];
  vec4 pore[{MAX_MATERIALS}];
}};
"""
COMMON = (
    f"const int STATE_STRIDE = {STATE_STRIDE};\n"
    f"const int VEL_STRIDE = {VEL_STRIDE};\n"
    f"const int GAS_STRIDE = {GAS_STRIDE};\n"
    f"const int Q_COUNT = {Q};\n"
    f"const int FACE_COUNT = {FACE_LINKS};\n"
    f"const int WALL_STRIDE = 3;\n"
    f"const int S_SOLID = {S_SOLID};\nconst int S_FUEL = {S_FUEL};\nconst int S_VAPOR = {S_VAPOR};\n"
    f"const int S_RADIATION = {S_RADIATION};\nconst int S_GT = {S_GT};\nconst int S_GK = {S_GK};\n"
    f"const int S_GCP = {S_GCP};\nconst int S_ST = {S_ST};\nconst int S_SK = {S_SK};\n"
    f"const int S_SCP = {S_SCP};\nconst int S_POWER = {S_POWER};\nconst int S_EMISSION = {S_EMISSION};\n"
    f"const int S_BURNED = {S_BURNED};\nconst int S_STEAM = {S_STEAM};\n"
    f"const float VAPOR_SATURATION = {VAPOR_SATURATION:.6f};\n"
    + """
int addr(ivec3 p) {
  if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= domain.n.x || p.y >= domain.n.y || p.z >= domain.n.z)
    return -1;
  return p.x + domain.n.x * (p.y + domain.n.y * p.z);
}

ivec3 cell_of(int i) {
  int nx = domain.n.x;
  int nxy = nx * domain.n.y;
  return ivec3(i % nx, (i / nx) % domain.n.y, i / nxy);
}

ivec3 dir_of(int q) {
  return domain.direction[q].xyz;
}

float weight_of(int q) {
  vec4 packed = domain.weight[q >> 2];
  int lane = q & 3;
  if (lane == 0) return packed.x;
  if (lane == 1) return packed.y;
  if (lane == 2) return packed.z;
  return packed.w;
}

float equilibrium(vec3 e, vec3 u, float weight) {
  float align = dot(e, u);
  return weight * (1.0 + domain.eq.x * align + domain.eq.y * align * align - domain.eq.z * dot(u, u));
}

float viscosity_of(float t) {
  return domain.viscosity.x * pow(t / domain.viscosity.y, domain.viscosity.z) * domain.viscosity.w
      / (t + domain.heat.x) * t / (domain.air.x * domain.air.y);
}

float fourth(float t) {
  return t * t * t * t;
}

float harmonic(float a, float b) {
  return domain.moment.y * a * b / (a + b);
}

bool live(uint gid) {
  return gid < uint(domain.n.w);
}
""")
LOAD = {
    "velocity": "vec3 vel3(int i) { return vec3(velocity[i * VEL_STRIDE], velocity[i * VEL_STRIDE + 1], velocity[i * VEL_STRIDE + 2]); }\n",
    "prior": "vec3 prior3(int i) { return vec3(prior[i * VEL_STRIDE], prior[i * VEL_STRIDE + 1], prior[i * VEL_STRIDE + 2]); }\n",
    "wall": "vec3 wall3(int i) { return vec3(wall[i * WALL_STRIDE], wall[i * WALL_STRIDE + 1], wall[i * WALL_STRIDE + 2]); }\n",
    "jet": "vec3 jet3(int i) { return vec3(jet[i * WALL_STRIDE], jet[i * WALL_STRIDE + 1], jet[i * WALL_STRIDE + 2]); }\n",
    "gas": "vec4 gas4(int i) { return vec4(gas[i * GAS_STRIDE], gas[i * GAS_STRIDE + 1], gas[i * GAS_STRIDE + 2], gas[i * GAS_STRIDE + 3]); }\n",
}
DEVOL = """
float release_of(int j) {
  if (porosity[j] != 0.0 || cell[j * STATE_STRIDE + S_FUEL] <= 0.0) return 0.0;
  int m = int(material[j] + 0.5);
  vec4 law = domain.chemistry[m];
  float activation = clamp((cell[j * STATE_STRIDE + S_ST] - law.x) * law.y, 0.0, 1.0);
  if (activation == 0.0) return 0.0;
  float stock = cell[j * STATE_STRIDE + S_FUEL];
  return min(stock / float(FACE_COUNT), domain.air.z * law.z * activation * domain.timing.y / float(FACE_COUNT));
}
"""


class FieldBuffer:
    def __init__(self, values: np.ndarray):
        self.host = np.ascontiguousarray(values, np.float32).ravel()
        self.gpu = gpu.types.GPUStorageBuf(self.block())

    def block(self):
        return gpu.types.Buffer("FLOAT", (self.host.size,), self.host)

    def upload(self, values: np.ndarray):
        flat = np.ascontiguousarray(values, np.float32).ravel()
        if flat.shape != self.host.shape:
            raise ValueError(f"Field length {flat.size} does not match {self.host.size}")
        self.host[:] = flat
        self.gpu.update(self.block())

    def download(self) -> np.ndarray:
        raw = memoryview(self.gpu.read()).tobytes()
        if len(raw) != self.host.nbytes:
            raise RuntimeError(f"Readback is {len(raw)} bytes, expected {self.host.nbytes}")
        return np.frombuffer(raw, np.float32).copy()


class Uniform:
    def __init__(self, values: np.ndarray):
        self.host = np.ascontiguousarray(values, np.float32).ravel()
        self.gpu = gpu.types.GPUUniformBuf(self.block())

    def block(self):
        return gpu.types.Buffer("FLOAT", (self.host.size,), self.host)

    def upload(self):
        self.gpu.update(self.block())


class IntBuffer:
    def __init__(self, count: int):
        self.host = np.zeros(count, np.int32)
        self.gpu = gpu.types.GPUStorageBuf(self.block())

    def block(self):
        return gpu.types.Buffer("INT", (self.host.size,), self.host)

    def upload(self):
        self.gpu.update(self.block())

    def download(self) -> np.ndarray:
        raw = memoryview(self.gpu.read()).tobytes()
        if len(raw) != self.host.nbytes:
            raise RuntimeError(f"Readback is {len(raw)} bytes, expected {self.host.nbytes}")
        return np.frombuffer(raw, np.int32).copy()


class Program:
    def __init__(self, source: str, names: tuple[str, ...], kinds: dict[str, str] | None = None):
        info = gpu.types.GPUShaderCreateInfo()
        info.typedef_source(DOMAIN_GLSL)
        info.uniform_buf(0, "Domain", "domain")
        kinds = kinds or {}
        for slot, name in enumerate(names, start=1):
            info.storage_buf(slot, kinds.get(name, "float"), f"{name}[]", qualifiers={"READ", "WRITE"})
        info.local_group_size(WORKGROUP, 1, 1)
        loads = "".join(LOAD[name] for name in names if name in LOAD)
        info.compute_source(COMMON + loads + source)
        self.shader = gpu.shader.create_from_info(info)
        self.names = names

    def dispatch(self, threads: int, uniform: Uniform, bound: dict, groups: int | None = None):
        if groups is None:
            if threads <= 0:
                return
            groups = (threads + WORKGROUP - 1) // WORKGROUP
        elif groups <= 0:
            return
        self.shader.bind()
        self.shader.uniform_block("domain", uniform.gpu)
        for name in self.names:
            self.shader.storage_block(name, bound[name].gpu)
        gpu.compute.dispatch(self.shader, groups, 1, 1)


class FieldLibrary:
    def __init__(self):
        self.initialize = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  vec3 v = domain.wind.xyz * porosity[i];
  velocity[i * VEL_STRIDE] = v.x;
  velocity[i * VEL_STRIDE + 1] = v.y;
  velocity[i * VEL_STRIDE + 2] = v.z;
  for (int q = 0; q < Q_COUNT; q++)
    population[q * domain.n.w + i] = equilibrium(vec3(dir_of(q)), v, weight_of(q));
}
""", ("porosity", "velocity", "population"))
        self.expose = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (gid >= uint(domain.wind.w)) return;
  int i = int(freed[gid] + 0.5);
  vec3 v = wall3(i);
  velocity[i * VEL_STRIDE] = v.x;
  velocity[i * VEL_STRIDE + 1] = v.y;
  velocity[i * VEL_STRIDE + 2] = v.z;
  for (int q = 0; q < Q_COUNT; q++)
    population[q * domain.n.w + i] = equilibrium(vec3(dir_of(q)), v, weight_of(q));
}
""", ("wall", "velocity", "population", "freed"))
        march_names = ("porosity", "material", "wall", "jet", "velocity", "prior", "gas", "updated",
                       "cell", "population", "streamed", "curves", "pace", "wind_keys", "sync")
        self.temperatures = Program("""
vec3 properties(int m, float enthalpy) {
  float x = enthalpy / domain.surface[m].w;
  int k = clamp(int(x), 0, int(domain.transfer.w));
  float blend = x - float(k);
  int base = (m * int(domain.transfer.z) + k) * 3;
  return mix(vec3(curves[base], curves[base + 1], curves[base + 2]),
             vec3(curves[base + 3], curves[base + 4], curves[base + 5]), blend);
}

void temperature_from(int i, vec4 g) {
  vec3 gas_row = properties(0, g.x);
  vec3 solid_row = properties(int(material[i] + 0.5), cell[i * STATE_STRIDE + S_SOLID]);
  cell[i * STATE_STRIDE + S_GT] = gas_row.x;
  cell[i * STATE_STRIDE + S_GK] = gas_row.y;
  cell[i * STATE_STRIDE + S_GCP] = gas_row.z;
  cell[i * STATE_STRIDE + S_ST] = solid_row.x;
  cell[i * STATE_STRIDE + S_SK] = solid_row.y;
  cell[i * STATE_STRIDE + S_SCP] = solid_row.z;
}

void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  int b = i * GAS_STRIDE;
  temperature_from(i, vec4(gas[b], gas[b + 1], gas[b + 2], gas[b + 3]));
}
""", ("material", "gas", "cell", "curves"))
        self.march = Program(DEVOL + """
vec3 properties(int m, float enthalpy) {
  float x = enthalpy / domain.surface[m].w;
  int k = clamp(int(x), 0, int(domain.transfer.w));
  float blend = x - float(k);
  int base = (m * int(domain.transfer.z) + k) * 3;
  return mix(vec3(curves[base], curves[base + 1], curves[base + 2]),
             vec3(curves[base + 3], curves[base + 4], curves[base + 5]), blend);
}

void device_barrier() {
  int groups = int(gl_NumWorkGroups.x);
  memoryBarrierBuffer();
  barrier();
  if (gl_LocalInvocationID.x == 0u) {
    int slot = 4 + int(gl_WorkGroupID.x);
    int s = sync[slot] ^ 1;
    sync[slot] = s;
    int mine = atomicAdd(sync[0], 1);
    if (mine == groups - 1) {
      atomicExchange(sync[0], 0);
      atomicExchange(sync[1], s);
    } else {
      int spins = 0;
      while (atomicAdd(sync[1], 0) != s && spins < 1000000) spins++;
      if (spins >= 1000000) atomicExchange(sync[3], 1);
    }
  }
  barrier();
  memoryBarrierBuffer();
}

vec3 wind_of(float seconds) {
  int n = int(pace[4] + 0.5);
  vec3 w = vec3(0.0);
  if (n > 1) {
    float period = wind_keys[(n - 1) * 3];
    float t = mod(seconds, period);
    for (int k = 0; k < 7; k++) {
      if (k + 1 >= n) break;
      float t0 = wind_keys[k * 3];
      float t1 = wind_keys[(k + 1) * 3];
      if (t < t1 || k + 2 >= n) {
        float span = max(t1 - t0, 1e-6);
        float f = 0.5 - 0.5 * cos(3.14159265 * (t - t0) / span);
        float speed = mix(wind_keys[k * 3 + 1], wind_keys[(k + 1) * 3 + 1], f);
        float delta = mod(wind_keys[(k + 1) * 3 + 2] - wind_keys[k * 3 + 2] + 540.0, 360.0) - 180.0;
        float angle = radians(wind_keys[k * 3 + 2] + f * delta);
        w = speed * vec3(cos(angle), sin(angle), 0.0);
        break;
      }
    }
  }
  return w * domain.timing.y / domain.timing.x;
}

float pop_src(int q, int i, int step) {
  int index = q * domain.n.w + i;
  if ((step & 1) == 0) return population[index];
  return streamed[index];
}

void store_pop(int q, int i, int step, float val) {
  int index = q * domain.n.w + i;
  if ((step & 1) == 0) streamed[index] = val;
  else population[index] = val;
}

vec3 vel_src(int i, int step) {
  if ((step & 1) == 0) return vel3(i);
  return prior3(i);
}

vec3 vel_written(int i, int step) {
  if ((step & 1) == 0) return prior3(i);
  return vel3(i);
}

void store_vel(int i, int step, vec3 v, int write_rho, float rho) {
  int b = i * VEL_STRIDE;
  if ((step & 1) == 0) {
    prior[b] = v.x;
    prior[b + 1] = v.y;
    prior[b + 2] = v.z;
    if (write_rho != 0) prior[b + 3] = rho;
  } else {
    velocity[b] = v.x;
    velocity[b + 1] = v.y;
    velocity[b + 2] = v.z;
    if (write_rho != 0) velocity[b + 3] = rho;
  }
}

vec4 gas_src(int i, int step) {
  int b = i * GAS_STRIDE;
  if ((step & 1) == 0) return vec4(gas[b], gas[b + 1], gas[b + 2], gas[b + 3]);
  return vec4(updated[b], updated[b + 1], updated[b + 2], updated[b + 3]);
}

vec4 gas_written(int i, int step) {
  int b = i * GAS_STRIDE;
  if ((step & 1) == 0) return vec4(updated[b], updated[b + 1], updated[b + 2], updated[b + 3]);
  return vec4(gas[b], gas[b + 1], gas[b + 2], gas[b + 3]);
}

void store_gas(int i, int step, vec4 g) {
  int b = i * GAS_STRIDE;
  if ((step & 1) == 0) {
    updated[b] = g.x;
    updated[b + 1] = g.y;
    updated[b + 2] = g.z;
    updated[b + 3] = g.w;
  } else {
    gas[b] = g.x;
    gas[b + 1] = g.y;
    gas[b + 2] = g.z;
    gas[b + 3] = g.w;
  }
}

void temperature_from(int i, vec4 g) {
  vec3 gas_row = properties(0, g.x);
  vec3 solid_row = properties(int(material[i] + 0.5), cell[i * STATE_STRIDE + S_SOLID]);
  cell[i * STATE_STRIDE + S_GT] = gas_row.x;
  cell[i * STATE_STRIDE + S_GK] = gas_row.y;
  cell[i * STATE_STRIDE + S_GCP] = gas_row.z;
  cell[i * STATE_STRIDE + S_ST] = solid_row.x;
  cell[i * STATE_STRIDE + S_SK] = solid_row.y;
  cell[i * STATE_STRIDE + S_SCP] = solid_row.z;
}

float moisture_of(int j) {
  if (porosity[j] != 0.0) return 0.0;
  vec4 law = domain.chemistry[int(material[j] + 0.5)];
  if (law.z != 0.0 || law.w <= 0.0) return 0.0;
  return law.w * domain.timing.y / float(FACE_COUNT);
}

void radiate_cell(int i) {
  float p = porosity[i];
  if (p == 1.0) return;
  ivec3 x = cell_of(i);
  int m = int(material[i] + 0.5);
  float e = domain.surface[m].x;
  if (e <= 0.0) {
    cell[i * STATE_STRIDE + S_RADIATION] = 0.0;
    return;
  }
  float local = fourth(cell[i * STATE_STRIDE + S_ST]);
  float flux = 0.0;
  for (int q = 1; q <= FACE_COUNT; q++) {
    ivec3 ray = dir_of(q);
    ivec3 cursor = x + ray;
    int j = addr(cursor);
    if (j < 0 || porosity[j] == 1.0) {
      while (j >= 0) {
        if (porosity[j] < 1.0) break;
        cursor += ray;
        j = addr(cursor);
      }
      float remote = fourth(domain.air.x);
      float eff = e * (1.0 - p);
      if (j >= 0) {
        float other = domain.surface[int(material[j] + 0.5)].x;
        remote = fourth(cell[j * STATE_STRIDE + S_ST]);
        if (other > 0.0)
          eff = (1.0 - max(p, porosity[j])) / (1.0 / e + 1.0 / other - 1.0);
        else
          eff = 0.0;
      }
      flux += eff * (remote - local);
    }
  }
  cell[i * STATE_STRIDE + S_RADIATION] = domain.moment.w * flux / domain.timing.x;
}

void flow_cell(int i, int step, vec3 breeze) {
  int count = domain.n.w;
  float p = porosity[i];
  if (p == 0.0) {
    store_vel(i, step, wall3(i), 0, 0.0);
    return;
  }
  ivec3 pos = cell_of(i);
  float rho = 0.0;
  vec3 momentum = vec3(0.0);
  vec3 normal = vec3(0.0);
  vec3 shear = vec3(0.0);
  for (int q = 0; q < Q_COUNT; q++) {
    ivec3 direction = dir_of(q);
    vec3 e = vec3(direction);
    float w = weight_of(q);
    ivec3 src = pos - direction;
    int j = addr(src);
    float val = 0.0;
    if (j < 0) {
      vec3 prior = vel_src(i, step);
      vec3 outward = vec3(0.0);
      bool wind_in = false;
      if (src.x < 0) { outward.x = -1.0; wind_in = wind_in || breeze.x > 0.0; }
      else if (src.x >= domain.n.x) { outward.x = 1.0; wind_in = wind_in || breeze.x < 0.0; }
      if (src.y < 0) { outward.y = -1.0; wind_in = wind_in || breeze.y > 0.0; }
      else if (src.y >= domain.n.y) { outward.y = 1.0; wind_in = wind_in || breeze.y < 0.0; }
      if (src.z < 0) { outward.z = -1.0; wind_in = wind_in || breeze.z > 0.0; }
      else if (src.z >= domain.n.z) { outward.z = 1.0; wind_in = wind_in || breeze.z < 0.0; }
      vec3 boundary = (wind_in || dot(prior, outward) <= 0.0) ? breeze : prior;
      val = equilibrium(e, boundary, w);
    } else if (porosity[j] == 0.0) {
      int reverse = q + 2 * (q % 2) - 1;
      val = max(0.0, pop_src(reverse, i, step) + domain.flow.x * w * dot(e, wall3(j)));
    } else {
      val = pop_src(q, j, step);
    }
    rho += val;
    momentum += val * e;
    normal += val * e * e;
    shear += val * vec3(e.x * e.y, e.x * e.z, e.y * e.z);
  }
  vec3 u = momentum / rho;
  normal -= rho * (u * u + vec3(domain.eq.w));
  shear -= rho * vec3(u.x * u.y, u.x * u.z, u.y * u.z);
  float stress = sqrt(dot(normal, normal) + domain.moment.y * dot(shear, shear));
  float t = cell[i * STATE_STRIDE + S_GT];
  float nu = viscosity_of(t);
  float dx = domain.timing.x;
  float dt = domain.timing.y;
  float tau = domain.flow.y + domain.flow.z * nu * dt / (dx * dx);
  float cs = domain.timing.w;
  tau = domain.flow.y * (tau + sqrt(tau * tau + domain.flow.w * cs * cs * stress / rho));
  vec3 force = vec3(0.0, 0.0, domain.timing.z * dt * dt / dx * (1.0 - domain.air.x / t));
  vec3 target = u + force;
  if (p < 1.0) {
    int m = int(material[i] + 0.5);
    float scale = domain.surface[m].y;
    if (scale == 0.0) scale = dx;
    float ratio = (1.0 - p) / scale;
    float pore = p * p * p;
    float a = 1.0 + domain.porous.x * nu * dt * ratio * ratio / pore;
    float b = domain.porous.y * dx * ratio / pore;
    vec3 wallv = wall3(i);
    vec3 rel = target - wallv;
    target = wallv + domain.porous.z * rel / (a + sqrt(a * a + domain.moment.z * b * length(rel)));
  }
  float relaxation = 1.0 - 1.0 / tau;
  vec3 port = jet3(i);
  if (dot(port, port) > 0.0) {
    target = port;
    rho = 1.0;
    relaxation = 0.0;
  }
  store_vel(i, step, target, 1, rho);
  float factor = 1.0;
  float delta[Q_COUNT];
  for (int q = 0; q < Q_COUNT; q++) {
    vec3 e = vec3(dir_of(q));
    vec3 diag = e * e - vec3(domain.eq.w);
    vec3 off = vec3(e.x * e.y, e.x * e.z, e.y * e.z);
    float dq = domain.eq.y * weight_of(q) * relaxation * (dot(diag, normal) + domain.moment.y * dot(off, shear));
    delta[q] = dq;
    if (dq < 0.0)
      factor = min(factor, -domain.porous.w * rho * equilibrium(e, target, weight_of(q)) / dq);
  }
  for (int q = 0; q < Q_COUNT; q++)
    store_pop(q, i, step, rho * equilibrium(vec3(dir_of(q)), target, weight_of(q)) + factor * delta[q]);
}

void vapor_cell(int i) {
  if (porosity[i] <= 0.0) return;
  ivec3 pos = cell_of(i);
  float added = 0.0;
  float moist = 0.0;
  for (int q = 1; q <= FACE_COUNT; q++) {
    int j = addr(pos + dir_of(q));
    if (j >= 0) {
      added += release_of(j);
      moist += moisture_of(j);
    }
  }
  cell[i * STATE_STRIDE + S_VAPOR] += added;
  cell[i * STATE_STRIDE + S_STEAM] += moist;
}

void fuel_cell(int i) {
  float amount = release_of(i);
  if (amount == 0.0) return;
  ivec3 pos = cell_of(i);
  int exposed = 0;
  for (int q = 1; q <= FACE_COUNT; q++) {
    int j = addr(pos + dir_of(q));
    if (j >= 0 && porosity[j] > 0.0) exposed++;
  }
  cell[i * STATE_STRIDE + S_FUEL] -= amount * float(exposed);
}

void exchange_cell(int i, int step) {
  float p = porosity[i];
  ivec3 pos = cell_of(i);
  vec4 g = gas_src(i, step);
  vec3 fluid = vec3(cell[i * STATE_STRIDE + S_GT], cell[i * STATE_STRIDE + S_GK], cell[i * STATE_STRIDE + S_GCP]);
  vec3 body = vec3(cell[i * STATE_STRIDE + S_ST], cell[i * STATE_STRIDE + S_SK], cell[i * STATE_STRIDE + S_SCP]);
  int m = int(material[i] + 0.5);
  vec4 ambient = vec4(0.0, domain.air.z, 0.0, 0.0);
  float diff = domain.timing.y / (domain.timing.x * domain.timing.x);
  float gas_heat = 0.0;
  float solid_heat = cell[i * STATE_STRIDE + S_RADIATION] * domain.timing.y;
  vec4 incoming = vec4(0.0);
  float inflow = 0.0;
  vec3 self_v = vel_written(i, step);
  for (int q = 1; q <= FACE_COUNT; q++) {
    ivec3 axis = dir_of(q);
    int j = addr(pos + axis);
    if (j < 0) {
      float face = max(0.0, -dot(vec3(axis), self_v));
      incoming += face * ambient;
      inflow += face;
    } else {
      float r = porosity[j];
      if (p < 1.0 && r < 1.0) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_ST], cell[j * STATE_STRIDE + S_SK], cell[j * STATE_STRIDE + S_SCP]);
        solid_heat += diff * (1.0 - max(p, r)) * harmonic(neighbour.y, body.y) * (neighbour.x - body.x);
      }
      if (p > 0.0 && r > 0.0) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_GT], cell[j * STATE_STRIDE + S_GK], cell[j * STATE_STRIDE + S_GCP]);
        float overlap = min(p, r);
        gas_heat += overlap * diff * harmonic(neighbour.y, fluid.y) * (neighbour.x - fluid.x);
        float face = -domain.moment.x * dot(vec3(axis), self_v + vel_written(j, step));
        float coeff = overlap / p * (max(face, 0.0) + domain.air.w * diff);
        incoming += coeff * gas_src(j, step);
        inflow += coeff;
      }
      if (p > r) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_ST], cell[j * STATE_STRIDE + S_SK], cell[j * STATE_STRIDE + S_SCP]);
        gas_heat += (p - r) * diff * harmonic(fluid.y, neighbour.y) * (neighbour.x - fluid.x);
      } else if (r > p) {
        vec3 neighbour = vec3(cell[j * STATE_STRIDE + S_GT], cell[j * STATE_STRIDE + S_GK], cell[j * STATE_STRIDE + S_GCP]);
        solid_heat += (r - p) * diff * harmonic(body.y, neighbour.y) * (neighbour.x - body.x);
      }
    }
  }
  if (p > 0.0) {
    g = (g + incoming) / (1.0 + inflow);
    g.x += gas_heat / p;
    g.z += cell[i * STATE_STRIDE + S_VAPOR] / p;
    float steam = cell[i * STATE_STRIDE + S_STEAM] / p;
    if (steam > 0.0) {
      float room = max(0.0, VAPOR_SATURATION - g.w);
      g.w += min(steam, room);
    }
    cell[i * STATE_STRIDE + S_VAPOR] = 0.0;
    cell[i * STATE_STRIDE + S_STEAM] = 0.0;
    if (p < 1.0) {
      float diameter = domain.surface[m].y;
      if (diameter == 0.0) diameter = domain.timing.x;
      float nu = viscosity_of(fluid.x);
      float re = length(self_v - wall3(i)) * domain.timing.x * diameter / (domain.timing.y * nu);
      float pr = nu * fluid.z / fluid.y;
      float film = (domain.heat.y + domain.heat.z * pow(re, domain.heat.w) * pow(pr, domain.transfer.x))
                 * fluid.y / diameter;
      float coupling = domain.transfer.y * (1.0 - p) * film * domain.timing.y / diameter;
      float inverse = 1.0 / (p * fluid.z) + 1.0 / ((1.0 - p) * body.z);
      float moved = coupling * (body.x - fluid.x) / (1.0 + coupling * inverse);
      g.x += moved / p;
      solid_heat -= moved;
    }
    vec4 law = domain.chemistry[m];
    float released = 0.0;
    if (cell[i * STATE_STRIDE + S_FUEL] > 0.0 && p < 1.0) {
      float heated = clamp((body.x - law.x) * law.y, 0.0, 1.0);
      float react = g.y * (1.0 - exp(-law.z * heated * domain.timing.y));
      float owned = domain.pore[m].x;
      if (owned > 0.0 && p > owned)
        react *= owned * (1.0 - p) / ((1.0 - owned) * p);
      float consumed = min(react, cell[i * STATE_STRIDE + S_FUEL] * (1.0 - p) / p);
      cell[i * STATE_STRIDE + S_FUEL] -= consumed * p / (1.0 - p);
      released = consumed * (1.0 - law.w);
      g.y -= released;
      g.z += consumed * law.w;
      g.w += consumed * domain.surface[m].z;
      solid_heat += released * p * domain.oxidation.w;
    }
    float activation = clamp((fluid.x - domain.oxidation.x) * domain.oxidation.y, 0.0, 1.0);
    float flame = min(g.y, g.z) * (1.0 - exp(-domain.oxidation.z * activation * domain.timing.y));
    g.y -= flame;
    g.z -= flame;
    g.x += flame * domain.oxidation.w;
    g.w = (g.w + domain.aerosol.x * flame) * exp(-activation * g.y * domain.aerosol.y * domain.timing.y);
    if (dot(jet3(i), jet3(i)) > 0.0) g = ambient;
    float produced = (flame + released) * p;
    cell[i * STATE_STRIDE + S_BURNED] += produced;
    cell[i * STATE_STRIDE + S_POWER] = produced * domain.oxidation.w / domain.timing.y;
    cell[i * STATE_STRIDE + S_EMISSION] = flame * p * domain.oxidation.w / domain.timing.y;
  } else {
    g = ambient;
    cell[i * STATE_STRIDE + S_POWER] = 0.0;
    cell[i * STATE_STRIDE + S_EMISSION] = 0.0;
  }
  if (p < 1.0)
    cell[i * STATE_STRIDE + S_SOLID] += solid_heat / (1.0 - p);
  store_gas(i, step, g);
}

void phase_temperature_primary() {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride) {
    int b = i * GAS_STRIDE;
    temperature_from(i, vec4(gas[b], gas[b + 1], gas[b + 2], gas[b + 3]));
  }
  device_barrier();
}

void phase_radiate() {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride)
    radiate_cell(i);
  device_barrier();
}

void phase_flow(int step, vec3 breeze) {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride)
    flow_cell(i, step, breeze);
  device_barrier();
}

void phase_vapor() {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride)
    vapor_cell(i);
  device_barrier();
}

void phase_fuel() {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride)
    fuel_cell(i);
  device_barrier();
}

void phase_exchange(int step) {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride)
    exchange_cell(i, step);
  device_barrier();
}

void phase_temperature(int step) {
  int stride = int(gl_NumWorkGroups.x) * int(gl_WorkGroupSize.x);
  for (int i = int(gl_GlobalInvocationID.x); i < domain.n.w; i += stride)
    temperature_from(i, gas_written(i, step));
  device_barrier();
}

void main() {
  int frame0 = int(pace[0] + 0.5);
  int frames = int(pace[1] + 0.5);
  int steps = int(pace[2] + 0.5);
  float fps = pace[3];
  phase_temperature_primary();
  for (int f = 0; f < frames; f++) {
    phase_radiate();
    for (int s = 0; s < steps; s++) {
      int tick = f * steps + s;
      float seconds = (float(frame0 + f) - 2.0 + (float(s) + 0.5) / float(steps)) / fps;
      vec3 breeze = wind_of(seconds);
      phase_flow(tick, breeze);
      phase_vapor();
      phase_fuel();
      phase_exchange(tick);
      phase_temperature(tick);
    }
  }
}
""", march_names, {"sync": "int"})
        self.proof = Program("""
void main() {
  proof[0] = float(domain.n.x);
  proof[1] = domain.air.x;
  proof[2] = domain.timing.x;
  proof[3] = domain.timing.z;
  proof[4] = float(domain.direction[1].x);
  proof[5] = float(domain.direction[2].x);
  proof[6] = domain.weight[0].x;
  proof[7] = domain.surface[0].x;
}
""", ("proof",))
        print("Field shaders ready", flush=True)


class Ready:
    is_complete = True


class VulkanSolver:
    """Float32 lattice on Blender gpu.compute. The Warp kernels remain the CUDA path."""

    def __init__(self, scene: Scene, items: tuple[Item, ...], grid: Grid, config: Config,
                 objects: list[bpy.types.Object], calm: bool, shaders: FieldLibrary,
                 bodies=()):
        self.grid, self.config, self.shaders = grid, config, shaders
        self.wind = () if calm else scene.wind
        self.dx, self.dt, self.steps = paces(config, grid, self.wind, items)
        self.scale = self.dx / self.dt
        self.tables = Tables(scene.materials, config)
        static = sample_environment(grid, scene.environment, objects, self.tables)
        self.geo = Occupancy(grid, items, self.tables, static, self.scale, bodies)
        self.buried = np.zeros((grid.count, 2), np.float64)
        self.buried[:, 1] = self.tables.capacity[static[0]]
        self.done = Ready()
        self.wall_end = None
        self.substep = 0
        count = grid.count
        cell = np.zeros((count, STATE_STRIDE), np.float32)
        cell[:, S_FUEL] = self.tables.capacity[self.geo.mid]
        gas = np.zeros((count, GAS_STRIDE), np.float32)
        gas[:, GAS_OXYGEN] = config.air_density * config.oxygen
        prime_state(gas, cell[:, S_SOLID], self.geo, scene)
        velocity = np.zeros((count, VEL_STRIDE), np.float32)
        velocity[:, 3] = 1.
        self.host_cell = cell
        self.solid = cell[:, S_SOLID].astype(np.float64)
        self.fuel = cell[:, S_FUEL].astype(np.float64)
        self.cell = FieldBuffer(cell)
        self.gas = FieldBuffer(gas)
        self.updated = FieldBuffer(np.zeros_like(gas))
        self.velocity = FieldBuffer(velocity)
        self.prior = FieldBuffer(velocity.copy())
        self.population = FieldBuffer(np.zeros(count * Q, np.float32))
        self.streamed = FieldBuffer(np.zeros(count * Q, np.float32))
        self.porosity = FieldBuffer(self.geo.p)
        self.material = FieldBuffer(self.geo.mid.astype(np.float32))
        self.wall = FieldBuffer(self.geo.wall)
        self.jet = FieldBuffer(self.geo.jet)
        self.curves = FieldBuffer(self.tables.curves.reshape(-1))
        self.freed = FieldBuffer(np.zeros(count, np.float32))
        self.proof = FieldBuffer(np.zeros(8, np.float32))
        self.wind_count = len(self.wind)
        wind_flat = (np.array(self.wind, np.float32).reshape(-1) if self.wind_count
                     else np.zeros(3, np.float32))
        self.wind_keys = FieldBuffer(wind_flat)
        self.pace = FieldBuffer(np.zeros(8, np.float32))
        self.sync = IntBuffer(4 + MARCH_GROUPS)
        self.domain_values = self.pack_domain(wind_at(self.wind, 0.) / self.scale)
        self.uniform = Uniform(self.domain_values)
        self.check_domain()
        bound = self.bindings()
        self.shaders.initialize.dispatch(count, self.uniform, bound)
        prior = dict(bound)
        prior["velocity"] = self.prior
        self.shaders.initialize.dispatch(count, self.uniform, prior)
        self.shaders.temperatures.dispatch(count, self.uniform, bound)

    def pack_domain(self, wind: np.ndarray) -> np.ndarray:
        values = np.zeros(DOMAIN_FLOATS, np.float32)
        ints = values.view(np.int32)
        cursor = 0

        def ivec(row):
            nonlocal cursor
            ints[cursor:cursor + 4] = row
            cursor += 4

        def vec(row):
            nonlocal cursor
            values[cursor:cursor + 4] = row
            cursor += 4

        shape = self.grid.shape.astype(int)
        ivec((int(shape[0]), int(shape[1]), int(shape[2]), int(self.grid.count)))
        vec((self.config.ambient_c + K0, self.config.air_density,
             self.config.air_density * self.config.oxygen, self.config.diffusivity))
        vec((self.dx, self.dt, self.config.gravity, self.config.smagorinsky))
        vec((self.config.gas_ignition_c + K0, 1. / (self.config.gas_hot_c - self.config.gas_ignition_c),
             self.config.oxidation_rate, self.config.heat_per_oxygen))
        vec((self.config.gas_soot_yield, self.config.soot_oxidation, float(Q), float(FACE_LINKS)))
        vec((EQ_LINEAR, EQ_QUADRATIC, EQ_SPEED, CS2))
        vec((BOUNCE, TAU_HALF, TAU_VISC, SMAG))
        vec((ERGUN_VISC, ERGUN_INERTIA, POROUS_SOLVE, POSITIVITY))
        vec((HALF, SHEAR_WEIGHT, FOUR, STEFAN))
        vec((VISC_REF, VISC_T0, VISC_EXP, VISC_SUTHERLAND))
        vec((VISC_OFFSET, NUSSELT_BASE, NUSSELT_RE, NUSSELT_EXP))
        vec((PR_EXP, SPECIFIC_AREA, float(TABLE_COUNT), float(TABLE_COUNT - 2)))
        if cursor != WIND_OFFSET:
            raise RuntimeError(f"Wind uniform starts at {cursor}, expected {WIND_OFFSET}")
        vec((float(wind[0]), float(wind[1]), float(wind[2]), float(self.grid.count)))
        for direction in LATTICE_DIRECTIONS:
            ivec((int(direction[0]), int(direction[1]), int(direction[2]), 0))
        packed = np.zeros(WEIGHT_PACKS * 4, np.float32)
        packed[:Q] = LATTICE_WEIGHTS
        for row in packed.reshape(WEIGHT_PACKS, 4):
            vec(row)
        if len(self.tables.rows) > MAX_MATERIALS:
            raise ValueError(f"Material table holds {MAX_MATERIALS} rows")
        surface = np.zeros((MAX_MATERIALS, 4), np.float32)
        chemistry = np.zeros((MAX_MATERIALS, 4), np.float32)
        pore = np.zeros((MAX_MATERIALS, 4), np.float32)
        for index, material in enumerate(self.tables.rows):
            inverse = 1. / (material.hot_c - material.ignition_c) if material.rate else 0.
            surface[index] = (material.emissivity, material.particle_mm * MM,
                              material.soot_yield, float(self.tables.step[index]))
            chemistry[index] = (material.ignition_c + K0, inverse, material.rate, material.volatile_share)
            pore[index, 0] = material.void
        for row in surface:
            vec(row)
        for row in chemistry:
            vec(row)
        for row in pore:
            vec(row)
        if cursor != DOMAIN_FLOATS:
            raise RuntimeError(f"Domain uniform is {cursor} floats, expected {DOMAIN_FLOATS}")
        self.surface0 = float(surface[0, 0])
        return values

    def check_domain(self):
        self.shaders.proof.dispatch(1, self.uniform, self.bindings())
        got = self.proof.download()
        expected = np.array((self.grid.shape[0], self.config.ambient_c + K0, self.dx, self.config.gravity,
                             LATTICE_DIRECTIONS[1][0], LATTICE_DIRECTIONS[2][0], LATTICE_REST, self.surface0),
                            np.float32)
        if not np.array_equal(got, expected):
            raise RuntimeError(f"Domain uniform layout {got.tolist()} != {expected.tolist()}")

    def bindings(self) -> dict:
        return {"porosity": self.porosity, "material": self.material, "wall": self.wall, "jet": self.jet,
                "velocity": self.velocity, "prior": self.prior, "gas": self.gas, "updated": self.updated,
                "cell": self.cell, "population": self.population, "streamed": self.streamed,
                "curves": self.curves, "freed": self.freed, "proof": self.proof,
                "pace": self.pace, "wind_keys": self.wind_keys, "sync": self.sync}

    def set_wind(self, wind: np.ndarray, launch: float | None = None):
        self.domain_values[WIND_OFFSET:WIND_OFFSET + 3] = np.array(wind, np.float32)
        self.domain_values[WIND_OFFSET + 3] = float(self.grid.count if launch is None else launch)
        self.uniform.host[:] = self.domain_values
        self.uniform.upload()

    def carry_fields(self, shift: tuple[int, int, int]):
        def bind(buffer, stride: int, population: bool = False):
            return buffer.download, buffer.upload, stride, population

        shift_stored(self.grid, shift, (
            bind(self.velocity, VEL_STRIDE),
            bind(self.prior, VEL_STRIDE),
            bind(self.gas, GAS_STRIDE),
            bind(self.population, Q, True),
        ))

    def upload_geom(self):
        geo = self.geo
        self.porosity.upload(geo.p)
        self.material.upload(geo.mid.astype(np.float32))
        self.wall.upload(geo.wall)
        self.jet.upload(geo.jet)

    def expose(self, freed: np.ndarray):
        slots = np.zeros(self.grid.count, np.float32)
        slots[:freed.size] = freed
        self.freed.upload(slots)
        wind = self.domain_values[WIND_OFFSET:WIND_OFFSET + 3].copy()
        self.set_wind(wind, float(freed.size))
        self.shaders.expose.dispatch(int(freed.size), self.uniform, self.bindings())
        self.set_wind(wind)

    def move(self, poses: np.ndarray):
        def read():
            return self.solid.copy(), self.fuel.copy()

        def write(energy, fuel):
            self.solid, self.fuel = energy, fuel
            self.host_cell[:, S_SOLID] = energy
            self.host_cell[:, S_FUEL] = fuel
            self.cell.upload(self.host_cell)

        relocate_bodies(self, poses, self.expose, read, write, self.upload_geom)

    def march(self, frame: int, frames: int) -> None:
        """Run `frames` lattice frames, starting at `frame`, in one GPU dispatch."""
        if frames <= 0:
            return
        self.pace.upload(np.array((frame, frames, self.steps, float(self.config.fps),
                                   float(self.wind_count), 0., 0., 0.), np.float32))
        self.sync.host.fill(0)
        self.sync.upload()
        self.shaders.march.dispatch(0, self.uniform, self.bindings(), groups=MARCH_GROUPS)
        if int(self.sync.download()[3]):
            raise RuntimeError("Iris Xe workgroup barrier did not complete")
        if (frames * self.steps) & 1:
            self.velocity, self.prior = self.prior, self.velocity
            self.population, self.streamed = self.streamed, self.population
            self.gas, self.updated = self.updated, self.gas

    def saturate(self, wall_end: float, frame: int = 2) -> int:
        """Keep the GPU in march dispatches until the wall clock. Returns the last finished frame."""
        completed = frame - 1
        each = None
        while time.perf_counter() < wall_end:
            remain = wall_end - time.perf_counter()
            per = 1
            if each is not None and each > 0.:
                per = max(1, min(96, int(0.30 / each), int(remain / each)))
            started = time.perf_counter()
            self.march(frame, per)
            each = max(time.perf_counter() - started, 1e-6) / per
            completed = frame + per - 1
            frame += per
        self.substep = self.steps
        return completed

    def advance(self, poses: np.ndarray, frame: int):
        self.move(poses)
        self.substep = 0
        self.batch(frame)

    def batch(self, frame: int):
        if self.wall_end is None:
            raise RuntimeError("Simulation clock is unset")
        if time.perf_counter() >= self.wall_end or self.substep >= self.steps:
            return
        self.march(frame, 1)
        self.substep = self.steps

    def snapshot(self, frame: int) -> Arrays:
        count = self.grid.count
        cell = self.cell.download().reshape(count, STATE_STRIDE)
        gas = self.gas.download().reshape(count, GAS_STRIDE)
        velocity = self.velocity.download().reshape(count, VEL_STRIDE)
        self.host_cell = cell
        self.solid = cell[:, S_SOLID].astype(np.float64)
        self.fuel = cell[:, S_FUEL].astype(np.float64)
        data = dict(pose=self.geo.poses, void=self.geo.p, owner=self.geo.owner, material=self.geo.mid,
                    velocity=velocity[:, :3] * self.scale, gas=gas, temperature=cell[:, S_GT],
                    rho=velocity[:, 3], surface=cell[:, S_ST], flame=cell[:, S_EMISSION],
                    power=cell[:, S_POWER], fuel=self.fuel, oxygen_used=cell[:, S_BURNED].astype(np.float64),
                    wind=wind_at(self.wind, (frame - 1) / self.config.fps))
        return require_physical(frame, data)
