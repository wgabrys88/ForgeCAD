"""Iris Xe path. Blender Vulkan compute. Do not import this on NVIDIA."""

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


class Program:
    def __init__(self, source: str, names: tuple[str, ...]):
        info = gpu.types.GPUShaderCreateInfo()
        info.typedef_source(DOMAIN_GLSL)
        info.uniform_buf(0, "Domain", "domain")
        for slot, name in enumerate(names, start=1):
            info.storage_buf(slot, "float", f"{name}[]", qualifiers={"READ", "WRITE"})
        info.local_group_size(WORKGROUP, 1, 1)
        loads = "".join(LOAD[name] for name in names if name in LOAD)
        info.compute_source(COMMON + loads + source)
        self.shader = gpu.shader.create_from_info(info)
        self.names = names

    def dispatch(self, threads: int, uniform: Uniform, bound: dict[str, FieldBuffer]):
        if threads <= 0:
            return
        self.shader.bind()
        self.shader.uniform_block("domain", uniform.gpu)
        for name in self.names:
            self.shader.storage_block(name, bound[name].gpu)
        gpu.compute.dispatch(self.shader, (threads + WORKGROUP - 1) // WORKGROUP, 1, 1)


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
        self.flow = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  int count = domain.n.w;
  float p = porosity[i];
  if (p == 0.0) {
    vec3 v = wall3(i);
    velocity[i * VEL_STRIDE] = v.x;
    velocity[i * VEL_STRIDE + 1] = v.y;
    velocity[i * VEL_STRIDE + 2] = v.z;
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
      vec3 wind = domain.wind.xyz;
      vec3 prior = prior3(i);
      vec3 outward = vec3(0.0);
      bool wind_in = false;
      if (src.x < 0) { outward.x = -1.0; wind_in = wind_in || wind.x > 0.0; }
      else if (src.x >= domain.n.x) { outward.x = 1.0; wind_in = wind_in || wind.x < 0.0; }
      if (src.y < 0) { outward.y = -1.0; wind_in = wind_in || wind.y > 0.0; }
      else if (src.y >= domain.n.y) { outward.y = 1.0; wind_in = wind_in || wind.y < 0.0; }
      if (src.z < 0) { outward.z = -1.0; wind_in = wind_in || wind.z > 0.0; }
      else if (src.z >= domain.n.z) { outward.z = 1.0; wind_in = wind_in || wind.z < 0.0; }
      // A still lid has no vertical wind, so it was fed its own downdraft.
      vec3 boundary = (wind_in || dot(prior, outward) <= 0.0) ? wind : prior;
      val = equilibrium(e, boundary, w);
    } else if (porosity[j] == 0.0) {
      int reverse = q + 2 * (q % 2) - 1;
      val = max(0.0, population[reverse * count + i] + domain.flow.x * w * dot(e, wall3(j)));
    } else {
      val = population[q * count + j];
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
  velocity[i * VEL_STRIDE] = target.x;
  velocity[i * VEL_STRIDE + 1] = target.y;
  velocity[i * VEL_STRIDE + 2] = target.z;
  velocity[i * VEL_STRIDE + 3] = rho;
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
    streamed[q * count + i] = rho * equilibrium(vec3(dir_of(q)), target, weight_of(q)) + factor * delta[q];
}
""", ("porosity", "material", "wall", "jet", "velocity", "prior", "cell", "population", "streamed"))
        self.vapor = Program(DEVOL + """
float moisture_of(int j) {
  if (porosity[j] != 0.0) return 0.0;
  vec4 law = domain.chemistry[int(material[j] + 0.5)];
  if (law.z != 0.0 || law.w <= 0.0) return 0.0;
  return law.w * domain.timing.y / float(FACE_COUNT);
}

void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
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
""", ("porosity", "material", "cell"))
        self.fuel = Program(DEVOL + """
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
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
""", ("porosity", "material", "cell"))
        self.exchange = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  float p = porosity[i];
  ivec3 pos = cell_of(i);
  vec4 g = gas4(i);
  vec3 fluid = vec3(cell[i * STATE_STRIDE + S_GT], cell[i * STATE_STRIDE + S_GK], cell[i * STATE_STRIDE + S_GCP]);
  vec3 body = vec3(cell[i * STATE_STRIDE + S_ST], cell[i * STATE_STRIDE + S_SK], cell[i * STATE_STRIDE + S_SCP]);
  int m = int(material[i] + 0.5);
  vec4 ambient = vec4(0.0, domain.air.z, 0.0, 0.0);
  float diff = domain.timing.y / (domain.timing.x * domain.timing.x);
  float gas_heat = 0.0;
  float solid_heat = cell[i * STATE_STRIDE + S_RADIATION] * domain.timing.y;
  vec4 incoming = vec4(0.0);
  float inflow = 0.0;
  vec3 self_v = vel3(i);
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
        float face = -domain.moment.x * dot(vec3(axis), self_v + vel3(j));
        float coeff = overlap / p * (max(face, 0.0) + domain.air.w * diff);
        incoming += coeff * gas4(j);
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
  updated[i * GAS_STRIDE] = g.x;
  updated[i * GAS_STRIDE + 1] = g.y;
  updated[i * GAS_STRIDE + 2] = g.z;
  updated[i * GAS_STRIDE + 3] = g.w;
}
""", ("porosity", "material", "wall", "jet", "velocity", "gas", "updated", "cell"))
        self.radiate = Program("""
void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  float p = porosity[i];
  if (p == 1.0) return;
  ivec3 x = cell_of(i);
  int m = int(material[i] + 0.5);
  float e = domain.surface[m].x;
  if (e == 0.0) return;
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
        eff = (1.0 - max(p, porosity[j])) / (1.0 / e + 1.0 / other - 1.0);
        remote = fourth(cell[j * STATE_STRIDE + S_ST]);
      }
      flux += eff * (remote - local);
    }
  }
  cell[i * STATE_STRIDE + S_RADIATION] = domain.moment.w * flux / domain.timing.x;
}
""", ("porosity", "material", "cell"))
        self.temperatures = Program("""
vec3 properties(int m, float enthalpy) {
  float x = enthalpy / domain.surface[m].w;
  int k = clamp(int(x), 0, int(domain.transfer.w));
  float blend = x - float(k);
  int base = (m * int(domain.transfer.z) + k) * 3;
  return mix(vec3(curves[base], curves[base + 1], curves[base + 2]),
             vec3(curves[base + 3], curves[base + 4], curves[base + 5]), blend);
}

void main() {
  uint gid = gl_GlobalInvocationID.x;
  if (!live(gid)) return;
  int i = int(gid);
  vec3 gas_row = properties(0, gas[i * GAS_STRIDE]);
  vec3 solid_row = properties(int(material[i] + 0.5), cell[i * STATE_STRIDE + S_SOLID]);
  cell[i * STATE_STRIDE + S_GT] = gas_row.x;
  cell[i * STATE_STRIDE + S_GK] = gas_row.y;
  cell[i * STATE_STRIDE + S_GCP] = gas_row.z;
  cell[i * STATE_STRIDE + S_ST] = solid_row.x;
  cell[i * STATE_STRIDE + S_SK] = solid_row.y;
  cell[i * STATE_STRIDE + S_SCP] = solid_row.z;
}
""", ("material", "gas", "cell", "curves"))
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
        for index, material in enumerate(self.tables.rows):
            inverse = 1. / (material.hot_c - material.ignition_c) if material.rate else 0.
            surface[index] = (material.emissivity, material.particle_mm * MM,
                              material.soot_yield, float(self.tables.step[index]))
            chemistry[index] = (material.ignition_c + K0, inverse, material.rate, material.volatile_share)
        for row in surface:
            vec(row)
        for row in chemistry:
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

    def bindings(self) -> dict[str, FieldBuffer]:
        return {"porosity": self.porosity, "material": self.material, "wall": self.wall, "jet": self.jet,
                "velocity": self.velocity, "prior": self.prior, "gas": self.gas, "updated": self.updated,
                "cell": self.cell, "population": self.population, "streamed": self.streamed,
                "curves": self.curves, "freed": self.freed, "proof": self.proof}

    def set_wind(self, wind: np.ndarray, launch: float | None = None):
        self.domain_values[WIND_OFFSET:WIND_OFFSET + 3] = np.array(wind, np.float32)
        self.domain_values[WIND_OFFSET + 3] = float(self.grid.count if launch is None else launch)
        self.uniform.host[:] = self.domain_values
        self.uniform.upload()

    def carry_fields(self, shift: tuple[int, int, int]):
        if shift == (0, 0, 0):
            return
        grid = self.grid
        self.velocity.upload(shift_lattice(self.velocity.download(), grid, shift, VEL_STRIDE))
        self.prior.upload(shift_lattice(self.prior.download(), grid, shift, VEL_STRIDE))
        self.gas.upload(shift_lattice(self.gas.download(), grid, shift, GAS_STRIDE))
        self.population.upload(shift_lattice(self.population.download(), grid, shift, Q, population=True))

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
        geo = self.geo
        old_cells, old_p, old_poses, old_owner = geo.cells, geo.p, geo.poses, geo.owner
        geo.update(poses, 1. / self.config.fps)
        poses = geo.poses
        self.carry_fields(geo.carry)
        self.upload_geom()
        freed = np.flatnonzero((old_p == 0) & (geo.p > 0))
        if freed.size:
            self.expose(freed)
        energy, fuel = self.solid.copy(), self.fuel.copy()
        previous = np.column_stack((energy, fuel))
        covered = (old_owner < 0) & (geo.owner >= 0)
        self.buried[covered] = previous[covered]
        uncovered = (old_owner >= 0) & (geo.owner < 0)
        energy[uncovered], fuel[uncovered] = self.buried[uncovered].T
        for old, new, before, now in zip(old_cells, geo.cells, old_poses, poses):
            if not len(new):
                continue
            if not len(old):
                energy[new] = 0.
                fuel[new] = self.tables.capacity[geo.mid[new]]
                continue
            points = (self.grid.centres(new) - now[:3]) @ basis(now) @ basis(before).T + before[:3]
            sample = nearest_occupied(self.grid, old, points)
            values = previous[sample]
            total = (1. - old_p[old]).astype(float) @ previous[old]
            weight = 1. - geo.p[new]
            for k in range(2):
                integral = weight.astype(float) @ values[:, k]
                if integral > 0.:
                    values[:, k] *= total[k] / integral
                else:
                    values[:, k] = total[k] / weight.sum()
            energy[new], fuel[new] = values.T
        self.solid, self.fuel = energy, fuel
        self.host_cell[:, S_SOLID] = energy
        self.host_cell[:, S_FUEL] = fuel
        self.cell.upload(self.host_cell)

    def advance(self, poses: np.ndarray, frame: int):
        self.move(poses)
        self.shaders.temperatures.dispatch(self.grid.count, self.uniform, self.bindings())
        self.substep = 0
        self.batch(frame)

    def batch(self, frame: int):
        if self.wall_end is None:
            raise RuntimeError("Simulation clock is unset")
        end = min(self.steps, self.substep + SUBSTEPS_PER_BATCH)
        if time.perf_counter() >= self.wall_end:
            return
        count = self.grid.count
        self.shaders.radiate.dispatch(count, self.uniform, self.bindings())
        for step in range(self.substep, end):
            if time.perf_counter() >= self.wall_end:
                break
            seconds = (frame - 2 + (step + .5) / self.steps) / self.config.fps
            self.set_wind(wind_at(self.wind, seconds) / self.scale)
            self.velocity, self.prior = self.prior, self.velocity
            self.shaders.flow.dispatch(count, self.uniform, self.bindings())
            self.population, self.streamed = self.streamed, self.population
            self.shaders.vapor.dispatch(count, self.uniform, self.bindings())
            self.shaders.fuel.dispatch(count, self.uniform, self.bindings())
            self.shaders.exchange.dispatch(count, self.uniform, self.bindings())
            self.gas, self.updated = self.updated, self.gas
            self.shaders.temperatures.dispatch(count, self.uniform, self.bindings())
            self.substep = step + 1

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
        if not all(np.isfinite(v).all() for v in data.values()):
            raise FloatingPointError(f"Nonfinite physical state at frame {frame}")
        if min(data["temperature"].min(), data["surface"].min()) <= 0.:
            raise FloatingPointError(f"Invalid absolute temperature at frame {frame}")
        if data["rho"].min() <= 0. or data["gas"][:, 1:].min() < -1.e-6:
            raise FloatingPointError(f"Invalid density or concentration at frame {frame}")
        return data
