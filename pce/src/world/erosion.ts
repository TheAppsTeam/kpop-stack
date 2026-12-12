// Hydraulic erosion by simulated rain droplets (after H. T. Beyer, 2015). Each droplet runs
// downhill with inertia, picks up sediment where it speeds up and drops it where it slows
// down or its load exceeds what it can carry. Thousands of droplets carve gullies, sharpen
// ridges and fill valley floors with sediment: the look of real mountains, from rules.
//
// Heights are normalised to [0, 1] and positions are in grid cells (Beyer's units).
// Only + - * / sqrt and floor are used: the result is the same on every JS engine.

export interface ErosionOptions {
  droplets: number;
  rng: () => number;
  inertia?: number;     // 0: water follows the slope exactly, 1: never turns
  capacity?: number;    // sediment a droplet can carry per unit of slope, speed and water
  deposit?: number;     // share of surplus sediment dropped per step
  erode?: number;       // share of free capacity taken from the ground per step
  evaporate?: number;   // water lost per step
  gravity?: number;
  steps?: number;       // lifetime of a droplet
  radius?: number;      // brush radius in cells: erosion is spread to avoid pits
}

export function erode(h: Float64Array, n: number, o: ErosionOptions): void {
  const inertia = o.inertia ?? 0.05, capF = o.capacity ?? 4, depS = o.deposit ?? 0.3, eroS = o.erode ?? 0.3;
  const evap = o.evaporate ?? 0.01, grav = o.gravity ?? 4, steps = o.steps ?? 30, R = o.radius ?? 3;
  // Brush: offsets and weights falling off linearly with distance, normalised to 1.
  const bx: number[] = [], bz: number[] = [], bw: number[] = [];
  let wsum = 0;
  for (let dz = -R; dz <= R; dz++)
    for (let dx = -R; dx <= R; dx++) {
      const w = R - Math.sqrt(dx * dx + dz * dz);
      if (w > 0) { bx.push(dx); bz.push(dz); bw.push(w); wsum += w; }
    }
  for (let i = 0; i < bw.length; i++) bw[i] /= wsum;

  // Height and gradient at a point, bilinear over the cell's four corners.
  let gx = 0, gz = 0;
  const sample = (x: number, z: number): number => {
    const ix = Math.floor(x), iz = Math.floor(z);
    const fx = x - ix, fz = z - iz;
    const k = iz * n + ix;
    const a = h[k], b = h[k + 1], c = h[k + n], d = h[k + n + 1];
    gx = (b - a) * (1 - fz) + (d - c) * fz;
    gz = (c - a) * (1 - fx) + (d - b) * fx;
    return a * (1 - fx) * (1 - fz) + b * fx * (1 - fz) + c * (1 - fx) * fz + d * fx * fz;
  };

  const max = n - 2;
  for (let drop = 0; drop < o.droplets; drop++) {
    let x = 1 + o.rng() * (n - 3), z = 1 + o.rng() * (n - 3);
    let dx = 0, dz = 0, speed = 1, water = 1, sediment = 0;
    for (let life = 0; life < steps; life++) {
      const ix = Math.floor(x), iz = Math.floor(z);
      const fx = x - ix, fz = z - iz;
      const k = iz * n + ix;
      const hOld = sample(x, z);
      dx = dx * inertia - gx * (1 - inertia);
      dz = dz * inertia - gz * (1 - inertia);
      const l = Math.sqrt(dx * dx + dz * dz);
      if (l < 1e-9) break;
      dx /= l; dz /= l;
      x += dx; z += dz;
      if (x < 1 || z < 1 || x >= max || z >= max) break;
      const dh = sample(x, z) - hOld;
      const cap = Math.max(-dh * speed * water * capF, 0.01);
      if (sediment > cap || dh > 0) {
        // Uphill: fill the pit behind; otherwise drop part of the surplus.
        const amount = dh > 0 ? Math.min(dh, sediment) : (sediment - cap) * depS;
        sediment -= amount;
        h[k] += amount * (1 - fx) * (1 - fz);
        h[k + 1] += amount * fx * (1 - fz);
        h[k + n] += amount * (1 - fx) * fz;
        h[k + n + 1] += amount * fx * fz;
      } else {
        // Never dig deeper than the step's drop, or the droplet would carve a hole.
        const amount = Math.min((cap - sediment) * eroS, -dh);
        for (let b = 0; b < bw.length; b++) {
          const cx = ix + bx[b], cz = iz + bz[b];
          if (cx < 0 || cz < 0 || cx >= n || cz >= n) continue;
          const j = cz * n + cx;
          const take = amount * bw[b];
          h[j] -= take;
          sediment += take;
        }
      }
      speed = Math.sqrt(Math.max(0, speed * speed - dh * grav));
      water *= 1 - evap;
    }
  }
}
