import { WebPCodec } from '../utils/webp-codec';

// Floats per packed row: 14 base columns + 45 SH rest coefficients.
const ROW_STRIDE = 59;

type EncodedUnit = {
    mins: [number, number, number];
    maxs: [number, number, number];
    /** 7 contiguous components in `CHUNK_STORE_COMPONENTS` order (6 WebPs, then deflated identity). */
    pieces: Uint8Array[];
};

// Exact E1 opacity byte rule (`write-sog.ts` / `h-decisive/gen/drop0.mjs`).
const opacityByte = (opacityLogit: number): number => {
    return Math.max(0, Math.min(255, Math.trunc(255 / (1 + Math.exp(-opacityLogit)))));
};

const logTransform = (v: number): number => {
    return Math.sign(v) * Math.log(Math.abs(v) + 1);
};

const nearest1d = (cb: Float32Array, v: number): number => {
    let lo = 0;
    let hi = cb.length - 1;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (v < (cb[mid] + cb[mid + 1]) * 0.5) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
};

const textureDims = (n: number): [number, number] => {
    const w = Math.max(4, Math.ceil(Math.sqrt(n) / 4) * 4);
    const h = Math.max(4, Math.ceil(n / w / 4) * 4);
    return [w, h];
};

const deflateRaw = async (bytes: Uint8Array): Promise<Uint8Array> => {
    const cs = new CompressionStream('deflate-raw');
    const writer = cs.writable.getWriter();
    const payload = new Uint8Array(bytes.byteLength);
    payload.set(bytes);
    const writePromise = writer.write(payload).then(() => writer.close());
    const reader = cs.readable.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
        total += value.byteLength;
    }
    await writePromise;
    const out = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.byteLength;
    }
    return out;
};

const QUAT_DROP_IDX = [
    [1, 2, 3],
    [0, 2, 3],
    [0, 1, 3],
    [0, 1, 2]
];

const encodeUnitWebps = (
    codec: WebPCodec,
    rows: Float32Array,
    n: number,
    labels: Uint32Array,
    scalesCb: Float32Array,
    sh0Cb: Float32Array
): { mins: [number, number, number]; maxs: [number, number, number]; webp: Uint8Array[] } => {
    const [w, h] = textureDims(n);
    const px = () => new Uint8Array(w * h * 4);
    const mL = px();
    const mU = px();
    const sh0 = px();
    const qt = px();
    const sc = px();
    const lb = px();

    const mins: [number, number, number] = [Infinity, Infinity, Infinity];
    const maxs: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < n; ++i) {
        const base = i * ROW_STRIDE;
        for (let k = 0; k < 3; ++k) {
            const v = rows[base + k];
            if (v < mins[k]) mins[k] = v;
            if (v > maxs[k]) maxs[k] = v;
        }
    }

    const lmin: [number, number, number] = [logTransform(mins[0]), logTransform(mins[1]), logTransform(mins[2])];
    const lmax: [number, number, number] = [logTransform(maxs[0]), logTransform(maxs[1]), logTransform(maxs[2])];
    const d0 = lmax[0] - lmin[0];
    const d1 = lmax[1] - lmin[1];
    const d2 = lmax[2] - lmin[2];

    const q = [0, 0, 0, 0];
    const sqrt2 = Math.SQRT2;

    for (let i = 0; i < n; ++i) {
        const r = i * ROW_STRIDE;
        const t = i * 4;

        const x = d0 > 0 ? Math.max(0, Math.min(65535, Math.trunc(65535 * (logTransform(rows[r + 0]) - lmin[0]) / d0))) : 0;
        const y = d1 > 0 ? Math.max(0, Math.min(65535, Math.trunc(65535 * (logTransform(rows[r + 1]) - lmin[1]) / d1))) : 0;
        const z = d2 > 0 ? Math.max(0, Math.min(65535, Math.trunc(65535 * (logTransform(rows[r + 2]) - lmin[2]) / d2))) : 0;

        mL[t + 0] = x & 0xff;
        mL[t + 1] = y & 0xff;
        mL[t + 2] = z & 0xff;
        mL[t + 3] = 0xff;

        mU[t + 0] = (x >> 8) & 0xff;
        mU[t + 1] = (y >> 8) & 0xff;
        mU[t + 2] = (z >> 8) & 0xff;
        mU[t + 3] = 0xff;

        q[0] = rows[r + 6];
        q[1] = rows[r + 7];
        q[2] = rows[r + 8];
        q[3] = rows[r + 9];
        const len = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        if (len > 0) {
            q[0] /= len; q[1] /= len; q[2] /= len; q[3] /= len;
        } else {
            q[0] = 1; q[1] = 0; q[2] = 0; q[3] = 0;
        }
        let maxComp = 0;
        for (let j = 1; j < 4; ++j) {
            if (Math.abs(q[j]) > Math.abs(q[maxComp])) maxComp = j;
        }
        if (q[maxComp] < 0) {
            q[0] = -q[0]; q[1] = -q[1]; q[2] = -q[2]; q[3] = -q[3];
        }
        q[0] *= sqrt2; q[1] *= sqrt2; q[2] *= sqrt2; q[3] *= sqrt2;
        const ix = QUAT_DROP_IDX[maxComp];
        qt[t + 0] = Math.max(0, Math.min(255, Math.trunc(255 * (q[ix[0]] * 0.5 + 0.5))));
        qt[t + 1] = Math.max(0, Math.min(255, Math.trunc(255 * (q[ix[1]] * 0.5 + 0.5))));
        qt[t + 2] = Math.max(0, Math.min(255, Math.trunc(255 * (q[ix[2]] * 0.5 + 0.5))));
        qt[t + 3] = 252 + maxComp;

        sc[t + 0] = nearest1d(scalesCb, rows[r + 3]);
        sc[t + 1] = nearest1d(scalesCb, rows[r + 4]);
        sc[t + 2] = nearest1d(scalesCb, rows[r + 5]);
        sc[t + 3] = 0xff;

        sh0[t + 0] = nearest1d(sh0Cb, rows[r + 11]);
        sh0[t + 1] = nearest1d(sh0Cb, rows[r + 12]);
        sh0[t + 2] = nearest1d(sh0Cb, rows[r + 13]);
        sh0[t + 3] = opacityByte(rows[r + 10]);

        const label = labels[i];
        lb[t + 0] = 0xff & label;
        lb[t + 1] = 0xff & (label >> 8);
        lb[t + 2] = 0;
        lb[t + 3] = 0xff;
    }

    return {
        mins: lmin,
        maxs: lmax,
        webp: [
            codec.encodeLosslessRGBA(mL, w, h),
            codec.encodeLosslessRGBA(mU, w, h),
            codec.encodeLosslessRGBA(sh0, w, h),
            codec.encodeLosslessRGBA(qt, w, h),
            codec.encodeLosslessRGBA(sc, w, h),
            codec.encodeLosslessRGBA(lb, w, h)
        ]
    };
};

// One unit's 6 lossless WebP components plus its deflate-raw FORMAT §10 identity. The inline writer and
// `chunk-store-unit-worker.ts` both run exactly this, so worker count never changes a byte of output.
const encodeUnit = async (
    codec: WebPCodec,
    rows: Float32Array,
    labels: Uint32Array,
    identity: Uint8Array,
    scalesCb: Float32Array,
    sh0Cb: Float32Array
): Promise<EncodedUnit> => {
    const { mins, maxs, webp } = encodeUnitWebps(codec, rows, labels.length, labels, scalesCb, sh0Cb);
    return { mins, maxs, pieces: [...webp, await deflateRaw(identity)] };
};

export { ROW_STRIDE, encodeUnit, opacityByte };
export type { EncodedUnit };
