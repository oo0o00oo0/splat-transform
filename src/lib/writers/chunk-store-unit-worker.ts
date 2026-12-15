import { parentPort, workerData } from 'node:worker_threads';

import { encodeUnit } from './chunk-store-unit';
import { WebPCodec } from '../utils/webp-codec';

type UnitJob = {
    u: number;
    rows: Float32Array;
    labels: Uint32Array;
    identity: Uint8Array;
};

const { scalesCb, sh0Cb, webpWasmUrl } = workerData as {
    scalesCb: Float32Array;
    sh0Cb: Float32Array;
    webpWasmUrl: string | null;
};
WebPCodec.wasmUrl = webpWasmUrl;
const codecPromise = WebPCodec.create();

parentPort!.on('message', async ({ u, rows, labels, identity }: UnitJob) => {
    const unit = await encodeUnit(await codecPromise, rows, labels, identity, scalesCb, sh0Cb);
    parentPort!.postMessage({ u, ...unit }, unit.pieces.map(p => p.buffer as ArrayBuffer));
});
