const canvas = document.querySelector("canvas");
const status = document.getElementById("status");
const preview = document.getElementById("preview");
const reference = document.getElementById("reference");
const compare = document.getElementById("compare");
const toggle = document.getElementById("toggle");
const pause = document.getElementById("pause");
const draft = document.getElementById("draft");
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let paused = reduced;
let smoke = location.hash === "#smoke";
let extinction = smoke ? 1 : 0;
let time = 0;
let last = 0;
let request = 0;
let render;
let state = "Starting WebGPU…";

async function createRenderer() {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) {
        throw new Error("No WebGPU adapter");
    }
    const device = await adapter.requestDevice();
    device.lost.then(fallback);
    const context = canvas.getContext("webgpu");
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format });
    const response = await fetch("./tealight.wgsl");
    if (!response.ok) {
        throw new Error("Missing shader");
    }
    const module = device.createShaderModule({ code: await response.text() });
    const pipeline = await device.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module, entryPoint: "vertex" },
        fragment: { module, entryPoint: "pixel", targets: [{ format }] },
    });
    const buffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }],
    });
    return (parameters) => {
        device.queue.writeBuffer(buffer, 0, parameters);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: context.getCurrentTexture().createView(),
                loadOp: "clear",
                storeOp: "store",
                clearValue: [0, 0, 0, 1],
            }],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.draw(3);
        pass.end();
        device.queue.submit([encoder.finish()]);
    };
}

function frame(now) {
    request = 0;
    if (!render || compare.checked || document.hidden) {
        return;
    }
    const dt = last ? Math.min(0.08, (now - last) / 1000) : 0;
    last = now;
    if (!paused) {
        time += dt;
    }
    const target = smoke ? 1 : 0;
    if (reduced || paused) {
        extinction = target;
    } else {
        extinction += Math.sign(target - extinction) * Math.min(Math.abs(target - extinction), dt * 1.35);
    }
    render(new Float32Array([time, extinction, draft.valueAsNumber, canvas.width]));
    if (!paused || extinction !== target) {
        schedule();
    }
}

function schedule() {
    if (!request && render && !compare.checked && !document.hidden) {
        request = requestAnimationFrame(frame);
    }
}

function update() {
    smoke = location.hash === "#smoke";
    const name = smoke ? "smoke" : "flame";
    preview.src = "./" + name + ".png";
    reference.src = "./reference/" + name + ".png";
    reference.hidden = !compare.checked;
    canvas.hidden = compare.checked || !render;
    preview.hidden = compare.checked || Boolean(render);
    toggle.textContent = smoke ? "Relight" : "Blow out";
    pause.textContent = paused ? "Play" : "Pause";
    pause.disabled = draft.disabled = !render || compare.checked;
    status.textContent = compare.checked ? "Filmed reference · Giles Laurent" : state;
    last = 0;
    schedule();
}

function fallback(error) {
    console.warn("WebGPU preview unavailable", error);
    render = undefined;
    state = "Rendered still · WebGPU unavailable";
    update();
}

toggle.onclick = () => {
    location.hash = smoke ? "flame" : "smoke";
};
pause.onclick = () => {
    paused = !paused;
    update();
};
compare.onchange = update;
draft.oninput = schedule;
window.addEventListener("hashchange", update);
document.addEventListener("visibilitychange", update);
for (const button of document.querySelectorAll("[data-state]")) {
    button.onclick = () => {
        compare.checked = true;
        location.hash = button.dataset.state;
        update();
        document.getElementById("stage").scrollIntoView({ block: "nearest" });
    };
}
if (!location.pathname.includes("/tealight/")) {
    document.getElementById("download").hidden = true;
    document.getElementById("gallery").href = "https://andrewchan2022.github.io/Athena/";
}
update();
try {
    render = await createRenderer();
    state = "Live · WebGPU";
    update();
} catch (error) {
    fallback(error);
}
