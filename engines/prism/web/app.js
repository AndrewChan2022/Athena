import { selectRecipe } from "./recipes.js";

const get = (id) => {
    return document.getElementById(id);
};
const canvas = document.querySelector("canvas");
const controls = document.querySelector("fieldset");
const exercises = {
    contours: "Orbit the boss. Switch Features to Mesh, then enable hidden lines. Look for the far rims through the flange.",
    grid: "Switch from Mesh to Legacy at the same width. Watch the tight cells near the top. Try Features to isolate the perimeter.",
    coupling: "Zoom in on the gold ring. Watch Quality switch from FXAA to 4× MSAA as you stop. Raise Width to show feature outlines.",
    bearing: "Click a ball, then orbit. Watch the geometry upload counter on the next frame.",
    section: "Slide the cut across a bolt hole. The orange cap should stop at the hole.",
    ghost: "Pick through the sleeve. Find the two buffers between transparency and Composite.",
    explode: "Pause halfway. Compare geometry and instance uploads while you scrub.",
    gears: "Watch the gap between teeth. The animation uses transforms on shared geometry.",
    sequence: "Pause at 30% and switch methods. The clock stays fixed while the order changes.",
    beam: "Click near each end. Which displacement is larger? Notice that sampling is locked.",
    bands: "Pick two points in one band. Can different values have the same color?",
    vortex: "Orbit above the field, then lower the camera to see the vertical component.",
    annulus: "Click a surface cell. Read its corner quality, then switch to Normals to check the cut.",
    materials: "Follow a row of highlights. Which end looks like polished metal?",
    matcap: "Orbit the part, then change to Studio. Which highlights follow the camera?",
    normals: "Orbit the part. A fixed top face should stay blue in world space.",
    shadow: "Disable the key shadow, then AO. Which control affects the narrow gaps?"
};
let player;
let active;
let playing = false;
let settleTimer;
let interacting = false;
let idleTimer;
let frames = 0;

function recordFrame(now) {
    const fps = get("fps");
    frames += 1;
    fps.hidden = false;
    fps.dataset.frames = String(frames);
    fps.dataset.idle = "false";
    fps.textContent = player.record_frame(now);
    clearTimeout(idleTimer);
    // Only update the label. A statistics timer must never request a scene frame.
    idleTimer = setTimeout(() => {
        fps.dataset.idle = "true";
        fps.textContent = "Idle · 0 FPS";
    }, player.idle_ms());
}

function motion() {
    interacting = true;
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => {
        interacting = false;
        schedule();
    }, player.settle_ms());
    schedule();
}
let scheduled = false;
let previous = 0;
let time = 0;
let pointer;
let group;
for (const [id, category, title] of catalog) {
    if (group !== category) {
        const heading = document.createElement("h2");
        heading.textContent = category;
        get("catalog").append(heading);
        group = category;
    }
    const link = document.createElement("a");
    link.href = "#" + id;
    link.textContent = title;
    get("catalog").append(link);
}

function setPlaying(value) {
    playing = value;
    previous = 0;
    get("play").textContent = value ? "Pause" : "Play";
    schedule();
}

function selectScene() {
    const item = catalog.find(([id]) => {
        return "#" + id === location.hash;
    }) ?? catalog[0];
    const [id, category, title, note] = item;
    active = id;
    selectRecipe(id, title);
    document.title = title + " · Prism";
    get("category").textContent = category;
    get("title").textContent = title;
    get("note").textContent = note;
    get("exercise").textContent = exercises[id];
    get("poster").src = "posters/" + id + ".png";
    get("poster").alt = title;
    for (const link of document.querySelectorAll("nav a")) {
        if (link.hash === "#" + id) {
            link.setAttribute("aria-current", "page");
        } else {
            link.removeAttribute("aria-current");
        }
    }
    if (!player) {
        return;
    }
    clearTimeout(settleTimer);
    interacting = false;
    player.load(id);
    get("hit").hidden = true;
    get("mode").value = player.mode();
    get("mode").querySelector("option:last-child").disabled = player.mode() !== "Scalar";
    get("aa").value = player.sampling();
    get("edges").value = 2 * player.edges();
    get("line-mode").value = player.line_mode();
    get("hidden-lines").checked = false;
    get("crease").value = 32;
    get("bias").value = 3;
    get("opacity").value = 0.84;
    get("ao").checked = true;
    get("shadows").checked = player.shadows();
    get("motion").hidden = !player.animated();
    get("lane").hidden = id !== "sequence";
    get("lane").selectedIndex = 0;
    get("cut").hidden = id !== "section";
    get("offset").value = 0.082;
    time = player.time();
    get("time").value = time;
    setPlaying(false);
    configure();
}

function configure() {
    const mode = get("mode").value;
    const scalar = mode === "Scalar";
    get("aa").disabled = scalar;
    get("ao").disabled = mode !== "Studio";
    get("shadows").disabled = mode !== "Studio";
    get("guide").textContent = scalar
        ? "Scalar mode skips surface AA. Line smoothing is independent. Click away from grid lines to probe the underlying field."
        : "Drag to orbit · Shift-drag to pan · Wheel to zoom · Click to probe";
    const style = get("line-mode").value;
    const width = Number(get("edges").value);
    get("width").textContent = width.toFixed(2) + " px";
    get("degrees").textContent = get("crease").value + "°";
    get("line-options").hidden = style === "legacy" || width === 0;
    get("crease-label").hidden = style !== "features";
    player.set_lines(style, get("hidden-lines").checked, Number(get("crease").value),
        Number(get("bias").value) * 1e-6, Number(get("opacity").value));
    player.configure(mode, get("aa").value, width / 2,
        get("ao").checked, get("shadows").checked);
    get("legend").hidden = !scalar;
    if (scalar) {
        get("bounds").textContent = player.legend();
        const ramp = player.ramp();
        get("ramp").replaceChildren();
        for (let i = 0; i < ramp.length; i += 3) {
            const part = document.createElement("span");
            part.style.backgroundColor = "rgb(" + ramp.slice(i, i + 3).join(",") + ")";
            get("ramp").append(part);
        }
    }
    schedule();
}

function schedule() {
    if (!scheduled && player) {
        scheduled = true;
        requestAnimationFrame(draw);
    }
}

function draw(now) {
    scheduled = false;
    if (!player) {
        return;
    }
    if (playing) {
        time = (time + (previous ? Math.min(100, now - previous) / 6500 : 0)) % 1;
        previous = now;
        get("time").value = time;
    }
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const scale = Math.min(devicePixelRatio, 1800 / Math.max(w, h), Math.sqrt(1500000 / (w * h)));
    const width = Math.max(1, Math.round(w * scale));
    const height = Math.max(1, Math.round(h * scale));
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
    try {
        const start = performance.now();
        const transfer = player.render(width, height, time, get("lane").selectedIndex, playing || interacting);
        const ms = (performance.now() - start).toFixed(2);
        recordFrame(now);
        get("transfer").textContent = transfer;
        const graph = player.graph();
        let sampling = "AA off";
        if (graph.includes("Forward resolve")) {
            sampling = "Forward 4× MSAA";
        } else if (graph.includes("Selective lighting")) {
            sampling = "Selective 4× MSAA";
        } else if (graph.includes("MSAA G-buffer")) {
            sampling = "Deferred 4× MSAA";
        } else if (graph.includes("4x SSAA resolve")) {
            sampling = "4× SSAA";
        } else if (graph.includes("FXAA")) {
            sampling = "FXAA";
        }
        get("caption").textContent = width + " × " + height + "   ·   " + ms + " ms CPU submit (last)   ·   " + sampling + "   ·   " + active;
        get("graph").textContent = graph;
        if (get("slots").open) {
            get("resources").textContent = player.resources();
        }
        if (playing) {
            schedule();
        }
    } catch (error) {
        fallback(error);
    }
}

function fallback(error) {
    clearTimeout(idleTimer);
    get("fps").hidden = true;
    player = undefined;
    playing = false;
    canvas.hidden = true;
    controls.disabled = true;
    get("reset").disabled = true;
    for (const id of ["hit", "cut", "motion", "guide", "graph", "transfer", "legend", "slots"]) {
        get(id).hidden = true;
    }
    get("poster").hidden = false;
    get("status").textContent = "Static preview";
    get("caption").textContent = "Live rendering unavailable. Use a WebGPU browser on localhost or HTTPS. " + error;
}

get("slots").ontoggle = () => {
    if (player && get("slots").open) {
        get("resources").textContent = player.resources();
    }
};
controls.oninput = (event) => {
    if (event.target.id === "line-mode" && Number(get("edges").value) === 0) {
        get("edges").value = 1;
    }
    configure();
};
get("reset").onclick = selectScene;
get("play").onclick = () => {
    setPlaying(!playing);
};
get("time").oninput = (event) => {
    time = Number(event.target.value);
    motion();
    setPlaying(false);
};
get("lane").onchange = () => {
    get("hit").hidden = true;
    schedule();
};
get("offset").oninput = (event) => {
    try {
        player.section(Number(event.target.value));
        motion();
        get("hit").hidden = true;
        schedule();
    } catch (error) {
        get("guide").textContent = String(error);
    }
};
canvas.onpointerdown = (event) => {
    canvas.setPointerCapture(event.pointerId);
    pointer = { x: event.clientX, y: event.clientY, distance: 0 };
};
canvas.onpointermove = (event) => {
    if (!pointer || !player) {
        return;
    }
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    pointer.distance += Math.hypot(dx, dy);
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    if (event.shiftKey) {
        player.pan(dx, dy, canvas.clientWidth, canvas.clientHeight);
    } else {
        player.orbit(dx, dy);
    }
    motion();
};
canvas.onpointerup = (event) => {
    if (pointer && pointer.distance < 4 && player) {
        const hit = player.pick(event.offsetX, event.offsetY, canvas.clientWidth, canvas.clientHeight);
        get("hit").textContent = hit;
        get("hit").hidden = !hit;
        schedule();
    }
    pointer = undefined;
};
canvas.onpointercancel = () => {
    pointer = undefined;
};
canvas.onwheel = (event) => {
    event.preventDefault();
    player.zoom(event.deltaY);
    motion();
};
new ResizeObserver(schedule).observe(get("stage"));
window.addEventListener("hashchange", selectScene);
selectScene();
try {
    if (!navigator.gpu) {
        throw new Error("WebGPU is disabled.");
    }
    const wasm = await import("./pkg/prism.js");
    await wasm.default();
    player = await wasm.start(canvas);
    canvas.hidden = false;
    get("poster").hidden = true;
    controls.disabled = false;
    get("reset").disabled = false;
    get("status").textContent = "Live · WebGPU";
    selectScene();
} catch (error) {
    fallback(error);
}
