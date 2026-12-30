const guide = document.getElementById("recipe");
const source = document.getElementById("snippet");
const language = document.getElementById("language");
const feedback = document.getElementById("copy-result");
const copy = document.getElementById("copy");
const base = "https://github.com/AndrewChan2022/Athena/blob/main/";
const editor = document.getElementById("borrow");
let scene;
let starter;

function pythonExample(id) {
    return `from prism import Renderer

renderer = Renderer("${id}")
rgba = renderer.render((960, 600))
print(renderer.adapter, rgba.shape)
`;
}

function showRecipe() {
    feedback.textContent = "";
    const kind = language.value;
    document.getElementById("download").hidden = kind !== "browser";
    const hint = document.getElementById("instructions");
    const guideLink = document.getElementById("setup");
    if (kind === "browser") {
        hint.textContent = "Unzip the starter. Replace starter.html with this code and serve the folder over localhost or HTTPS.";
        source.value = starter.replace('player.load("coupling")', `player.load("${scene}")`);
        guideLink.href = base + "docs/Bindings.md#webgpu";
    } else if (kind === "python") {
        hint.textContent = "Run in a Python environment with the native Prism binding installed.";
        source.value = pythonExample(scene);
        guideLink.href = base + "docs/Bindings.md#python";
    } else {
        hint.textContent = "Run from the Athena workspace root with stable Rust and a native graphics adapter.";
        source.value = `cargo run --locked --release -p athena-prism --bin prism -- --scene ${scene} --capture target/${scene}.png`;
        guideLink.href = base + "docs/Getting-Started.md";
    }
    source.scrollTop = 0;
}

export function selectRecipe(id, title) {
    scene = id;
    document.getElementById("recipe-title").textContent = title;
    const moduleName = ["grid", "beam", "bands", "annulus", "sequence", "vortex"].includes(id) ? "cae" : "cad";
    document.getElementById("rust").href = base + "engines/prism/src/samples/" + moduleName + ".rs";
    if (guide.open) {
        showRecipe();
    }
}

editor.addEventListener("click", async () => {
    if (!starter) {
        try {
            const response = await fetch("./starter.html");
            if (!response.ok) {
                throw new Error("Missing starter");
            }
            starter = await response.text();
            language.querySelector('[value="browser"]').disabled = false;
            document.getElementById("starter-error").hidden = true;
        } catch {
            language.querySelector('[value="browser"]').disabled = true;
            language.value = "native";
            document.getElementById("starter-error").hidden = false;
        }
    }
    showRecipe();
    guide.showModal();
});

language.addEventListener("change", showRecipe);
copy.addEventListener("click", async () => {
    try {
        await navigator.clipboard.writeText(source.value);
        feedback.textContent = "Copied";
    } catch {
        source.focus();
        source.select();
        feedback.textContent = "Selected · press Ctrl+C or ⌘C";
    }
});
