const search = document.getElementById("search");
const filters = document.getElementById("filters");
const grid = document.getElementById("grid");
const count = document.getElementById("count");
const empty = document.getElementById("empty");
const scenes = [
    ["flame", "Light", "Tea light", "Flame, brushed aluminum and lens bokeh."],
    ["smoke", "Light", "After the flame", "Smoke, turbulent wisps and a cooling wick."],
    ...catalog,
];
const categories = ["All", ...new Set(scenes.map((item) => {
    return item[1];
}))];
const params = new URLSearchParams(location.search);
let active = categories.includes(params.get("group")) ? params.get("group") : "All";
search.value = params.get("q") || "";

function sceneUrl(id, group) {
    if (group === "Light") {
        return "./tealight/index.html#" + id;
    }
    return "./viewer.html#" + id;
}

// Preserve links to the original single-page viewer.
for (const [id, group] of scenes) {
    if (location.hash === "#" + id) {
        location.replace(sceneUrl(id, group));
    }
}

function makeCard([id, group, title]) {
    const card = document.createElement("a");
    card.href = sceneUrl(id, group);
    const poster = document.createElement("img");
    poster.src = (group === "Light" ? "./tealight/" : "./posters/") + id + ".png";
    poster.alt = "";
    poster.loading = "lazy";
    const caption = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = title;
    const label = document.createElement("small");
    label.textContent = group;
    caption.append(name, label);
    card.append(poster, caption);
    grid.append(card);
    return card;
}

const cards = scenes.map(makeCard);

function update() {
    const words = search.value.toLowerCase().trim().split(/\s+/);
    let visible = 0;
    for (const [index, item] of scenes.entries()) {
        const terms = item.slice(0, 4).join(" ").toLowerCase();
        const match = words.every((word) => {
            return terms.includes(word);
        });
        cards[index].hidden = !match || (active !== "All" && active !== item[1]);
        if (!cards[index].hidden) {
            visible += 1;
        }
    }
    for (const button of filters.children) {
        button.setAttribute("aria-pressed", String(button.textContent === active));
    }
    count.textContent = visible + (visible === 1 ? " example" : " examples");
    empty.hidden = visible !== 0;
    const url = new URL(location.href);
    url.search = "";
    if (active !== "All") {
        url.searchParams.set("group", active);
    }
    if (search.value.trim()) {
        url.searchParams.set("q", search.value.trim());
    }
    history.replaceState(null, "", url);
}

for (const group of categories) {
    const button = document.createElement("button");
    button.textContent = group;
    button.addEventListener("click", () => {
        active = group;
        update();
    });
    filters.append(button);
}
document.getElementById("reset").addEventListener("click", () => {
    active = "All";
    search.value = "";
    update();
    search.focus();
});
search.addEventListener("input", update);
update();
