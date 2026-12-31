// Compose the README contact print from the two native, full-resolution Prism RT stills.
import { readFileSync, writeFileSync } from "node:fs";

function asset(name) {
    return new URL(name, import.meta.url);
}

function negative(name, x, y) {
    const png = readFileSync(asset(name)).toString("base64");
    return `<svg width="920" height="600" viewBox="${x} ${y} 920 600" overflow="hidden">
            <image width="1280" height="720" xlink:href="data:image/png;base64,${png}"/>
        </svg>`;
}

function perforations() {
    const holes = [];
    for (let i = 0; i < 12; i++) {
        holes.push(`<rect y="${30 + i * 104}" width="34" height="44" rx="6"/>`);
    }
    return holes.join("\n            ");
}

function edgeCode() {
    const bars = [];
    let x = 0;
    for (const width of "211413111312113124211112121321") {
        bars.push(`<rect x="${x}" width="${width}" height="14"/>`);
        x += Number(width) + 3;
    }
    return bars.join("\n            ");
}

function frame(offset, still, x, y, number, time) {
    return `<g transform="translate(0 ${offset})">
        <g transform="translate(80 12)" clip-path="url(#gate)">
            ${negative(still, x, y)}
        </g>
        <g transform="translate(1080 24) rotate(90)">
            <path d="M0 52h16L8 65Z"/>
            <text x="28" y="67">${number}</text>
            <text x="288" y="67" text-anchor="middle" letter-spacing="3">ATHENA  •  PRISM RT</text>
            <use xlink:href="#code" x="433" y="52"/>
            <text y="1029" letter-spacing="4">AFTER THE FLAME</text>
            <path d="M271 1018h19v-5l16 9-16 9v-5h-19Z"/>
            <text x="576" y="1029" text-anchor="end">${time}</text>
        </g>
    </g>`;
}

const print = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1080" height="1248" viewBox="0 0 1080 1248" role="img" aria-labelledby="title desc">
    <title id="title">After the flame · Athena</title>
    <desc id="desc">A tea light burns on a mirror. Four seconds later the wick glows and smoke curls to the left. Both frames were rendered with Prism RT.</desc>
    <defs>
        <linearGradient id="stock" x1="0" y1="0" x2="1" y2="0">
            <stop stop-color="#29221f"/>
            <stop offset=".12" stop-color="#100f0f"/>
            <stop offset=".82" stop-color="#131111"/>
            <stop offset="1" stop-color="#2a221e"/>
        </linearGradient>
        <clipPath id="gate"><rect width="920" height="600" rx="10"/></clipPath>
        <g id="holes" fill="#f8f5ec">
            ${perforations()}
        </g>
        <g id="code">
            ${edgeCode()}
        </g>
    </defs>
    <rect width="1080" height="1248" fill="url(#stock)"/>
    <use xlink:href="#holes" x="10"/>
    <use xlink:href="#holes" x="1036"/>
    <g font-family="Consolas, monospace" font-weight="bold" font-size="20" letter-spacing="2" fill="#f0ae5a">
        ${frame(0, "lit.png", 175, 91, "000", "00:00:00:00")}
        ${frame(624, "after.png", 91, 109, "096", "00:00:04:00")}
    </g>
</svg>
`;

writeFileSync(asset("filmstrip.svg"), print);
