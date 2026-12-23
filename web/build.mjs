// One self-contained page: physics engine, networks, robot and results in a single file.
import { build } from "esbuild"; import { readFileSync as rd, writeFileSync } from "node:fs";
const [data = "bundle.json", out = "../docs/index.html", repo = "https://github.com/Abderrahmane-BOULAMI/unknown-passenger"] = process.argv.slice(2);
const js = (await build({ entryPoints: ["main.js"], bundle: true, minify: true, format: "esm", target: "es2022", write: false, external: ["module", "fs", "path", "url", "node:*"], logLevel: "error" })).outputFiles[0].text.replaceAll("</script", "<\\/script");
const face = (fam, dir, w) => `@font-face{font-family:"${fam}";font-weight:${w};src:url(data:font/woff2;base64,${rd(`node_modules/@fontsource/${dir}/files/${dir}-latin-${w}-normal.woff2`).toString("base64")}) format("woff2")}`;
const put = { FONTS: [face("Barlow", "barlow", 400), face("Barlow", "barlow", 600), face("Barlow Condensed", "barlow-condensed", 600), face("Barlow Condensed", "barlow-condensed", 700)].join("\n"), DATA: rd(data, "utf8").replaceAll("</", "<\\/"), WASM: rd("node_modules/@mujoco/mujoco/mujoco.wasm").toString("base64"), JS: js, REPO: repo };
writeFileSync(out, rd("index.src.html", "utf8").replace(/__([A-Z]+)__/g, (_, k) => put[k])); console.log(out);
