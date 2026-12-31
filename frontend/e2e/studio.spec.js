import { Buffer } from "node:buffer";
import { test, expect } from "@playwright/test";

const flux2 = {
  id: "flux2-klein-4b",
  label: "FLUX.2-klein 4B",
  repo: "example/flux2",
  installed: true,
  engine: "mflux",
  default_width: 512,
  default_height: 512,
  default_steps: 4,
  supports_loras: true,
  lora_format: "flux2",
};
const flux3 = {
  ...flux2,
  id: "flux3-klein",
  label: "FLUX.3-klein",
  repo: "example/flux3",
  supports_bounding_box: true,
  supports_ref: true,
  supports_multi_reference: true,
  max_reference_images: 2,
  supports_loras: false,
  lora_format: "",
};
const etching = {
  name: "Etching",
  path: "/fixtures/etching.safetensors",
  base_model: "flux2",
  triggers: ["etched ink"],
};
const harbor = {
  id: "harbor",
  prompt: "Copper harbor at dusk",
  model: flux3.id,
  width: 512,
  height: 512,
  steps: 8,
  seed: 408,
  favorite: true,
  loras: [],
};
const dunes = {
  ...harbor,
  id: "dunes",
  prompt: "Wind on the dunes",
  model: flux2.id,
};
const orchard = { ...harbor, id: "orchard", prompt: "Quiet orchard", favorite: false };
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jpZsAAAAASUVORK5CYII=", "base64");

const responses = {
  "/api/version": { version: "test" },
  "/api/settings": { language: "en", theme: "light" },
  "/api/models": [flux2, flux3],
  "/api/models/integrity": { running: false },
  "/api/models/inventory": { items: [] },
  "/api/hf/models/detected": { items: [] },
  "/api/sdxl/convert/available": {},
  "/api/sources/drawthings/files": { files: [] },
  "/api/storage": {
    totals: { bytes: 0, by_category: { models: 0, loras: 0, gallery: 0, uploads: 0 } },
    models: [],
    loras: {},
    gallery: {},
    uploads: {},
    secrets: [],
    config: {},
    unrecognised: [],
    roots: { data_dir: "/fixtures", asset_dir: "/fixtures" },
  },
  "/api/hf/cache": { repos: [] },
  "/api/system/workspace": {},
  "/api/samplers": { samplers: [] },
  "/api/civitai/token": { configured: false },
  "/api/hf/token": { configured: false },
  "/api/engine/status": {},
  "/api/loras": [etching],
  "/api/loras/Etching/compatibility": { compatible: true, reason: "compatible" },
  "/api/models/downloads": [],
  "/api/loras/downloads": [],
  "/api/jobs": [],
  "/api/queue/recovery": { items: [] },
  "/api/images/remove-background/status": { running: false },
  "/api/images/vectorize/status": { running: false },
  "/api/gallery/loras": { total: 3, loras: [], with_lora: 0, without_lora: 3 },
};

const studio = test.extend({
  errors: async ({ page }, runFixture) => {
    const errors = [];
    page.on("console", (message) => {
      if (message.type() === "error") errors.push(message.text());
    });
    page.on("pageerror", (error) => errors.push(error.message));
    await page.route("**/api/**", async (route) => {
      const { pathname, searchParams } = new URL(route.request().url());
      const method = route.request().method();
      if (method === "GET" && pathname === "/api/gallery") {
        const query = searchParams.get("query")?.toLowerCase();
        const model = searchParams.get("model");
        const favorites = searchParams.get("favorite") === "true";
        const items = [harbor, dunes, orchard].filter((image) =>
          (!query || image.prompt.toLowerCase().includes(query))
          && (!model || image.model === model)
          && (!favorites || image.favorite));
        return route.fulfill({ json: { items, total: items.length } });
      }
      if (method === "POST" && pathname === "/api/uploads") {
        return route.fulfill({ json: { path: "/fixtures/reference.png", url: "/api/uploads/reference.png" } });
      }
      if (method === "GET" && (/^\/api\/images\/(harbor|dunes|orchard)\/file$/.test(pathname)
        || pathname === "/api/uploads/reference.png")) {
        return route.fulfill({ body: png, contentType: "image/png" });
      }
      if (method === "GET" && /^\/api\/images\/(harbor|dunes|orchard)\/file-url$/.test(pathname)) {
        const id = pathname.split("/")[3];
        return route.fulfill({ json: { file_url: `file:///fixtures/${id}.png`, filename: `${id}.png` } });
      }
      if (method === "GET" && Object.hasOwn(responses, pathname)) {
        return route.fulfill({ json: responses[pathname] });
      }
      errors.push(`Unmocked endpoint: ${method} ${pathname}`);
      return route.fulfill({ status: 501, json: { detail: "Unmocked endpoint" } });
    });
    await runFixture(errors);
  },
});

studio.beforeEach(async ({ page, errors: _errors }) => {
  await page.goto("/");
  await expect(page.getByRole("combobox", { name: "Model", exact: true })).toHaveValue(flux2.id);
});

studio.afterEach(async ({ errors }) => expect(errors).toEqual([]));

function modelPicker(page) {
  return page.getByRole("combobox", { name: "Model", exact: true });
}

function promptInput(page) {
  return page.locator(".studio-form-pane textarea[rows='12']");
}

async function drag(page, from, to) {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 5 });
  await page.mouse.up();
}

studio("selects a Studio model, draws a Virtual Box, then moves it", async ({ page }) => {
  await modelPicker(page).selectOption(flux3.id);
  await expect(modelPicker(page)).toHaveValue(flux3.id);
  const canvas = page.locator(".spatial-canvas-overlay");
  await expect(canvas).toBeVisible();
  await canvas.scrollIntoViewIfNeeded();
  const rect = await canvas.boundingBox();
  const point = (x, y) => ({ x: rect.x + rect.width * x, y: rect.y + rect.height * y });
  await drag(page, point(0.12, 0.15), point(0.32, 0.38));
  const box = canvas.locator(".spatial-box");
  await expect(box).toHaveCount(1);
  const before = await box.boundingBox();
  const center = { x: before.x + before.width / 2, y: before.y + before.height / 2 };
  await drag(page, center, { x: center.x + 50, y: center.y + 25 });
  await expect.poll(async () => Math.round((await box.boundingBox()).x - before.x)).toBeCloseTo(50, -1);
  await expect.poll(async () => Math.round((await box.boundingBox()).y - before.y)).toBeCloseTo(25, -1);
});

studio("uploads and removes a Reference Image", async ({ page }) => {
  await modelPicker(page).selectOption(flux3.id);
  const add = page.getByRole("button", { name: /Add image/ });
  const [chooser] = await Promise.all([page.waitForEvent("filechooser"), add.click()]);
  await chooser.setFiles({ name: "reference.png", mimeType: "image/png", buffer: png });
  const reference = page.getByAltText("Reference backdrop");
  await expect(reference).toBeVisible();
  await expect(reference).toHaveJSProperty("naturalWidth", 1);
  await page.getByRole("button", { name: "Remove reference image", exact: true }).click();
  await expect(reference).toHaveCount(0);
  await expect(add).toBeVisible();
});

studio("activates an installed LoRA and inserts its trigger word", async ({ page }) => {
  await page.locator(".lora-disclosure > summary").click();
  await page.getByRole("button", { name: "Etching", exact: true }).click();
  await expect(page.getByRole("button", { name: "Etching", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "+ etched ink", exact: true }).click();
  await expect(promptInput(page)).toHaveValue("etched ink");
});

studio("filters Browse images and reuses the selected generation's parameters", async ({ page }) => {
  await page.getByRole("button", { name: "Gallery", exact: true }).click();
  const card = (image) => page.locator(".grid").getByAltText(image.prompt, { exact: true });
  await expect(card(harbor)).toBeVisible();
  await expect(card(dunes)).toBeVisible();
  await expect(card(orchard)).toBeVisible();
  await page.getByRole("combobox", { name: "All models" }).selectOption(flux3.id);
  await expect(card(dunes)).toHaveCount(0);
  await expect(card(orchard)).toBeVisible();
  await page.getByRole("button", { name: "Favorites", exact: true }).click();
  await expect(card(orchard)).toHaveCount(0);
  const search = page.getByRole("textbox", { name: "Search prompts or seeds…" });
  await search.fill("desert");
  await expect(card(harbor)).toHaveCount(0);
  await search.fill("copper");
  await expect(card(harbor)).toBeVisible();
  await card(harbor).click();
  await page.getByRole("button", { name: "Reuse params", exact: true }).click();
  await expect(modelPicker(page)).toHaveValue(flux3.id);
  await expect(promptInput(page)).toHaveValue(harbor.prompt);
  await expect(page.getByRole("spinbutton", { name: "random", exact: true })).toHaveValue(String(harbor.seed));
});
