#!/usr/bin/env python3
"""Rendu des deux schémas d'architecture (charts skill: Playwright+CSS, Layout C)."""
import asyncio
import os
from playwright.async_api import async_playwright

JOBS = [
    ("/home/z/my-project/scripts/architecture/A1_chaine_decision_hybride.html",
     "/home/z/my-project/download/SMART_STARTUP_AQUATECH/figures/architecture/A1_chaine_decision_hybride.png"),
    ("/home/z/my-project/scripts/architecture/A2_architecture_technique.html",
     "/home/z/my-project/download/SMART_STARTUP_AQUATECH/figures/architecture/A2_architecture_technique.png"),
]

async def render(html_path, output_path, scale=3):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={'width': 900, 'height': 800},
                                      device_scale_factor=scale)
        await page.goto(f'file://{html_path}', wait_until='networkidle')
        await page.wait_for_timeout(400)
        el = page.locator('#root')
        bbox = await el.bounding_box()
        if bbox:
            fit_w = max(900, int(bbox['width'] + 60))
            fit_h = int(bbox['height'] + 60)
            await page.set_viewport_size({'width': fit_w, 'height': fit_h})
            await page.wait_for_timeout(200)
        await el.screenshot(path=output_path)
        await browser.close()
        print(f'OK {output_path} ({os.path.getsize(output_path)/1024:.0f} KB, bbox {bbox["width"]:.0f}x{bbox["height"]:.0f})')

async def main():
    for html, out in JOBS:
        await render(html, out)

asyncio.run(main())
