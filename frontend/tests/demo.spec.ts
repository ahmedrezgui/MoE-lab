import { test, expect } from '@playwright/test';
import { pathToFileURL } from 'node:url';
import samples from '../../reports/story-5k-20k/samples.json' with { type: 'json' };
import routing from '../../reports/story-5k-20k/routing.json' with { type: 'json' };

test.use({ offline: true });

for (const width of [1280, 375]) {
  test(`standalone demo replays all six traces offline at ${width}px`, async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('request', (request) => {
      if (/^https?:/.test(request.url())) errors.push(request.url());
    });
    await page.setViewportSize({ width, height: 800 });
    await page.goto(pathToFileURL('dist/demo.html').href);
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();

    const story = page.getByLabel('Select a token');
    for (const [index, sample] of samples.samples.entries()) {
      await page.getByRole('combobox', { name: 'Prompt' }).selectOption(sample.prompt);
      await page
        .getByRole('button', { name: sample.settings.temperature ? /Sampled/ : 'Greedy' })
        .click();
      await expect(story).toHaveText(sample.text);
      const trace = routing.traces[index];
      await expect(story.getByRole('button')).toHaveCount(trace.tokens.length);
      const position = trace.tokens.length - 1;
      await story.getByRole('button').last().click();
      await expect(page.getByRole('button', { name: 'Next token' })).toBeDisabled();

      for (const layer of trace.layers) {
        await page.getByRole('button', { name: 'Block ' + (layer.layer + 1) }).click();
        const experts = page.locator('.expert');
        await expect(page.locator('.expert[data-active=true]')).toHaveCount(2);
        for (const [rank, id] of layer.selected[position].entries()) {
          const expected = (100 * layer.weights[position][rank]).toFixed(1) + '%';
          await expect(experts.nth(id).locator('strong')).toHaveText(expected);
        }
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
    }

    const first = story.getByRole('button').first();
    await first.click();
    await first.press('ArrowRight');
    await expect(story.getByRole('button').nth(1)).toHaveAttribute('aria-pressed', 'true');
    await page.getByRole('button', { name: 'Previous token' }).click();
    await expect(first).toHaveAttribute('aria-pressed', 'true');
    await expect(page.getByRole('button', { name: 'Previous token' })).toBeDisabled();
    expect(errors).toEqual([]);
  });
}
