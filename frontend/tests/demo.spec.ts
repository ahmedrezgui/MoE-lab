import { test, expect } from '@playwright/test';
import { pathToFileURL } from 'node:url';
import samples from '../../reports/story-5k-20k/samples.json' with { type: 'json' };
import routing from '../../reports/story-5k-20k/routing.json' with { type: 'json' };

import cpu from '../../reports/inference-cache/cpu.json' with { type: 'json' };
import cuda from '../../reports/inference-cache/cuda.json' with { type: 'json' };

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

    await expect(page.getByRole('link', { name: 'GitHub' })).toHaveAttribute(
      'href',
      'https://github.com/ahmedrezgui/MoE-lab',
    );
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

test('a shared selection survives reload and malformed fragments fall back safely', async ({
  page,
}) => {
  const address = 'https://demo.test/';
  // Serve the production file from memory without opening a network connection.
  await page.route(address, (route) =>
    route.fulfill({ path: 'dist/demo.html', contentType: 'text/html' }),
  );
  await page.goto(address + '#sample=3&token=2&block=2');
  await expect(page.getByRole('combobox', { name: 'Prompt' })).toHaveValue('The little fox');
  await expect(page.getByRole('button', { name: 'Block 2' })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await page.getByRole('button', { name: 'Next token' }).click();
  await expect(page).toHaveURL(address + '#sample=3&token=3&block=2');
  await page.reload();
  await expect(page.getByLabel('Select a token').getByRole('button').nth(2)).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await page.goto('about:blank');
  await page.goto(address + '#sample=999&token=-1&block=nan');
  await expect(page).toHaveURL(address + '#sample=1&token=5&block=1');
});

test('benchmark controls show the recorded medians for both devices and batches', async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.goto(pathToFileURL('dist/demo.html').href);
  await expect(page.getByRole('heading', { name: 'Dense vs MoE at 20,000 steps' })).toBeVisible();
  await expect(page.getByRole('cell', { name: '1.8050', exact: true })).toBeVisible();
  await expect(page.getByRole('cell', { name: '1.8037', exact: true }).first()).toBeVisible();
  const table = page.getByRole('table', { name: 'Cache timing' });
  for (const [device, report] of Object.entries({ CPU: cpu, CUDA: cuda })) {
    await page.getByRole('button', { name: device, exact: true }).click();
    for (const batch of [1, 8]) {
      await page.getByRole('combobox', { name: 'Batch' }).selectOption(String(batch));
      for (const c of report.cases.filter((item) => item.batch_size === batch)) {
        const row = table
          .getByRole('row')
          .filter({ hasText: c.prompt_tokens_per_sequence + ' tokens' });
        await expect(row.getByRole('cell').nth(1)).toHaveText(c.reference.median_ms.toFixed(1));
        await expect(row.getByRole('cell').nth(2)).toHaveText(c.cached.median_ms.toFixed(1));
      }
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
    }
  }
});
