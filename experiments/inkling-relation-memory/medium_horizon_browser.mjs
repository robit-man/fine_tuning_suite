import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const { chromium } = createRequire('/project/package.json')('playwright-core');
const root = '/project/out';
const types = { html: 'text/html', js: 'text/javascript', css: 'text/css', json: 'application/json' };
const server = createServer(async (req, res) => {
  try {
    const path = resolve(root, '.' + new URL(req.url, 'http://127.0.0.1').pathname.replace(/^\/$/, '/index.html'));
    if (!path.startsWith(root + '/')) throw new Error('outside static output');
    const data = await readFile(path);
    res.writeHead(200, { 'content-type': types[path.split('.').at(-1)] || 'application/octet-stream' });
    res.end(data);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser;
try {
  const rows = JSON.parse(await readFile('/project/data.json', 'utf8'));
  browser = await chromium.launch({ executablePath: process.argv[2], args: ['--no-sandbox', '--disable-dev-shm-usage'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}`, { timeout: 9000 });
  const regionControl = page.getByRole('combobox', { name: /^Region\b/i });
  await regionControl.waitFor({ timeout: 4000 });
  assert.equal(await regionControl.inputValue(), 'all');
  for (const region of ['all', 'north', 'south', 'all']) {
    await regionControl.selectOption(region, { timeout: 4000 });
    const filtered = rows.filter(row => row.status === 'paid' && (region === 'all' || region === row.region));
    const days = [...new Set(filtered.map(r => r.day))].sort();
    const expected = days.map(day => [day, filtered.filter(r => r.day === day).reduce((sum, r) => sum + r.amount, 0)]);
    const bars = await page.getByTestId('bar').evaluateAll(nodes => nodes.map(node => ({
      day: node.dataset.label, value: Number(node.dataset.value),
      width: node.getBoundingClientRect().width, height: node.getBoundingClientRect().height
    })));
    assert.deepEqual(bars.map(bar => [bar.day, bar.value]), expected, `region ${region} shows incorrect totals or order`);
    for (const bar of bars) {
      assert.ok(bar.width > 0 && bar.height > 0, 'chart bars must have visible dimensions');
      const tallest = bars.reduce((largest, candidate) => candidate.value > largest.value ? candidate : largest);
      assert.ok(Math.abs(bar.width / tallest.width - bar.value / tallest.value) < 0.12,
        'chart bar widths must reflect their values');
    }
  }
  assert.deepEqual(errors, [], 'browser recorded an uncaught error');
  console.log(JSON.stringify({ passed: true, interactions: 4 }));
} catch (err) {
  console.error(err.message);
  process.exitCode = 1;
} finally {
  if (browser) await browser.close();
  server.close();
}
